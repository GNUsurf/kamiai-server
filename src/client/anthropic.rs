use serde_json::{json, Value};

use super::shape::{names, Named, Shape};
use super::stream::{Events, Next, Partial, Said};
use super::types::{
    Attempt, InferenceRequest, StreamChunk, Usage, WireOutcome, DEFAULT_MAX_TOKENS,
};
use super::wire::{effort_fields, effort_inside, error_detail, non_empty_str, system_text, Wire};
use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::secret::Secret;

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The beta under which Anthropic lets another model answer a refused request.
const ANTHROPIC_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

/// Anthropic's Messages API.
pub(super) struct Anthropic;

impl Wire for Anthropic {
    fn effort_fields(
        &self,
        _endpoint: &EndpointConfig,
        model_id: &str,
        effort: Effort,
    ) -> Vec<(&'static str, Value)> {
        effort_inside("output_config", model_id, effort)
    }

    fn has_refusal_fallback(&self) -> bool {
        true
    }

    fn request(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        req: &InferenceRequest,
        shape: Shape,
        exact_base: bool,
    ) -> (String, Value) {
        let effort = shape.keeps(effort_fields(self, endpoint, model_id, req.job.effort));
        let base = endpoint.api_base(exact_base);
        let system_text = system_text(req, shape);
        let messages: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let mut content: Vec<Value> = m
                    .pictures
                    .iter()
                    .map(|p| {
                        json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": p.media_type,
                                "data": p.data
                            }
                        })
                    })
                    .collect();
                content.push(json!({ "type": "text", "text": m.text }));
                json!({ "role": m.role, "content": content })
            })
            .collect();
        let max_tokens = shape.max_tokens;
        let mut body = json!({
            "model": model_id,
            "max_tokens": if max_tokens > 0 { max_tokens } else { DEFAULT_MAX_TOKENS },
            "stream": shape.stream,
            "messages": messages,
        });
        if !system_text.is_empty() {
            body["system"] = json!(system_text);
        }
        for (name, value) in effort {
            body[name] = value;
        }
        if let Some(schema) = &req.json_schema {
            if shape.strict_schema {
                // Beside the effort, when there is one.
                body["output_config"]["format"] = json!({
                    "type": "json_schema",
                    "schema": schema
                });
            }
        }
        if shape.refusal_fallback {
            body["fallbacks"] = json!("default");
        }
        (format!("{base}/messages"), body)
    }

    fn headers(
        &self,
        mut rb: reqwest::RequestBuilder,
        key: Option<&Secret>,
        shape: Shape,
    ) -> reqwest::RequestBuilder {
        if let Some(secret) = key {
            rb = rb
                .header("x-api-key", secret.expose())
                .header("anthropic-version", ANTHROPIC_VERSION);
        }
        if shape.refusal_fallback {
            rb = rb.header("anthropic-beta", ANTHROPIC_FALLBACK_BETA);
        }
        rb
    }

    fn named(&self, refusal: &str) -> Named {
        // A server in between may answer in the words of another protocol, so every name of a
        // field for the schema counts.
        let schema_field = names(
            refusal,
            &[
                "json_schema",
                "response_format",
                "text.format",
                "output_config.format",
            ],
        );
        let schema = schema_field || names(refusal, &["schema"]);
        // The field around the effort holds the schema too, so its name alone means the effort
        // only when the refusal is not about the schema.
        let effort = names(refusal, &["effort"])
            || (names(refusal, &["output_config"]) && !schema)
            || (names(refusal, &["thinking"]) && !names(refusal, &["enable_thinking"]));
        Named {
            schema_field,
            schema,
            effort,
            switch: false,
            stream_usage: false,
            fallback: names(refusal, &["fallback"]),
        }
    }

    fn answer(&self, payload: &Value, shape: Shape) -> WireOutcome {
        let mut usage = Usage::default();
        read_usage(&mut usage, &payload["usage"]);
        let text = payload["content"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect::<String>();
        let stop_reason = payload["stop_reason"]
            .as_str()
            .unwrap_or("end_turn")
            .to_string();
        let answered_by = non_empty_str(&payload["model"]);
        let mut attempts = Vec::new();
        if shape.refusal_fallback {
            let handed_over = payload["content"]
                .as_array()
                .is_some_and(|all| all.iter().any(|b| b["type"] == "fallback"));
            let iterations = &payload["usage"]["iterations"];
            attempts = read_attempts(iterations, handed_over, &answered_by, usage);
        }
        if !attempts.is_empty() {
            usage = sum_usage(&attempts);
        }
        WireOutcome {
            text,
            usage,
            stop_reason,
            detail: error_detail(payload),
            answered_by,
            attempts,
        }
    }

    fn read_usage(&self, usage: &mut Usage, v: &Value) {
        read_usage(usage, v);
    }

    fn events(&self, shape: Shape) -> Box<dyn Events> {
        Box::new(AnthropicEvents {
            shape,
            iterations: Value::Null,
            handed_over: false,
        })
    }
}

fn read_usage(usage: &mut Usage, v: &Value) {
    usage.input_tokens = v["input_tokens"].as_u64().unwrap_or(usage.input_tokens);
    usage.output_tokens = v["output_tokens"].as_u64().unwrap_or(usage.output_tokens);
    usage.cache_read_tokens = v["cache_read_input_tokens"]
        .as_u64()
        .unwrap_or(usage.cache_read_tokens);
}

/// Every model that worked on an answer. The usage beside this list counts only the model that
/// answered, so without the list the count is whole only if no model handed over to another.
fn read_attempts(
    iterations: &Value,
    handed_over: bool,
    answered_by: &Option<String>,
    usage: Usage,
) -> Vec<Attempt> {
    let listed: Vec<Attempt> = iterations
        .as_array()
        .into_iter()
        .flatten()
        .map(|i| {
            let mut usage = Usage::default();
            read_usage(&mut usage, i);
            Attempt {
                model: i["model"].as_str().unwrap_or_default().to_string(),
                usage,
            }
        })
        .collect();
    if !listed.is_empty() {
        return listed;
    }
    if handed_over {
        return vec![Attempt {
            model: String::new(),
            usage,
        }];
    }
    answered_by
        .iter()
        .map(|by| Attempt {
            model: by.clone(),
            usage,
        })
        .collect()
}

fn sum_usage(attempts: &[Attempt]) -> Usage {
    attempts.iter().fold(Usage::default(), |sum, a| Usage {
        input_tokens: sum.input_tokens.saturating_add(a.usage.input_tokens),
        output_tokens: sum.output_tokens.saturating_add(a.usage.output_tokens),
        cache_read_tokens: sum
            .cache_read_tokens
            .saturating_add(a.usage.cache_read_tokens),
        reasoning_tokens: sum.reasoning_tokens,
    })
}

struct AnthropicEvents {
    shape: Shape,
    /// Which models worked on the answer, and whether one took over from another.
    iterations: Value,
    handed_over: bool,
}

impl Events for AnthropicEvents {
    fn event(&mut self, v: &Value, so_far: &mut Partial, said: &mut Said<'_, '_>) -> Next {
        match v["type"].as_str().unwrap_or_default() {
            "message_start" => {
                if so_far.answered_by.is_none() {
                    so_far.answered_by = non_empty_str(&v["message"]["model"]);
                }
                read_usage(&mut so_far.usage, &v["message"]["usage"]);
            }
            "content_block_start" if v["content_block"]["type"] == "fallback" => {
                // The model that declined may have been named already, and may have
                // left an unfinished object behind. Plain text is continued.
                self.handed_over = true;
                so_far.answered_by =
                    non_empty_str(&v["content_block"]["to"]["model"]).or(so_far.answered_by.take());
                if self.shape.strict_schema {
                    so_far.text.clear();
                }
            }
            "content_block_delta" => {
                if let Some(d) = v["delta"]["text"].as_str() {
                    so_far.text.push_str(d);
                    said.say(StreamChunk::Text(d.to_string()));
                }
            }
            "message_delta" => {
                read_usage(&mut so_far.usage, &v["usage"]);
                if v["usage"]["iterations"].is_array() {
                    self.iterations = v["usage"]["iterations"].clone();
                }
                if let Some(sr) = v["delta"]["stop_reason"].as_str() {
                    so_far.ended = true;
                    so_far.stop_reason = sr.to_string();
                }
            }
            "message_stop" => {
                so_far.ended = true;
                return Next::Closed;
            }
            _ => {}
        }
        Next::More
    }

    fn finish(self: Box<Self>, mut so_far: Partial) -> WireOutcome {
        let mut attempts = Vec::new();
        if self.shape.refusal_fallback {
            attempts = read_attempts(
                &self.iterations,
                self.handed_over,
                &so_far.answered_by,
                so_far.usage,
            );
        }
        if !attempts.is_empty() {
            so_far.usage = sum_usage(&attempts);
        }
        WireOutcome {
            attempts,
            ..so_far.into_outcome()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::wire::tests::failure;

    #[test]
    fn a_refusal_names_the_parts_of_an_anthropic_request() {
        let named = |refusal: &str| Anthropic.named(&refusal.to_lowercase());
        let none = Named::default();
        for (refusal, parts) in [
            (
                "output_config.format: Extra inputs are not permitted",
                Named {
                    schema_field: true,
                    schema: true,
                    ..none
                },
            ),
            (
                "the schema is too deep",
                Named {
                    schema: true,
                    ..none
                },
            ),
            (
                "output_config: Extra inputs are not permitted",
                Named {
                    effort: true,
                    ..none
                },
            ),
            (
                "output_config.effort: Input should be 'low'",
                Named {
                    effort: true,
                    ..none
                },
            ),
            (
                "this model does not support thinking",
                Named {
                    effort: true,
                    ..none
                },
            ),
            ("enable_thinking is not a field", none),
            (
                "fallbacks: Extra inputs are not permitted",
                Named {
                    fallback: true,
                    ..none
                },
            ),
            // The words of the other protocols for their own parts mean nothing here.
            ("unknown field stream_options", none),
            ("unknown field chat_template_kwargs", none),
            ("reasoning is not supported", none),
            ("bad request", none),
        ] {
            assert_eq!(named(refusal), parts, "{refusal}");
        }
    }

    #[test]
    fn an_anthropic_stream_event_tells_a_failure() {
        let (message, usage) = failure(
            &Anthropic,
            json!({
                "type": "error",
                "error": { "type": "overloaded_error", "message": "Overloaded" },
                "usage": { "input_tokens": 9, "output_tokens": 4, "cache_read_input_tokens": 2 }
            }),
        )
        .expect("a failure");
        assert_eq!(
            message,
            json!({ "error": { "type": "overloaded_error", "message": "Overloaded" } }).to_string()
        );
        assert_eq!(
            usage,
            Usage {
                input_tokens: 9,
                output_tokens: 4,
                cache_read_tokens: 2,
                reasoning_tokens: None,
            }
        );

        // An error without an object is kept as it came.
        let bare = json!({ "type": "error", "message": "gone" });
        let (message, usage) = failure(&Anthropic, bare.clone()).expect("a failure");
        assert_eq!(message, bare.to_string());
        assert_eq!(usage, Usage::default());

        for event in [
            json!({ "type": "message_start", "message": { "model": "m" } }),
            json!({ "type": "content_block_delta", "delta": { "text": "error" } }),
            json!({ "type": "message_delta", "error": null }),
            json!({ "type": "message_stop" }),
        ] {
            assert!(failure(&Anthropic, event.clone()).is_none(), "{event}");
        }
    }
}
