//! The Anthropic Messages API: its request, its answers and stream events, its counts, its key
//! and the fallback to another model.

use serde_json::{json, Value};

use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::secret::Secret;

use super::shape::{Named, Refusal, Shape};
use super::types::{Attempt, Usage, WireOutcome, DEFAULT_MAX_TOKENS};
use super::wire::{
    effort_inside, error_detail, non_empty_str, stream_failure, take_counts, Answer, RequestParts,
    Step, StreamEvents, Wire,
};

const ANTHROPIC_VERSION: &str = "2023-06-01";

/// The beta under which Anthropic lets another model answer a refused request.
const ANTHROPIC_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

/// The field that holds the effort, and the schema beside it.
const OUTPUT_CONFIG: &str = "output_config";

pub(super) struct Anthropic;

impl Wire for Anthropic {
    fn has_refusal_fallback(&self) -> bool {
        true
    }

    fn named(&self, refusal: &str) -> Named {
        let refusal = Refusal::new(refusal);
        let schema_field = refusal.names(&[
            "output_config.format",
            "json_schema",
            "response_format",
            "text.format",
        ]);
        let schema = schema_field || refusal.names(&["schema"]);
        // The field around the effort holds the schema too, so its name alone means the effort
        // only when the refusal is not about the schema.
        let effort = refusal.names(&["effort"])
            || (refusal.names(&[OUTPUT_CONFIG]) && !schema)
            || (refusal.names(&["thinking"]) && !refusal.names(&["enable_thinking"]));
        Named {
            schema_field,
            schema,
            effort,
            refusal_fallback: refusal.names(&["fallback"]),
            ..Named::default()
        }
    }

    fn effort_fields(
        &self,
        _endpoint: &EndpointConfig,
        model_id: &str,
        effort: Option<Effort>,
    ) -> Vec<(&'static str, Value)> {
        effort_inside(OUTPUT_CONFIG, model_id, effort)
    }

    fn request(&self, parts: &RequestParts<'_>) -> (String, Value) {
        let max_tokens = parts.shape.max_tokens;
        let messages: Vec<Value> = parts
            .req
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
        let mut body = json!({
            "model": parts.model_id,
            "max_tokens": if max_tokens > 0 { max_tokens } else { DEFAULT_MAX_TOKENS },
            "stream": parts.shape.stream,
            "messages": messages,
        });
        if !parts.system.is_empty() {
            body["system"] = json!(parts.system);
        }
        for (name, value) in &parts.effort {
            body[*name] = value.clone();
        }
        if let Some(schema) = &parts.req.json_schema {
            if parts.shape.strict_schema {
                // Beside the effort, when there is one.
                body[OUTPUT_CONFIG]["format"] = json!({
                    "type": "json_schema",
                    "schema": schema
                });
            }
        }
        if parts.shape.refusal_fallback {
            body["fallbacks"] = json!("default");
        }
        (format!("{}/messages", parts.base), body)
    }

    fn authorize(&self, rb: reqwest::RequestBuilder, secret: &Secret) -> reqwest::RequestBuilder {
        rb.header("x-api-key", secret.expose())
            .header("anthropic-version", ANTHROPIC_VERSION)
    }

    fn headers(&self, rb: reqwest::RequestBuilder, shape: Shape) -> reqwest::RequestBuilder {
        if shape.refusal_fallback {
            rb.header("anthropic-beta", ANTHROPIC_FALLBACK_BETA)
        } else {
            rb
        }
    }

    fn parse(&self, payload: &Value, shape: Shape) -> WireOutcome {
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

    fn stream(&self, shape: Shape) -> Box<dyn StreamEvents> {
        Box::new(Events {
            shape,
            iterations: Value::Null,
            handed_over: false,
        })
    }
}

/// Cached input is counted beside the input here, and thinking is not counted apart.
fn read_usage(usage: &mut Usage, v: &Value) {
    take_counts(
        usage,
        &v["input_tokens"],
        &v["output_tokens"],
        &v["cache_read_input_tokens"],
        &Value::Null,
    );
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

/// The events of one stream of messages.
struct Events {
    shape: Shape,
    /// Which models worked on the answer, and whether one took over from another.
    iterations: Value,
    handed_over: bool,
}

impl StreamEvents for Events {
    fn event(&mut self, data: &str, v: &Value, answer: &mut Answer<'_, '_>) -> Step {
        if let Some(message) = stream_failure(data, v) {
            // The event of the failure may hold the count.
            read_usage(&mut answer.usage, &v["usage"]);
            return Step::Failed(message);
        }
        match v["type"].as_str().unwrap_or_default() {
            "message_start" => {
                if answer.answered_by.is_none() {
                    answer.answered_by = non_empty_str(&v["message"]["model"]);
                }
                read_usage(&mut answer.usage, &v["message"]["usage"]);
            }
            "content_block_start" if v["content_block"]["type"] == "fallback" => {
                // The model that declined may have been named already, and may have
                // left an unfinished object behind. Plain text is continued.
                self.handed_over = true;
                answer.answered_by =
                    non_empty_str(&v["content_block"]["to"]["model"]).or(answer.answered_by.take());
                if self.shape.strict_schema {
                    answer.text.clear();
                }
            }
            "content_block_delta" => {
                if let Some(d) = v["delta"]["text"].as_str() {
                    answer.say(d);
                }
            }
            "message_delta" => {
                read_usage(&mut answer.usage, &v["usage"]);
                if v["usage"]["iterations"].is_array() {
                    self.iterations = v["usage"]["iterations"].clone();
                }
                if let Some(sr) = v["delta"]["stop_reason"].as_str() {
                    answer.ended = true;
                    answer.stop_reason = sr.to_string();
                }
            }
            "message_stop" => {
                answer.ended = true;
                return Step::Close;
            }
            _ => {}
        }
        Step::More
    }

    fn finish(&mut self, mut answer: Answer<'_, '_>) -> WireOutcome {
        let mut attempts = Vec::new();
        if self.shape.refusal_fallback {
            attempts = read_attempts(
                &self.iterations,
                self.handed_over,
                &answer.answered_by,
                answer.usage,
            );
        }
        if !attempts.is_empty() {
            answer.usage = sum_usage(&attempts);
        }
        answer.outcome(attempts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_names_the_parts_of_an_anthropic_request() {
        let schema = Named {
            schema_field: true,
            schema: true,
            ..Named::default()
        };
        let effort = Named {
            effort: true,
            ..Named::default()
        };
        for (refusal, named) in [
            (
                "output_config.format: Extra inputs are not permitted",
                schema,
            ),
            ("Unsupported parameter: response_format", schema),
            (
                "the schema is too deep",
                Named {
                    schema: true,
                    ..Named::default()
                },
            ),
            ("output_config: Extra inputs are not permitted", effort),
            ("output_config.effort: Input should be 'low'", effort),
            ("This model does not support THINKING", effort),
            ("enable_thinking is not a field", Named::default()),
            (
                "fallbacks: Extra inputs are not permitted",
                Named {
                    refusal_fallback: true,
                    ..Named::default()
                },
            ),
            // The parts of other protocols are no parts of this one.
            ("Unknown parameter: reasoning", Named::default()),
            ("Unknown parameter: stream_options", Named::default()),
            ("Unknown parameter: chat_template_kwargs", Named::default()),
            (
                "max_tokens: Input should be less than 4096",
                Named::default(),
            ),
        ] {
            assert_eq!(Anthropic.named(refusal), named, "{refusal}");
        }
    }

    #[test]
    fn an_anthropic_stream_event_tells_a_failure() {
        let shape = Shape {
            max_tokens: 50,
            strict_schema: false,
            stream: true,
            stream_usage: false,
            thinking_switch: false,
            effort: false,
            refusal_fallback: false,
        };
        let step = |data: &str| {
            let mut answer = Answer::new(None);
            let v: Value = serde_json::from_str(data).expect("event");
            let step = Anthropic.stream(shape).event(data, &v, &mut answer);
            (step, answer.usage)
        };

        let (failed, usage) = step(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"},"usage":{"input_tokens":7,"output_tokens":2}}"#,
        );
        let Step::Failed(message) = failed else {
            panic!("the error event is a failure");
        };
        assert_eq!(
            message,
            r#"{"error":{"message":"Overloaded","type":"overloaded_error"}}"#
        );
        assert_eq!((usage.input_tokens, usage.output_tokens), (7, 2));

        // An error event without an error object fails in its own words.
        let bare = r#"{"type":"error","message":"gone"}"#;
        assert!(matches!(step(bare).0, Step::Failed(message) if message == bare));

        for data in [
            r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#,
            r#"{"type":"ping"}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"error":null}"#,
        ] {
            assert!(matches!(step(data).0, Step::More), "{data}");
        }
        assert!(matches!(step(r#"{"type":"message_stop"}"#).0, Step::Close));
    }
}
