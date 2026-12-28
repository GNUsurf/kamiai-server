use serde_json::{json, Value};

use super::shape::{names, Named, Shape};
use super::stream::{Events, Next, Partial, Said};
use super::types::{InferenceRequest, Role, StreamChunk, Usage, WireOutcome};
use super::wire::{effort_fields, effort_inside, error_detail, non_empty_str, system_text, Wire};
use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::secret::Secret;

/// OpenAI's Responses API.
pub(super) struct OpenAiResponses;

impl Wire for OpenAiResponses {
    fn effort_fields(
        &self,
        _endpoint: &EndpointConfig,
        model_id: &str,
        effort: Effort,
    ) -> Vec<(&'static str, Value)> {
        effort_inside("reasoning", model_id, effort)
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
        let input: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                // What the model said before is not input, so it goes back as plain text.
                if m.role == Role::Assistant {
                    return json!({ "role": m.role, "content": m.text });
                }
                let mut content: Vec<Value> = m
                    .pictures
                    .iter()
                    .map(|p| {
                        json!({
                            "type": "input_image",
                            "image_url": format!("data:{};base64,{}", p.media_type, p.data)
                        })
                    })
                    .collect();
                content.push(json!({ "type": "input_text", "text": m.text }));
                json!({ "role": m.role, "content": content })
            })
            .collect();
        let mut body = json!({
            "model": model_id,
            "instructions": system_text,
            "input": input,
            "store": false,
            "stream": shape.stream,
        });
        if shape.max_tokens > 0 {
            body["max_output_tokens"] = json!(shape.max_tokens);
        }
        if let Some(schema) = &req.json_schema {
            if shape.strict_schema {
                body["text"] = json!({
                    "format": {
                        "type": "json_schema",
                        "name": "answer",
                        "strict": true,
                        "schema": schema
                    }
                });
            }
        }
        for (name, value) in effort {
            body[name] = value;
        }
        (format!("{base}/responses"), body)
    }

    fn headers(
        &self,
        rb: reqwest::RequestBuilder,
        key: Option<&Secret>,
        _shape: Shape,
    ) -> reqwest::RequestBuilder {
        match key {
            Some(secret) => rb.bearer_auth(secret.expose()),
            None => rb,
        }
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
        // The name of the field around the effort alone means the effort only when the refusal
        // is not about the schema.
        let effort = names(refusal, &["effort"])
            || (names(refusal, &["reasoning"]) && !schema)
            || (names(refusal, &["thinking"]) && !names(refusal, &["enable_thinking"]));
        Named {
            schema_field,
            schema,
            effort,
            switch: false,
            stream_usage: false,
            fallback: false,
        }
    }

    fn answer(&self, payload: &Value, _shape: Shape) -> WireOutcome {
        let mut usage = Usage::default();
        read_usage(&mut usage, &payload["usage"]);
        let text = payload["output_text"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| {
                payload["output"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .flat_map(|item| item["content"].as_array().into_iter().flatten())
                    .filter_map(|c| c["text"].as_str())
                    .collect::<String>()
            });
        let refused = payload["output"]
            .as_array()
            .into_iter()
            .flatten()
            .flat_map(|item| item["content"].as_array().into_iter().flatten())
            .any(|c| c["type"] == "refusal");
        let stop_reason = if refused {
            "refusal".to_string()
        } else {
            stop_reason(payload)
        };
        WireOutcome {
            text,
            usage,
            stop_reason,
            detail: error_detail(payload),
            answered_by: non_empty_str(&payload["model"])
                .or_else(|| non_empty_str(&payload["response"]["model"])),
            attempts: Vec::new(),
        }
    }

    fn read_usage(&self, usage: &mut Usage, v: &Value) {
        read_usage(usage, v);
    }

    fn failure_usage<'a>(&self, event: &'a Value) -> &'a Value {
        &event["response"]["usage"]
    }

    fn events(&self, _shape: Shape) -> Box<dyn Events> {
        Box::new(ResponsesEvents)
    }
}

fn read_usage(usage: &mut Usage, v: &Value) {
    usage.input_tokens = v["input_tokens"].as_u64().unwrap_or(usage.input_tokens);
    usage.output_tokens = v["output_tokens"].as_u64().unwrap_or(usage.output_tokens);
    usage.cache_read_tokens = v["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(usage.cache_read_tokens);
    usage.reasoning_tokens = v["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .map(|n| n as u32)
        .or(usage.reasoning_tokens);
}

/// Why an answer ended: its status, or the reason it is incomplete.
fn stop_reason(response: &Value) -> String {
    response["incomplete_details"]["reason"]
        .as_str()
        .or(response["status"].as_str())
        .unwrap_or("completed")
        .to_string()
}

struct ResponsesEvents;

impl Events for ResponsesEvents {
    fn event(&mut self, v: &Value, so_far: &mut Partial, said: &mut Said<'_, '_>) -> Next {
        match v["type"].as_str().unwrap_or_default() {
            "response.created" => {
                if so_far.answered_by.is_none() {
                    so_far.answered_by = non_empty_str(&v["response"]["model"]);
                }
            }
            "response.output_text.delta" => {
                if let Some(d) = v["delta"].as_str() {
                    so_far.text.push_str(d);
                    said.say(StreamChunk::Text(d.to_string()));
                }
            }
            "response.refusal.done" => {
                so_far.ended = true;
                so_far.stop_reason = "refusal".to_string();
            }
            "response.completed" | "response.incomplete" => {
                if let Some(m) = non_empty_str(&v["response"]["model"]) {
                    so_far.answered_by = Some(m);
                }
                read_usage(&mut so_far.usage, &v["response"]["usage"]);
                if so_far.stop_reason != "refusal" {
                    so_far.stop_reason = stop_reason(&v["response"]);
                }
                return Next::Answered;
            }
            _ => {}
        }
        Next::More
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::shape::tests::plain;
    use crate::client::types::Message;
    use crate::client::wire::tests::{endpoint, failure};

    #[test]
    fn the_responses_api_gets_earlier_answers_as_plain_text() {
        let mut req = InferenceRequest::new("My cat is called Biscuit.");
        req.messages.push(Message::assistant("Lovely!"));
        req.messages.push(Message::user("What is it called?"));
        let said =
            |text| json!({ "role": "user", "content": [{ "type": "input_text", "text": text }] });
        let endpoint = endpoint("openai_responses", "https://api.openai.com/v1");
        let (_, body) = OpenAiResponses.request(&endpoint, "m", &req, plain(), false);
        assert_eq!(
            body["input"],
            json!([
                said("My cat is called Biscuit."),
                { "role": "assistant", "content": "Lovely!" },
                said("What is it called?"),
            ])
        );
    }

    #[test]
    fn a_refusal_names_the_parts_of_a_responses_request() {
        let named = |refusal: &str| OpenAiResponses.named(&refusal.to_lowercase());
        let none = Named::default();
        for (refusal, parts) in [
            (
                "Unknown parameter: 'text.format'",
                Named {
                    schema_field: true,
                    schema: true,
                    ..none
                },
            ),
            (
                "Invalid schema for response",
                Named {
                    schema: true,
                    ..none
                },
            ),
            (
                "Unsupported parameter: 'reasoning'",
                Named {
                    effort: true,
                    ..none
                },
            ),
            (
                "Unsupported parameter: 'reasoning.effort'",
                Named {
                    effort: true,
                    ..none
                },
            ),
            // The field around the effort does not mean the effort beside the schema.
            (
                "reasoning models take no schema",
                Named {
                    schema: true,
                    ..none
                },
            ),
            // The words of the other protocols for their own parts mean nothing here.
            ("output_config: Extra inputs are not permitted", none),
            ("unknown field stream_options", none),
            ("unknown field chat_template_kwargs", none),
            ("fallbacks: Extra inputs are not permitted", none),
            ("bad request", none),
        ] {
            assert_eq!(named(refusal), parts, "{refusal}");
        }
    }

    #[test]
    fn a_responses_stream_event_tells_a_failure() {
        let (message, usage) = failure(
            &OpenAiResponses,
            json!({
                "type": "response.failed",
                "response": {
                    "error": { "code": "server_error", "message": "It broke" },
                    "usage": {
                        "input_tokens": 9,
                        "output_tokens": 4,
                        "input_tokens_details": { "cached_tokens": 2 },
                        "output_tokens_details": { "reasoning_tokens": 3 }
                    }
                },
                // The count beside the response is not the one of this protocol.
                "usage": { "input_tokens": 100, "output_tokens": 100 }
            }),
        )
        .expect("a failure");
        assert_eq!(
            message,
            json!({ "error": { "code": "server_error", "message": "It broke" } }).to_string()
        );
        assert_eq!(
            usage,
            Usage {
                input_tokens: 9,
                output_tokens: 4,
                cache_read_tokens: 2,
                reasoning_tokens: Some(3),
            }
        );

        // A failed response that does not say why is a failure all the same.
        let (message, _) =
            failure(&OpenAiResponses, json!({ "type": "response.failed" })).expect("a failure");
        assert_eq!(message, "");

        let bare = json!({ "type": "error", "code": "rate_limit_exceeded", "message": "Slow" });
        let (message, _) = failure(&OpenAiResponses, bare.clone()).expect("a failure");
        assert_eq!(message, bare.to_string());

        for event in [
            json!({ "type": "response.created", "response": { "model": "m" } }),
            json!({ "type": "response.output_text.delta", "delta": "error" }),
            json!({ "type": "response.completed", "response": { "error": null } }),
            json!({ "type": "response.incomplete", "response": { "status": "incomplete" } }),
        ] {
            assert!(
                failure(&OpenAiResponses, event.clone()).is_none(),
                "{event}"
            );
        }
    }
}
