//! The OpenAI Responses API: its request, its answers and stream events, and its counts.

use serde_json::{json, Value};

use crate::discovery::EndpointConfig;
use crate::policy::Effort;

use super::shape::{Named, Refusal, Shape};
use super::types::{Role, Usage, WireOutcome};
use super::wire::{
    effort_inside, error_detail, non_empty_str, stream_failure, take_counts, Answer, RequestParts,
    Step, StreamEvents, Wire,
};

/// The field that holds the effort.
const REASONING: &str = "reasoning";

pub(super) struct OpenAiResponses;

impl Wire for OpenAiResponses {
    fn named(&self, refusal: &str) -> Named {
        let refusal = Refusal::new(refusal);
        let schema_field = refusal.names(&[
            "text.format",
            "json_schema",
            "response_format",
            "output_config.format",
        ]);
        let schema = schema_field || refusal.names(&["schema"]);
        // The name of the field around the effort means the effort, unless the refusal is about
        // the schema.
        let effort = refusal.names(&["effort"])
            || (refusal.names(&[REASONING]) && !schema)
            || (refusal.names(&["thinking"]) && !refusal.names(&["enable_thinking"]));
        Named {
            schema_field,
            schema,
            effort,
            ..Named::default()
        }
    }

    fn effort_fields(
        &self,
        _endpoint: &EndpointConfig,
        model_id: &str,
        effort: Option<Effort>,
    ) -> Vec<(&'static str, Value)> {
        effort_inside(REASONING, model_id, effort)
    }

    fn request(&self, parts: &RequestParts<'_>) -> (String, Value) {
        let input: Vec<Value> = parts
            .req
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
            "model": parts.model_id,
            "instructions": parts.system,
            "input": input,
            "store": false,
            "stream": parts.shape.stream,
        });
        if parts.shape.max_tokens > 0 {
            body["max_output_tokens"] = json!(parts.shape.max_tokens);
        }
        if let Some(schema) = &parts.req.json_schema {
            if parts.shape.strict_schema {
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
        for (name, value) in &parts.effort {
            body[*name] = value.clone();
        }
        (format!("{}/responses", parts.base), body)
    }

    fn parse(&self, payload: &Value, _shape: Shape) -> WireOutcome {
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

    fn stream(&self, _shape: Shape) -> Box<dyn StreamEvents> {
        Box::new(Events)
    }
}

/// Cached input and thinking are parts of the input and the output here.
fn read_usage(usage: &mut Usage, v: &Value) {
    take_counts(
        usage,
        &v["input_tokens"],
        &v["output_tokens"],
        &v["input_tokens_details"]["cached_tokens"],
        &v["output_tokens_details"]["reasoning_tokens"],
    );
}

/// Why an answer ended: its status, or the reason it is incomplete.
fn stop_reason(response: &Value) -> String {
    response["incomplete_details"]["reason"]
        .as_str()
        .or(response["status"].as_str())
        .unwrap_or("completed")
        .to_string()
}

/// The events of one stream of a response.
struct Events;

impl StreamEvents for Events {
    fn event(&mut self, data: &str, v: &Value, answer: &mut Answer<'_, '_>) -> Step {
        if let Some(message) = stream_failure(data, v) {
            // The event of the failure may hold the count, inside its response.
            read_usage(&mut answer.usage, &v["response"]["usage"]);
            return Step::Failed(message);
        }
        match v["type"].as_str().unwrap_or_default() {
            "response.created" => {
                if answer.answered_by.is_none() {
                    answer.answered_by = non_empty_str(&v["response"]["model"]);
                }
            }
            "response.output_text.delta" => {
                if let Some(d) = v["delta"].as_str() {
                    answer.say(d);
                }
            }
            "response.refusal.done" => {
                answer.ended = true;
                answer.stop_reason = "refusal".to_string();
            }
            "response.completed" | "response.incomplete" => {
                if let Some(m) = non_empty_str(&v["response"]["model"]) {
                    answer.answered_by = Some(m);
                }
                read_usage(&mut answer.usage, &v["response"]["usage"]);
                if answer.stop_reason != "refusal" {
                    answer.stop_reason = stop_reason(&v["response"]);
                }
                return Step::Done;
            }
            _ => {}
        }
        Step::More
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::types::{InferenceRequest, Message};

    #[test]
    fn the_responses_api_gets_earlier_answers_as_plain_text() {
        let mut req = InferenceRequest::new("My cat is called Biscuit.");
        req.messages.push(Message::assistant("Lovely!"));
        req.messages.push(Message::user("What is it called?"));
        let endpoint: EndpointConfig = serde_json::from_value(json!({
            "id": "e", "name": "e", "api": "openai_responses", "base_url": "https://api.openai.com/v1"
        }))
        .expect("endpoint");
        // The body of a first request, with a limit of 50 tokens.
        let shape = Shape {
            max_tokens: 50,
            strict_schema: false,
            stream: false,
            stream_usage: false,
            thinking_switch: false,
            effort: false,
            refusal_fallback: false,
        };
        let wire = OpenAiResponses;
        let parts = RequestParts::new(&wire, &endpoint, "m", &req, shape, false);
        let said =
            |text| json!({ "role": "user", "content": [{ "type": "input_text", "text": text }] });
        assert_eq!(
            wire.request(&parts).1["input"],
            json!([
                said("My cat is called Biscuit."),
                { "role": "assistant", "content": "Lovely!" },
                said("What is it called?"),
            ])
        );
    }

    #[test]
    fn a_refusal_names_the_parts_of_a_responses_request() {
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
            ("Invalid schema for response_format 'answer'", schema),
            ("Unsupported parameter: 'text.format'", schema),
            ("Unknown parameter: 'json_schema'", schema),
            (
                "the schema is too deep",
                Named {
                    schema: true,
                    ..Named::default()
                },
            ),
            ("Unsupported parameter: 'reasoning.effort'", effort),
            ("Unknown parameter: 'REASONING'", effort),
            // Beside the schema, the field around the effort is not the effort.
            ("reasoning models take no json_schema", schema),
            ("This model does not support thinking", effort),
            ("enable_thinking is not a field", Named::default()),
            // The parts of other protocols are no parts of this one.
            ("Unknown parameter: 'output_config'", Named::default()),
            ("Unknown parameter: 'fallbacks'", Named::default()),
            ("Unknown parameter: 'stream_options'", Named::default()),
            (
                "Unknown parameter: 'chat_template_kwargs'",
                Named::default(),
            ),
            ("max_output_tokens is too large", Named::default()),
        ] {
            assert_eq!(OpenAiResponses.named(refusal), named, "{refusal}");
        }
    }

    #[test]
    fn a_responses_stream_event_tells_a_failure() {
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
            let step = OpenAiResponses.stream(shape).event(data, &v, &mut answer);
            (step, answer.usage)
        };

        let (failed, usage) = step(
            r#"{"type":"response.failed","response":{"error":{"code":"server_error","message":"boom"},"usage":{"input_tokens":7,"output_tokens":2}}}"#,
        );
        let Step::Failed(message) = failed else {
            panic!("the failed response is a failure");
        };
        assert_eq!(
            message,
            r#"{"error":{"code":"server_error","message":"boom"}}"#
        );
        assert_eq!((usage.input_tokens, usage.output_tokens), (7, 2));

        // A failed response without an error object is a failure all the same.
        let unsaid = r#"{"type":"response.failed","response":{"status":"failed"}}"#;
        assert!(matches!(step(unsaid).0, Step::Failed(message) if message.is_empty()));

        // An error event without an error object fails in its own words.
        let bare = r#"{"type":"error","code":"rate_limit_exceeded","message":"slow down"}"#;
        assert!(matches!(step(bare).0, Step::Failed(message) if message == bare));

        for data in [
            r#"{"type":"response.output_text.delta","delta":"hi"}"#,
            r#"{"type":"response.created","response":{"model":"m","error":null}}"#,
        ] {
            assert!(matches!(step(data).0, Step::More), "{data}");
        }
        let whole = r#"{"type":"response.completed","response":{"status":"completed"}}"#;
        assert!(matches!(step(whole).0, Step::Done));
    }
}
