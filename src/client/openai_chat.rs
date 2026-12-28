//! The OpenAI Chat Completions API, as OpenAI, self-hosted servers and Google speak it: its
//! request, its answers and stream events, its counts and what a refused key looks like.

use serde_json::{json, Value};

use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::quirks::{quirks_for_model, ThinkingStyle};

use super::shape::{Named, Refusal, Shape, THINKING_SWITCH};
use super::types::{Usage, WireOutcome};
use super::wire::{
    error_detail, non_empty_str, stream_failure, take_counts, Answer, RequestParts, Step,
    StreamEvents, Wire,
};

/// The protocol as OpenAI and self-hosted servers speak it.
pub(super) static OPENAI_CHAT: ChatCompletions = ChatCompletions { google: false };

/// The same protocol as Google speaks it.
pub(super) static GOOGLE: ChatCompletions = ChatCompletions { google: true };

pub(super) struct ChatCompletions {
    /// Google differs in its counts, in its switch for thinking, in how it refuses a key and in
    /// how its streams end.
    google: bool,
}

impl Wire for ChatCompletions {
    fn counts_a_stream_when_asked(&self) -> bool {
        true
    }

    fn named(&self, refusal: &str) -> Named {
        let refusal = Refusal::new(refusal);
        let schema_field = refusal.names(&[
            "json_schema",
            "response_format",
            "text.format",
            "output_config.format",
        ]);
        let thinking = refusal.names(&["thinking"]);
        Named {
            schema_field,
            schema: schema_field || refusal.names(&["schema"]),
            // The switch has thinking in its name, and is not the effort.
            effort: refusal.names(&["effort"])
                || (thinking && !refusal.names(&["enable_thinking"])),
            thinking_switch: thinking || refusal.names(&[THINKING_SWITCH]),
            stream_usage: refusal.names(&["stream_options"]),
            ..Named::default()
        }
    }

    fn effort_fields(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        effort: Option<Effort>,
    ) -> Vec<(&'static str, Value)> {
        let Some(effort) = effort else {
            return Vec::new();
        };
        let quirks = quirks_for_model(model_id);
        let mapped = quirks.map_effort(effort);
        let word = mapped.map(|m| ("reasoning_effort", json!(m)));
        match quirks.thinking_style {
            ThinkingStyle::ReasoningEffort => word.into_iter().collect(),
            ThinkingStyle::ChatTemplateBool if !self.google => {
                let mut switch = json!({ "enable_thinking": effort != Effort::Off });
                // A family that is known has the effort in its template. Any other server
                // is told both, each in the field where it is most widely understood.
                let known = quirks.family != "generic";
                if let (true, Some(m)) = (known, mapped) {
                    switch["reasoning_effort"] = json!(m);
                }
                let mut fields = Vec::new();
                // Self-hosted servers have this field, and OpenAI's own does not.
                if !quirks.rejects_chat_template_kwargs && !is_openai(&endpoint.base_url) {
                    fields.push((THINKING_SWITCH, switch));
                }
                if !known {
                    fields.extend(word);
                }
                fields
            }
            _ => Vec::new(),
        }
    }

    fn request(&self, parts: &RequestParts<'_>) -> (String, Value) {
        let req = parts.req;
        let quirks = quirks_for_model(parts.model_id);
        let mut msgs = Vec::with_capacity(req.messages.len() + 1);
        if !parts.system.is_empty() {
            msgs.push(json!({ "role": "system", "content": parts.system }));
        }
        for m in &req.messages {
            if m.pictures.is_empty() {
                msgs.push(json!({ "role": m.role, "content": m.text }));
            } else {
                let mut content: Vec<Value> = m
                    .pictures
                    .iter()
                    .map(|p| {
                        json!({
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:{};base64,{}", p.media_type, p.data)
                            }
                        })
                    })
                    .collect();
                content.push(json!({ "type": "text", "text": m.text }));
                msgs.push(json!({ "role": m.role, "content": content }));
            }
        }
        let mut body = json!({
            "model": parts.model_id,
            "messages": msgs,
            "stream": parts.shape.stream,
        });
        if parts.shape.stream_usage {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if parts.shape.max_tokens > 0 {
            // OpenAI's reasoning models refuse the old name, and other servers may not know
            // the new one.
            let limit = if is_openai(&parts.endpoint.base_url) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[limit] = json!(parts.shape.max_tokens);
        }
        if let Some(schema) = &req.json_schema {
            if parts.shape.strict_schema && quirks.supports_strict_schema {
                body["response_format"] = json!({
                    "type": "json_schema",
                    "json_schema": {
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
        (format!("{}/chat/completions", parts.base), body)
    }

    /// Google answers a wrong or missing key with a plain 400, and only its message tells that
    /// from a request it did not understand.
    fn key_refused(&self, status: u16, text: &str) -> bool {
        matches!(status, 401 | 403) || (self.google && status == 400 && google_refuses_key(text))
    }

    fn parse(&self, payload: &Value, _shape: Shape) -> WireOutcome {
        let mut usage = Usage::default();
        read_usage(self.google, &mut usage, &payload["usage"]);
        let text = content_text(&payload["choices"][0]["message"]["content"]);
        let stop_reason = payload["choices"][0]["finish_reason"]
            .as_str()
            .unwrap_or("stop")
            .to_string();
        WireOutcome {
            text,
            usage,
            stop_reason,
            detail: error_detail(payload),
            answered_by: non_empty_str(&payload["model"]),
            attempts: Vec::new(),
        }
    }

    fn stream(&self, _shape: Shape) -> Box<dyn StreamEvents> {
        Box::new(Events {
            google: self.google,
        })
    }
}

/// Cached input and thinking are parts of the input and the output here.
fn read_usage(google: bool, usage: &mut Usage, v: &Value) {
    take_counts(
        usage,
        &v["prompt_tokens"],
        &v["completion_tokens"],
        &v["prompt_tokens_details"]["cached_tokens"],
        &v["completion_tokens_details"]["reasoning_tokens"],
    );
    if google {
        // Thinking is charged as output, but Google counts it only in the total.
        let beyond_input = v["total_tokens"]
            .as_u64()
            .unwrap_or(0)
            .saturating_sub(usage.input_tokens);
        usage.output_tokens = usage.output_tokens.max(beyond_input);
    }
}

/// True for OpenAI's own service, in any of its regions.
fn is_openai(base_url: &str) -> bool {
    reqwest::Url::parse(base_url).is_ok_and(|url| {
        url.host_str()
            .is_some_and(|h| h == "api.openai.com" || h.ends_with(".api.openai.com"))
    })
}

/// Looks only at the reason and at how the message begins: further on, a message may repeat words
/// of the request.
fn google_refuses_key(text: &str) -> bool {
    let body: Value = serde_json::from_str(text).unwrap_or_default();
    // The error comes alone or as the only item of a list.
    let error = body.get(0).unwrap_or(&body)["error"].clone();
    let says = error["message"].as_str().unwrap_or_default();
    [
        "Please pass a valid API key",
        "Missing or invalid Authorization header",
        "API key not valid",
        "API key expired",
    ]
    .iter()
    .any(|known| says.starts_with(known))
        || error["details"]
            .as_array()
            .is_some_and(|all| all.iter().any(|d| d["reason"] == "API_KEY_INVALID"))
}

/// The text of a chat reply: a string, or a list of parts of which only the text ones count.
fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| matches!(p["type"].as_str(), None | Some("text" | "output_text")))
            .filter_map(|p| p["text"].as_str())
            .collect(),
        _ => String::new(),
    }
}

/// The events of one stream of chat completions.
struct Events {
    google: bool,
}

impl StreamEvents for Events {
    fn event(&mut self, data: &str, v: &Value, answer: &mut Answer<'_, '_>) -> Step {
        if let Some(message) = stream_failure(data, v) {
            // The event of the failure may hold the count.
            read_usage(self.google, &mut answer.usage, &v["usage"]);
            return Step::Failed(message);
        }
        if answer.answered_by.is_none() {
            answer.answered_by = non_empty_str(&v["model"]);
        }
        if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
            if !r.is_empty() {
                answer.think(r);
            }
        }
        let d = content_text(&v["choices"][0]["delta"]["content"]);
        if !d.is_empty() {
            answer.say(&d);
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            answer.ended = true;
            answer.stop_reason = fr.to_string();
        }
        read_usage(self.google, &mut answer.usage, &v["usage"]);
        Step::More
    }

    /// Some chat servers close the stream without a last word. Google always sends one, so
    /// without it the answer is only a part.
    fn may_close_unsaid(&self) -> bool {
        !self.google
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::types::InferenceRequest;
    use crate::client::wire::wire_for;

    /// Not with a stand-in server, as the address itself decides here. Nothing is sent.
    #[test]
    fn openais_own_chat_endpoint_never_gets_the_switch_of_self_hosted_servers() {
        for (base_url, own) in [
            ("https://api.openai.com/v1", true),
            ("https://eu.api.openai.com/v1", true),
            ("http://127.0.0.1:8000/v1", false),
            ("https://api.openai.com.example.com/v1", false),
        ] {
            let endpoint: EndpointConfig = serde_json::from_value(json!({
                "id": "e", "name": "e", "api": "open_ai_chat", "base_url": base_url
            }))
            .expect("endpoint");
            let names = |model: &str, effort| -> Vec<&str> {
                wire_for(endpoint.api)
                    .effort_fields(&endpoint, model, Some(effort))
                    .iter()
                    .map(|(name, _)| *name)
                    .collect()
            };
            for model in ["gpt-x", "unheard-of"] {
                let both = if own {
                    vec!["reasoning_effort"]
                } else {
                    vec![THINKING_SWITCH, "reasoning_effort"]
                };
                assert_eq!(names(model, Effort::High), both, "{base_url} {model}");
            }
            for (model, effort) in [
                ("gpt-x", Effort::Off),
                ("qwen-x", Effort::Off),
                ("qwen-x", Effort::Max),
            ] {
                let switch = if own { vec![] } else { vec![THINKING_SWITCH] };
                assert_eq!(names(model, effort), switch, "{base_url} {model}");
            }
        }
    }

    /// The body of a first request, with a limit of 50 tokens.
    fn body(api: &str, base_url: &str, req: &InferenceRequest) -> Value {
        let endpoint: EndpointConfig = serde_json::from_value(json!({
            "id": "e", "name": "e", "api": api, "base_url": base_url
        }))
        .expect("endpoint");
        let shape = Shape {
            max_tokens: 50,
            strict_schema: false,
            stream: false,
            stream_usage: false,
            thinking_switch: false,
            effort: false,
            refusal_fallback: false,
        };
        let wire = wire_for(endpoint.api);
        wire.request(&RequestParts::new(wire, &endpoint, "m", req, shape, false))
            .1
    }

    #[test]
    fn openais_own_chat_endpoint_gets_the_limit_by_its_new_name() {
        let req = InferenceRequest::new("hi");
        for (base_url, name, other) in [
            (
                "https://api.openai.com/v1",
                "max_completion_tokens",
                "max_tokens",
            ),
            (
                "https://eu.api.openai.com/v1",
                "max_completion_tokens",
                "max_tokens",
            ),
            (
                "http://127.0.0.1:8000/v1",
                "max_tokens",
                "max_completion_tokens",
            ),
            (
                "https://openrouter.ai/api/v1",
                "max_tokens",
                "max_completion_tokens",
            ),
        ] {
            let body = body("openai_chat", base_url, &req);
            assert_eq!(body[name], 50, "{base_url}");
            assert!(body.get(other).is_none(), "{base_url}");
        }
    }

    #[test]
    fn a_refusal_names_the_parts_of_a_chat_request() {
        let schema = Named {
            schema_field: true,
            schema: true,
            ..Named::default()
        };
        let effort = Named {
            effort: true,
            ..Named::default()
        };
        let switch = Named {
            thinking_switch: true,
            ..Named::default()
        };
        for (refusal, named) in [
            ("Unknown parameter: 'response_format'", schema),
            ("Invalid JSON_SCHEMA", schema),
            (
                "the schema is too deep",
                Named {
                    schema: true,
                    ..Named::default()
                },
            ),
            ("Unsupported parameter: 'reasoning_effort'", effort),
            ("Unknown parameter: 'chat_template_kwargs'", switch),
            ("enable_thinking is not a field", switch),
            (
                "This model does not support thinking",
                Named {
                    effort: true,
                    thinking_switch: true,
                    ..Named::default()
                },
            ),
            (
                "Unknown parameter: 'stream_options'",
                Named {
                    stream_usage: true,
                    ..Named::default()
                },
            ),
            // The count is refused for a schema of its own, which is not the one of the answer.
            (
                "stream_options does not match its schema",
                Named {
                    schema: true,
                    stream_usage: true,
                    ..Named::default()
                },
            ),
            // The parts of other protocols are no parts of this one.
            ("Unknown parameter: 'reasoning'", Named::default()),
            ("Unknown parameter: 'output_config'", Named::default()),
            ("Unknown parameter: 'fallbacks'", Named::default()),
            ("max_tokens is too large", Named::default()),
        ] {
            for wire in [&OPENAI_CHAT, &GOOGLE] {
                assert_eq!(wire.named(refusal), named, "{refusal}");
            }
        }
    }

    #[test]
    fn a_chat_stream_event_tells_a_failure() {
        let shape = Shape {
            max_tokens: 50,
            strict_schema: false,
            stream: true,
            stream_usage: true,
            thinking_switch: false,
            effort: false,
            refusal_fallback: false,
        };
        for wire in [&OPENAI_CHAT, &GOOGLE] {
            let step = |data: &str| {
                let mut answer = Answer::new(None);
                let v: Value = serde_json::from_str(data).expect("event");
                let step = wire.stream(shape).event(data, &v, &mut answer);
                (step, answer.usage)
            };

            let (failed, usage) = step(
                r#"{"error":{"code":503,"message":"overloaded"},"usage":{"prompt_tokens":7,"completion_tokens":2}}"#,
            );
            let Step::Failed(message) = failed else {
                panic!("the error object is a failure");
            };
            assert_eq!(message, r#"{"error":{"code":503,"message":"overloaded"}}"#);
            assert_eq!((usage.input_tokens, usage.output_tokens), (7, 2));

            // An error event without an error object fails in its own words.
            let bare = r#"{"type":"error","message":"gone"}"#;
            assert!(matches!(step(bare).0, Step::Failed(message) if message == bare));

            for data in [
                r#"{"model":"m","choices":[{"delta":{"content":"hi"}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"error":null}"#,
            ] {
                assert!(matches!(step(data).0, Step::More), "{data}");
            }
        }
    }
}
