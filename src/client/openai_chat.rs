use serde_json::{json, Value};

use super::shape::{names, Named, Shape, THINKING_SWITCH};
use super::stream::{Events, Next, Partial, Said};
use super::types::{InferenceRequest, StreamChunk, Usage, WireOutcome};
use super::wire::{effort_fields, error_detail, non_empty_str, system_text, Wire};
use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::quirks::{quirks_for_model, ThinkingStyle};
use crate::secret::Secret;

/// The Chat Completions API, as OpenAI and self-hosted servers speak it, and as Google does.
pub(super) struct OpenAiChat {
    /// Google's form of it, which differs in a few places.
    google: bool,
}

pub(super) const OPENAI_CHAT: OpenAiChat = OpenAiChat { google: false };
pub(super) const GOOGLE: OpenAiChat = OpenAiChat { google: true };

impl Wire for OpenAiChat {
    fn effort_fields(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        effort: Effort,
    ) -> Vec<(&'static str, Value)> {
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

    fn counts_a_stream_when_asked(&self) -> bool {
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
        let quirks = quirks_for_model(model_id);
        let system_text = system_text(req, shape);
        let mut msgs = Vec::with_capacity(req.messages.len() + 1);
        if !system_text.is_empty() {
            msgs.push(json!({ "role": "system", "content": system_text }));
        }
        for m in &req.messages {
            if m.pictures.is_empty() {
                msgs.push(json!({ "role": m.role, "content": m.text }));
            } else {
                let mut parts: Vec<Value> = m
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
                parts.push(json!({ "type": "text", "text": m.text }));
                msgs.push(json!({ "role": m.role, "content": parts }));
            }
        }
        let mut body = json!({
            "model": model_id,
            "messages": msgs,
            "stream": shape.stream,
        });
        if shape.stream_usage {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if shape.max_tokens > 0 {
            // OpenAI's reasoning models refuse the old name, and other servers may not know
            // the new one.
            let limit = if is_openai(&endpoint.base_url) {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            body[limit] = json!(shape.max_tokens);
        }
        if let Some(schema) = &req.json_schema {
            if shape.strict_schema && quirks.supports_strict_schema {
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
        for (name, value) in effort {
            body[name] = value;
        }
        (format!("{base}/chat/completions"), body)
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

    /// Google answers a wrong or missing key with a plain 400, and only its message tells that
    /// from a request it did not understand.
    fn key_refused(&self, status: u16, text: &str) -> bool {
        matches!(status, 401 | 403) || (self.google && status == 400 && google_refuses_key(text))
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
        let effort = names(refusal, &["effort"])
            || (names(refusal, &["thinking"]) && !names(refusal, &["enable_thinking"]));
        Named {
            schema_field,
            schema: schema_field || names(refusal, &["schema"]),
            effort,
            switch: names(refusal, &[THINKING_SWITCH, "thinking"]),
            stream_usage: names(refusal, &["stream_options"]),
            fallback: false,
        }
    }

    fn answer(&self, payload: &Value, _shape: Shape) -> WireOutcome {
        let mut usage = Usage::default();
        self.read_usage(&mut usage, &payload["usage"]);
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

    fn read_usage(&self, usage: &mut Usage, v: &Value) {
        read_usage(self.google, usage, v);
    }

    /// Some chat servers close the stream without a last word. Google always sends one.
    fn stream_always_ends(&self) -> bool {
        self.google
    }

    fn events(&self, _shape: Shape) -> Box<dyn Events> {
        Box::new(ChatEvents {
            google: self.google,
        })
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

fn read_usage(google: bool, usage: &mut Usage, v: &Value) {
    usage.input_tokens = v["prompt_tokens"].as_u64().unwrap_or(usage.input_tokens);
    usage.output_tokens = v["completion_tokens"]
        .as_u64()
        .unwrap_or(usage.output_tokens);
    usage.cache_read_tokens = v["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(usage.cache_read_tokens);
    if google {
        // Thinking is charged as output, but Google counts it only in the total.
        let beyond_input = v["total_tokens"]
            .as_u64()
            .unwrap_or(0)
            .saturating_sub(usage.input_tokens);
        usage.output_tokens = usage.output_tokens.max(beyond_input);
    }
    usage.reasoning_tokens = v["completion_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .map(|n| n as u32)
        .or(usage.reasoning_tokens);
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

struct ChatEvents {
    google: bool,
}

impl Events for ChatEvents {
    fn event(&mut self, v: &Value, so_far: &mut Partial, said: &mut Said<'_, '_>) -> Next {
        if so_far.answered_by.is_none() {
            so_far.answered_by = non_empty_str(&v["model"]);
        }
        if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
            if !r.is_empty() {
                said.say(StreamChunk::Reasoning(r.to_string()));
            }
        }
        let d = content_text(&v["choices"][0]["delta"]["content"]);
        if !d.is_empty() {
            so_far.text.push_str(&d);
            said.say(StreamChunk::Text(d));
        }
        if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
            so_far.ended = true;
            so_far.stop_reason = fr.to_string();
        }
        read_usage(self.google, &mut so_far.usage, &v["usage"]);
        Next::More
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::shape::tests::plain;
    use crate::client::wire::tests::{endpoint, failure};

    /// Not with a stand-in server, as the address itself decides here. Nothing is sent.
    #[test]
    fn openais_own_chat_endpoint_never_gets_the_switch_of_self_hosted_servers() {
        for (base_url, own) in [
            ("https://api.openai.com/v1", true),
            ("https://eu.api.openai.com/v1", true),
            ("http://127.0.0.1:8000/v1", false),
            ("https://api.openai.com.example.com/v1", false),
        ] {
            let endpoint = endpoint("open_ai_chat", base_url);
            let names = |model: &str, effort| -> Vec<&str> {
                effort_fields(&OPENAI_CHAT, &endpoint, model, Some(effort))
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
            let endpoint = endpoint("openai_chat", base_url);
            let (_, body) = OPENAI_CHAT.request(&endpoint, "m", &req, plain(), false);
            assert_eq!(body[name], 50, "{base_url}");
            assert!(body.get(other).is_none(), "{base_url}");
        }
    }

    #[test]
    fn a_refusal_names_the_parts_of_a_chat_request() {
        let none = Named::default();
        for (refusal, parts) in [
            (
                "Unknown parameter: 'response_format.json_schema'",
                Named {
                    schema_field: true,
                    schema: true,
                    ..none
                },
            ),
            (
                "Invalid schema: too deep",
                Named {
                    schema: true,
                    ..none
                },
            ),
            (
                "Unrecognized request argument supplied: reasoning_effort",
                Named {
                    effort: true,
                    ..none
                },
            ),
            (
                "Extra inputs are not permitted: chat_template_kwargs",
                Named {
                    switch: true,
                    ..none
                },
            ),
            (
                "enable_thinking is not supported",
                Named {
                    switch: true,
                    ..none
                },
            ),
            (
                "this model does not support thinking",
                Named {
                    effort: true,
                    switch: true,
                    ..none
                },
            ),
            (
                "Unknown parameter: 'stream_options'",
                Named {
                    stream_usage: true,
                    ..none
                },
            ),
            // The fields around the effort of the other protocols mean nothing here, and there
            // is no other model to fall back to.
            ("output_config: Extra inputs are not permitted", none),
            ("reasoning is not supported", none),
            ("fallbacks: Extra inputs are not permitted", none),
            ("bad request", none),
        ] {
            // Google's form reads a refusal in the same way.
            for wire in [&OPENAI_CHAT, &GOOGLE] {
                assert_eq!(wire.named(&refusal.to_lowercase()), parts, "{refusal}");
            }
        }
    }

    #[test]
    fn a_chat_stream_event_tells_a_failure() {
        let event = json!({
            "error": { "message": "The server had an error", "type": "server_error" },
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": 4,
                "total_tokens": 20,
                "prompt_tokens_details": { "cached_tokens": 2 },
                "completion_tokens_details": { "reasoning_tokens": 3 }
            }
        });
        let said =
            json!({ "error": { "message": "The server had an error", "type": "server_error" } })
                .to_string();
        let (message, usage) = failure(&OPENAI_CHAT, event.clone()).expect("a failure");
        assert_eq!(message, said);
        assert_eq!(
            usage,
            Usage {
                input_tokens: 9,
                output_tokens: 4,
                cache_read_tokens: 2,
                reasoning_tokens: Some(3),
            }
        );
        // Google counts the thinking only in the total.
        let (message, usage) = failure(&GOOGLE, event).expect("a failure");
        assert_eq!(message, said);
        assert_eq!(usage.output_tokens, 11);

        let bare = json!({ "type": "error", "message": "gone" });
        let (message, usage) = failure(&OPENAI_CHAT, bare.clone()).expect("a failure");
        assert_eq!(message, bare.to_string());
        assert_eq!(usage, Usage::default());

        for event in [
            json!({ "model": "m", "choices": [{ "delta": { "content": "error" } }] }),
            json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }], "error": null }),
            json!({ "choices": [], "usage": { "prompt_tokens": 1 } }),
        ] {
            for wire in [&OPENAI_CHAT, &GOOGLE] {
                assert!(failure(wire, event.clone()).is_none(), "{event}");
            }
        }
    }
}
