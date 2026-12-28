use serde_json::{json, Value};

use super::http::{truncate, MAX_ERROR_CHARS};
use super::shape::{Named, Shape};
use super::stream::Events;
use super::types::{InferenceRequest, Usage, WireOutcome};
use super::{anthropic, openai_chat, openai_responses};
use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::provider::Api;
use crate::quirks::takes_max_effort;
use crate::secret::Secret;

/// What one protocol does with a request and its answer. The shared code asks it, and never
/// looks at the protocol itself.
pub(super) trait Wire: Sync {
    /// The fields that tell a model how hard to think: none, one, or on a chat endpoint also the
    /// switch beside the effort.
    fn effort_fields(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        effort: Effort,
    ) -> Vec<(&'static str, Value)>;

    /// True when the tokens of a stream are counted only if the request asks for it.
    fn counts_a_stream_when_asked(&self) -> bool {
        false
    }

    /// True when another model can answer what the asked one declines.
    fn has_refusal_fallback(&self) -> bool {
        false
    }

    /// The address and the body of a request.
    fn request(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        req: &InferenceRequest,
        shape: Shape,
        exact_base: bool,
    ) -> (String, Value);

    /// Puts in the key, when there is one, and what else the protocol has in its headers.
    fn headers(
        &self,
        rb: reqwest::RequestBuilder,
        key: Option<&Secret>,
        shape: Shape,
    ) -> reqwest::RequestBuilder;

    /// True when the service did not accept the key.
    fn key_refused(&self, status: u16, _text: &str) -> bool {
        matches!(status, 401 | 403)
    }

    /// The optional parts that a refusal, in lower case, names.
    fn named(&self, refusal: &str) -> Named;

    /// An answer that came whole.
    fn answer(&self, payload: &Value, shape: Shape) -> WireOutcome;

    /// Takes over the counts that a `usage` object holds. A stream may give them in parts, and
    /// each count is a total so far, so a later one replaces an earlier one.
    fn read_usage(&self, usage: &mut Usage, v: &Value);

    /// Where the event of a failure in a stream holds the count.
    fn failure_usage<'a>(&self, event: &'a Value) -> &'a Value {
        &event["usage"]
    }

    /// True when a stream always says that the answer ended, so that one without it is only a
    /// part.
    fn stream_always_ends(&self) -> bool {
        true
    }

    /// Reads the events of one stream.
    fn events(&self, shape: Shape) -> Box<dyn Events>;
}

/// The one place that tells the protocols apart.
pub(super) fn wire_for(api: Api) -> &'static dyn Wire {
    match api {
        Api::Anthropic => &anthropic::Anthropic,
        Api::OpenAiResponses => &openai_responses::OpenAiResponses,
        Api::OpenAiChat => &openai_chat::OPENAI_CHAT,
        Api::Google => &openai_chat::GOOGLE,
    }
}

/// True when a service did not accept the key. Google answers a wrong or missing key with a
/// plain 400, and only its message tells that from a request it did not understand.
pub(crate) fn key_refused(api: Api, status: u16, text: &str) -> bool {
    wire_for(api).key_refused(status, text)
}

/// The fields for the effort of a request, when it asks for one.
pub(super) fn effort_fields(
    wire: &dyn Wire,
    endpoint: &EndpointConfig,
    model_id: &str,
    effort: Option<Effort>,
) -> Vec<(&'static str, Value)> {
    effort.map_or_else(Vec::new, |e| wire.effort_fields(endpoint, model_id, e))
}

/// An effort inside a field of the given name, for the protocols that have it so.
pub(super) fn effort_inside(
    name: &'static str,
    model_id: &str,
    effort: Effort,
) -> Vec<(&'static str, Value)> {
    // Some models of both makers refuse to be told not to think, so `Off` leaves it to them.
    let level = match effort {
        Effort::Off => None,
        Effort::Low => Some("low"),
        Effort::Medium => Some("medium"),
        Effort::Max if takes_max_effort(model_id) => Some("max"),
        Effort::High | Effort::Max => Some("high"),
    };
    level
        .map(|l| (name, json!({ "effort": l })))
        .into_iter()
        .collect()
}

/// The system prompt, with the schema in it once the server has refused the schema's own field.
pub(super) fn system_text(req: &InferenceRequest, shape: Shape) -> String {
    match &req.json_schema {
        Some(s) if !shape.strict_schema => format!(
            "{}\n\nRespond with a single JSON object matching this schema:\n{s}",
            req.system
        ),
        _ => req.system.clone(),
    }
}

pub(super) fn non_empty_str(v: &Value) -> Option<String> {
    v.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// The error object of a payload or stream event as text, or nothing when there is none.
pub(super) fn error_detail(v: &Value) -> String {
    match v.get("error") {
        Some(e) if !e.is_null() => truncate(&json!({ "error": e }).to_string(), MAX_ERROR_CHARS),
        _ => String::new(),
    }
}

/// What a stream event says went wrong, when it tells a failure. Every protocol can report one
/// after the answer has begun. `data` is the event as it came.
pub(super) fn stream_failure(event: &Value, data: &str) -> Option<String> {
    match event["type"].as_str() {
        Some("response.failed") => Some(error_detail(&event["response"])),
        Some("error") if event.get("error").is_none() => Some(truncate(data, MAX_ERROR_CHARS)),
        _ => Some(error_detail(event)).filter(|d| !d.is_empty()),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::client) fn endpoint(api: &str, base_url: &str) -> EndpointConfig {
        serde_json::from_value(json!({
            "id": "e", "name": "e", "api": api, "base_url": base_url
        }))
        .expect("endpoint")
    }

    /// A failure in a stream as the shared reader sees it: what went wrong, and the count that
    /// the protocol takes from the event.
    pub(in crate::client) fn failure(wire: &dyn Wire, event: Value) -> Option<(String, Usage)> {
        let message = stream_failure(&event, &event.to_string())?;
        let mut usage = Usage::default();
        wire.read_usage(&mut usage, wire.failure_usage(&event));
        Some((message, usage))
    }
}
