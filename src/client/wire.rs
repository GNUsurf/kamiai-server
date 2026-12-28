//! What a wire protocol has to say for itself, and which adapter speaks for which [`Api`]. The
//! shared code asks the adapter and never looks at the protocol.

use serde_json::{json, Value};

use crate::discovery::EndpointConfig;
use crate::policy::Effort;
use crate::provider::Api;
use crate::quirks::takes_max_effort;
use crate::secret::Secret;

use super::http::{truncate, MAX_ERROR_CHARS};
use super::shape::{Shape, THINKING_SWITCH};
use super::types::{Attempt, InferenceRequest, StreamChunk, Usage, WireOutcome};
use super::{anthropic, openai_chat, openai_responses};

/// The adapter of a protocol. This is the one place that tells the protocols apart.
pub(super) fn wire_for(api: Api) -> &'static dyn Wire {
    match api {
        Api::Anthropic => &anthropic::Anthropic,
        Api::OpenAiResponses => &openai_responses::OpenAiResponses,
        Api::OpenAiChat => &openai_chat::OPENAI_CHAT,
        Api::Google => &openai_chat::GOOGLE,
    }
}

/// True when a service did not accept the key.
pub(crate) fn key_refused(api: Api, status: u16, text: &str) -> bool {
    wire_for(api).key_refused(status, text)
}

/// One wire protocol: its request body, its answers and stream events, its counts, its key and
/// what it says when it refuses.
pub(super) trait Wire: Sync {
    /// True when a stream counts its tokens only if the request asks for it.
    fn counts_a_stream_when_asked(&self) -> bool {
        false
    }

    /// True when the service can let another model answer what the first one declines.
    fn has_refusal_fallback(&self) -> bool {
        false
    }

    /// The field that holds the effort, where a refusal may name it in place of the effort.
    fn effort_holder(&self) -> Option<&'static str> {
        None
    }

    /// The fields that tell a model how hard to think: none, one, or on a chat endpoint also the
    /// switch beside the effort.
    fn effort_fields(
        &self,
        endpoint: &EndpointConfig,
        model_id: &str,
        effort: Option<Effort>,
    ) -> Vec<(&'static str, Value)>;

    /// The address and the body of a request.
    fn request(&self, parts: &RequestParts<'_>) -> (String, Value);

    /// Puts the key into a request.
    fn authorize(&self, rb: reqwest::RequestBuilder, secret: &Secret) -> reqwest::RequestBuilder {
        rb.bearer_auth(secret.expose())
    }

    /// The headers that go with the optional parts of a request.
    fn headers(&self, rb: reqwest::RequestBuilder, _shape: Shape) -> reqwest::RequestBuilder {
        rb
    }

    /// True when the service did not accept the key.
    fn key_refused(&self, status: u16, _text: &str) -> bool {
        matches!(status, 401 | 403)
    }

    /// Reads an answer that came whole.
    fn parse(&self, payload: &Value, shape: Shape) -> WireOutcome;

    /// A reader for the events of one stream.
    fn stream(&self, shape: Shape) -> Box<dyn StreamEvents>;
}

/// What an adapter builds a request from. The optional parts that the server refused are
/// already taken out.
pub(super) struct RequestParts<'a> {
    pub(super) endpoint: &'a EndpointConfig,
    pub(super) base: String,
    pub(super) model_id: &'a str,
    pub(super) req: &'a InferenceRequest,
    pub(super) shape: Shape,
    /// The system text, with the schema in words when the server takes none of its own.
    pub(super) system: String,
    pub(super) effort: Vec<(&'static str, Value)>,
}

impl<'a> RequestParts<'a> {
    pub(super) fn new(
        wire: &dyn Wire,
        endpoint: &'a EndpointConfig,
        model_id: &'a str,
        req: &'a InferenceRequest,
        shape: Shape,
        exact_base: bool,
    ) -> Self {
        let mut effort = wire.effort_fields(endpoint, model_id, req.job.effort);
        effort.retain(|(name, _)| {
            if *name == THINKING_SWITCH {
                shape.thinking_switch
            } else {
                shape.effort
            }
        });
        let system = if req.json_schema.is_some() && !shape.strict_schema {
            shaped_system(&req.system, req.json_schema.as_ref())
        } else {
            req.system.clone()
        };
        Self {
            endpoint,
            base: endpoint.api_base(exact_base),
            model_id,
            req,
            shape,
            system,
            effort,
        }
    }
}

fn shaped_system(system: &str, schema: Option<&Value>) -> String {
    match schema {
        Some(s) => {
            format!("{system}\n\nRespond with a single JSON object matching this schema:\n{s}")
        }
        None => system.to_string(),
    }
}

/// The effort as a level inside the field `name`.
pub(super) fn effort_inside(
    name: &'static str,
    model_id: &str,
    effort: Option<Effort>,
) -> Vec<(&'static str, Value)> {
    let Some(effort) = effort else {
        return Vec::new();
    };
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

/// What a stream has said so far, and the caller who listens to it.
pub(super) struct Answer<'a, 'cb> {
    pub(super) text: String,
    pub(super) usage: Usage,
    pub(super) stop_reason: String,
    pub(super) answered_by: Option<String>,
    /// The length of all text and thinking so far.
    pub(super) told: usize,
    /// True once the caller has a part of the answer.
    pub(super) heard: bool,
    /// True once the endpoint has said why it stopped.
    pub(super) ended: bool,
    on_chunk: Option<&'a mut (dyn FnMut(StreamChunk) + Send + 'cb)>,
}

impl<'a, 'cb> Answer<'a, 'cb> {
    pub(super) fn new(on_chunk: Option<&'a mut (dyn FnMut(StreamChunk) + Send + 'cb)>) -> Self {
        Self {
            text: String::new(),
            usage: Usage::default(),
            stop_reason: "stop".to_string(),
            answered_by: None,
            told: 0,
            heard: false,
            ended: false,
            on_chunk,
        }
    }

    /// Takes a part of the answer and passes it on.
    pub(super) fn say(&mut self, part: &str) {
        self.text.push_str(part);
        self.told += part.len();
        self.heard = true;
        if let Some(cb) = self.on_chunk.as_deref_mut() {
            cb(StreamChunk::Text(part.to_string()));
        }
    }

    /// Passes a part of the thinking on. It is no part of the answer.
    pub(super) fn think(&mut self, part: &str) {
        self.told += part.len();
        self.heard = true;
        if let Some(cb) = self.on_chunk.as_deref_mut() {
            cb(StreamChunk::Reasoning(part.to_string()));
        }
    }

    /// The answer as it stands.
    pub(super) fn outcome(self, attempts: Vec<Attempt>) -> WireOutcome {
        WireOutcome {
            text: self.text,
            usage: self.usage,
            stop_reason: self.stop_reason,
            detail: String::new(),
            answered_by: self.answered_by,
            attempts,
        }
    }
}

/// What the shared reader does after an event.
pub(super) enum Step {
    /// Go on reading.
    More,
    /// The answer is whole: give it back as it stands.
    Done,
    /// The stream has said its last word: stop reading and finish.
    Close,
    /// The service reported a failure, in these words.
    Failed(String),
}

/// The events of one stream, in the words of one protocol.
pub(super) trait StreamEvents: Send {
    /// Takes one event, as text and as JSON, into the answer.
    fn event(&mut self, data: &str, v: &Value, answer: &mut Answer<'_, '_>) -> Step;

    /// True when a stream may close without saying why, and still be whole.
    fn may_close_unsaid(&self) -> bool {
        false
    }

    /// The outcome of a stream that came to its end.
    fn finish(&mut self, answer: Answer<'_, '_>) -> WireOutcome {
        answer.outcome(Vec::new())
    }
}

/// The failure that an event reports, if it reports one. Every protocol can do so after the
/// answer has begun, and a server may do it in the words of another protocol.
pub(super) fn stream_failure(data: &str, v: &Value) -> Option<String> {
    match v["type"].as_str() {
        Some("response.failed") => Some(error_detail(&v["response"])),
        Some("error") if v.get("error").is_none() => Some(truncate(data, MAX_ERROR_CHARS)),
        _ => Some(error_detail(v)).filter(|d| !d.is_empty()),
    }
}

/// The error object of a payload or stream event as text, or nothing when there is none.
pub(super) fn error_detail(v: &Value) -> String {
    match v.get("error") {
        Some(e) if !e.is_null() => truncate(&json!({ "error": e }).to_string(), MAX_ERROR_CHARS),
        _ => String::new(),
    }
}

pub(super) fn non_empty_str(v: &Value) -> Option<String> {
    v.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Takes over the counts that a `usage` object holds, each from its own place. A stream may give
/// them in parts, and each count is a total so far, so a later one replaces an earlier one.
pub(super) fn take_counts(
    usage: &mut Usage,
    input: &Value,
    output: &Value,
    cached: &Value,
    reasoning: &Value,
) {
    usage.input_tokens = input.as_u64().unwrap_or(usage.input_tokens);
    usage.output_tokens = output.as_u64().unwrap_or(usage.output_tokens);
    usage.cache_read_tokens = cached.as_u64().unwrap_or(usage.cache_read_tokens);
    usage.reasoning_tokens = reasoning
        .as_u64()
        .map(|n| n as u32)
        .or(usage.reasoning_tokens);
}
