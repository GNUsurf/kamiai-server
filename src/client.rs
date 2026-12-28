//! Requests to HTTP endpoints. What every protocol shares is in `call` (the retry loop),
//! `stream` (server-sent events), `shape` (the optional parts of a request) and `http`. What a
//! protocol does in its own way is behind the `Wire` trait of `wire`, with one adapter each for
//! Anthropic (`anthropic`), OpenAI's Responses API (`openai_responses`), and the Chat Completions
//! API of OpenAI and Google (`openai_chat`).

mod anthropic;
mod call;
mod finish;
mod http;
mod openai_chat;
mod openai_responses;
mod shape;
mod stream;
mod types;
mod wire;

pub(crate) use call::call_endpoint;
pub(crate) use finish::finalize_response;
pub use http::{build_direct_http_client, build_http_client};
pub(crate) use http::{read_body, read_error, read_json};
pub(crate) use types::{Attempt, CallRules, WireOutcome};
pub use types::{
    BoxFuture, CustomBackend, InferenceRequest, InferenceResponse, Message, Picture, Role,
    StopHandle, StreamChunk, Usage, DEFAULT_MAX_TOKENS,
};
pub(crate) use wire::key_refused;
