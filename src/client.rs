//! The client of the HTTP endpoints. The shared parts know nothing of a wire protocol: they ask
//! the adapter of the endpoint's [`Api`](crate::provider::Api), and each adapter keeps one
//! protocol to itself.
//!
//! - `types`: what a caller asks and gets, and what one attempt on the wire gives the engine.
//! - `http`: the HTTP client and the reading of whole bodies.
//! - `shape`: the optional parts of a request and the steps back from them.
//! - `wire`: the adapter trait and the choice of the adapter.
//! - `call`: one call, asked again with less when a server refuses a part of it.
//! - `stream`: the lines of a stream, its cancellation and its size.
//! - `anthropic`, `openai_responses`, `openai_chat`: the adapters. OpenAI Chat and Google share
//!   one, as Google speaks the same protocol.

mod anthropic;
mod call;
mod http;
mod openai_chat;
mod openai_responses;
mod shape;
mod stream;
mod types;
mod wire;

pub(crate) use call::{call_endpoint, finalize_response};
pub use http::{build_direct_http_client, build_http_client};
pub(crate) use http::{read_body, read_error, read_json};
pub(crate) use types::{Attempt, CallRules, WireOutcome};
pub use types::{
    BoxFuture, CustomBackend, InferenceRequest, InferenceResponse, Message, Picture, Role,
    StopHandle, StreamChunk, Usage, DEFAULT_MAX_TOKENS,
};
pub(crate) use wire::key_refused;
