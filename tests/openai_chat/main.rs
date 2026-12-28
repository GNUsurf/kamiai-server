//! The OpenAI Chat Completions API, as OpenAI, self-hosted servers and Google speak it, against
//! stand-in servers on this machine. One module per subject.

#[path = "../common/mod.rs"]
mod common;

mod answered_by;
mod effort_and_fallback;
mod server_replies;
mod spend_and_failover;
mod stop_reasons;
