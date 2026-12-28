//! The OpenAI Chat Completions API, which Google's endpoint speaks too, against stand-in servers.

#[path = "../common/mod.rs"]
mod common;

mod answered_by;
mod effort_and_fallback;
mod server_replies;
mod spend_and_failover;
mod stop_reasons;
