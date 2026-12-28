//! What the tests of every protocol share: stand-in servers, engines and requests, in one module
//! for each group of tests.
#![allow(dead_code)]

pub mod answered_by;
pub mod effort_and_fallback;
pub mod server_replies;
pub mod spend_and_failover;
pub mod stop_reasons;

use serde_json::Value;

/// The events of a stream, as a server sends them.
pub fn events(all: &[Value]) -> String {
    all.iter().map(|v| format!("data: {v}\n\n")).collect()
}
