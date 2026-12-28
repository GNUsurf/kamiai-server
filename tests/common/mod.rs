//! Stand-in servers and helpers that the tests of every protocol share, one module per subject.
//! Nothing in here speaks a protocol: what a protocol says is in the tests of that protocol,
//! which hand it over where a shared check needs it.

#![allow(dead_code)]

pub mod answered_by;
pub mod effort_and_fallback;
pub mod server_replies;
pub mod spend_and_failover;
pub mod stop_reasons;
