//! Costs come from counted tokens, also for a stream and for one that broke off.

use kamiai::{Api, Budget, Engine, Error};
use serde_json::json;

use crate::common::spend_and_failover::{
    a_stream_counts, breaks_after, costs, endpoint, listen, priced, within,
};

/// Cached input is counted beside the input here.
#[tokio::test]
async fn an_answer_costs_what_the_service_counted() {
    costs(
        Api::Anthropic,
        json!({ "content": [{ "type": "text", "text": "hi" }], "usage": { "input_tokens": 100, "output_tokens": 200, "cache_read_input_tokens": 1000 } }),
        300 + 3000 + 300,
    )
    .await;
}

#[tokio::test]
async fn a_stream_counts_its_tokens() {
    let all = vec![
        json!({ "type": "message_start", "message": { "usage": { "input_tokens": 25, "output_tokens": 1 } } }),
        json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 500 } }),
        json!({ "type": "message_stop" }),
    ];
    // Only a chat endpoint has to be asked for the count.
    assert!(!a_stream_counts(Api::Anthropic, all).await);
}

/// The service had counted far more than was estimated when the stream broke off.
#[tokio::test]
async fn a_broken_stream_costs_what_was_counted_by_then() {
    let (base, _) = breaks_after(vec![
        json!({ "type": "message_start", "message": { "usage": { "input_tokens": 100_000, "cache_read_input_tokens": 100_000 } } }),
        json!({ "type": "content_block_delta", "delta": { "text": "Half" } }),
    ]);
    let e = Engine::builder()
        .endpoint(endpoint("e", Api::Anthropic, base, vec![priced("m")]))
        .budget(Budget::new(1_000_000))
        .build();
    let (_, end) = listen(&e, &within(1_000_000)).await;
    assert!(matches!(end, Err(Error::Stopped { .. })), "{end:?}");
    let left = e.budget().expect("budget").remaining();
    assert_eq!(left, 1_000_000 - 300_000 - 30_000);
}
