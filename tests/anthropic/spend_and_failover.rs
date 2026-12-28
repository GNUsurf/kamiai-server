//! Costs come from the tokens that Anthropic counted, in a whole answer, a stream and a broken one.

use kamiai::{Api, Budget, Engine, Error};
use serde_json::json;

use crate::common::spend_and_failover::{
    breaks_after, costs, counts_a_stream, endpoint, listen, priced, within,
};

#[tokio::test]
async fn an_answer_costs_what_the_service_counted() {
    // Cached input is counted beside the input here.
    costs(
        Api::Anthropic,
        json!({ "content": [{ "type": "text", "text": "hi" }], "usage": { "input_tokens": 100, "output_tokens": 200, "cache_read_input_tokens": 1000 } }),
        300 + 3000 + 300,
    )
    .await;
}

#[tokio::test]
async fn a_stream_counts_its_tokens() {
    counts_a_stream(
        Api::Anthropic,
        vec![
            json!({ "type": "message_start", "message": { "usage": { "input_tokens": 25, "output_tokens": 1 } } }),
            json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": { "output_tokens": 500 } }),
            json!({ "type": "message_stop" }),
        ],
    )
    .await;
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
