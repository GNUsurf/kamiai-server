//! Costs come from counted tokens, also for a stream.

use kamiai::Api;
use serde_json::json;

use crate::common::spend_and_failover::{a_stream_counts, costs};

#[tokio::test]
async fn an_answer_costs_what_the_service_counted() {
    costs(
        Api::OpenAiResponses,
        json!({ "status": "completed", "output_text": "hi", "usage": { "input_tokens": 100, "output_tokens": 200 } }),
        300 + 3000,
    )
    .await;
}

#[tokio::test]
async fn a_stream_counts_its_tokens() {
    let all = vec![
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed", "usage": { "input_tokens": 25, "output_tokens": 500 } } }),
    ];
    // Only a chat endpoint has to be asked for the count.
    assert!(!a_stream_counts(Api::OpenAiResponses, all).await);
}
