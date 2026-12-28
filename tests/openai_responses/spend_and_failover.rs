//! Costs come from the tokens that the Responses API counted, in a whole answer and in a stream.

use kamiai::Api;
use serde_json::json;

use crate::common::spend_and_failover::{costs, counts_a_stream};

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
    counts_a_stream(
        Api::OpenAiResponses,
        vec![
            json!({ "type": "response.output_text.delta", "delta": "hi" }),
            json!({ "type": "response.completed", "response": { "status": "completed", "usage": { "input_tokens": 25, "output_tokens": 500 } } }),
        ],
    )
    .await;
}
