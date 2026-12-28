//! `InferenceResponse::answered_by` reports the model named by the service while keeping `model_id`.

use kamiai::Api;
use serde_json::json;

use crate::common::answered_by::{named_in_stream, named_whole};

#[tokio::test]
async fn non_stream_answered_by() {
    let named = json!({
        "model": "resolved-resp-2026-01-01",
        "status": "completed",
        "output_text": "hi"
    });
    assert_eq!(
        named_whole(Api::OpenAiResponses, named).await.as_deref(),
        Some("resolved-resp-2026-01-01")
    );
    let unnamed = json!({
        "status": "completed",
        "output_text": "hi"
    });
    assert_eq!(named_whole(Api::OpenAiResponses, unnamed).await, None);
}

/// Reads response.model from response.created, or response.completed.
#[tokio::test]
async fn stream_answered_by() {
    let resp_created = [
        json!({ "type": "response.created", "response": { "model": "resolved-resp-created" } }),
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed" } }),
    ];
    assert_eq!(
        named_in_stream(Api::OpenAiResponses, &resp_created)
            .await
            .as_deref(),
        Some("resolved-resp-created")
    );

    let resp_completed = [
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed", "model": "resolved-resp-completed" } }),
    ];
    assert_eq!(
        named_in_stream(Api::OpenAiResponses, &resp_completed)
            .await
            .as_deref(),
        Some("resolved-resp-completed")
    );

    let resp_none = [
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed" } }),
    ];
    assert_eq!(
        named_in_stream(Api::OpenAiResponses, &resp_none).await,
        None
    );
}
