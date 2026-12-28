//! `InferenceResponse::answered_by` reports the model named by the service while keeping `model_id`.

use kamiai::Api;
use serde_json::json;

use crate::common::answered_by::{named_in_stream, named_whole};

#[tokio::test]
async fn non_stream_answered_by() {
    let named = json!({
        "model": "resolved-anth-2026-01-01",
        "stop_reason": "end_turn",
        "content": [{ "type": "text", "text": "hi" }]
    });
    assert_eq!(
        named_whole(Api::Anthropic, named).await.as_deref(),
        Some("resolved-anth-2026-01-01")
    );
    let unnamed = json!({
        "stop_reason": "end_turn",
        "content": [{ "type": "text", "text": "hi" }]
    });
    assert_eq!(named_whole(Api::Anthropic, unnamed).await, None);
}

/// Reads message.model from message_start.
#[tokio::test]
async fn stream_answered_by() {
    let anth_with = [
        json!({ "type": "message_start", "message": { "model": "resolved-anth-1" } }),
        json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" } }),
        json!({ "type": "message_stop" }),
    ];
    assert_eq!(
        named_in_stream(Api::Anthropic, &anth_with).await.as_deref(),
        Some("resolved-anth-1")
    );

    let anth_none = [
        json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" } }),
        json!({ "type": "message_stop" }),
    ];
    assert_eq!(named_in_stream(Api::Anthropic, &anth_none).await, None);
}
