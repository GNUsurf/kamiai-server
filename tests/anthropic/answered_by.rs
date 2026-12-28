//! `InferenceResponse::answered_by` reports the model named by Anthropic while keeping `model_id`.

use kamiai::Api;
use serde_json::json;

use crate::common::answered_by::{engine, request, serve_body};
use crate::common::events;

#[tokio::test]
async fn non_stream_answered_by_on_anthropic() {
    let cases = [
        (
            json!({
                "model": "resolved-anth-2026-01-01",
                "stop_reason": "end_turn",
                "content": [{ "type": "text", "text": "hi" }]
            }),
            Some("resolved-anth-2026-01-01"),
        ),
        (
            json!({
                "stop_reason": "end_turn",
                "content": [{ "type": "text", "text": "hi" }]
            }),
            None,
        ),
    ];

    for (payload, expected) in cases {
        let base_url = serve_body(payload.to_string());
        let resp = engine(Api::Anthropic, base_url)
            .infer(&request())
            .await
            .expect("infer");
        assert_eq!(resp.model_id, "requested-alias");
        assert_eq!(resp.answered_by.as_deref(), expected);
    }
}

#[tokio::test]
async fn stream_answered_by_on_anthropic() {
    // Reads message.model from message_start.
    let anth_with = events(&[
        json!({ "type": "message_start", "message": { "model": "resolved-anth-1" } }),
        json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" } }),
        json!({ "type": "message_stop" }),
    ]);
    let resp = engine(Api::Anthropic, serve_body(anth_with))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("anthropic stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by.as_deref(), Some("resolved-anth-1"));

    let anth_none = events(&[
        json!({ "type": "content_block_delta", "delta": { "text": "hi" } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" } }),
        json!({ "type": "message_stop" }),
    ]);
    let resp = engine(Api::Anthropic, serve_body(anth_none))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("anthropic none stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by, None);
}
