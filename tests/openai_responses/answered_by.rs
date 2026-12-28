//! `InferenceResponse::answered_by` reports the model named by the Responses API while keeping
//! `model_id`.

use kamiai::Api;
use serde_json::json;

use crate::common::answered_by::{engine, request, serve_body};
use crate::common::events;

#[tokio::test]
async fn non_stream_answered_by_on_the_responses_api() {
    let cases = [
        (
            json!({
                "model": "resolved-resp-2026-01-01",
                "status": "completed",
                "output_text": "hi"
            }),
            Some("resolved-resp-2026-01-01"),
        ),
        (
            json!({
                "status": "completed",
                "output_text": "hi"
            }),
            None,
        ),
    ];

    for (payload, expected) in cases {
        let base_url = serve_body(payload.to_string());
        let resp = engine(Api::OpenAiResponses, base_url)
            .infer(&request())
            .await
            .expect("infer");
        assert_eq!(resp.model_id, "requested-alias");
        assert_eq!(resp.answered_by.as_deref(), expected);
    }
}

#[tokio::test]
async fn stream_answered_by_on_the_responses_api() {
    // Reads response.model from response.created, or response.completed.
    let resp_created = events(&[
        json!({ "type": "response.created", "response": { "model": "resolved-resp-created" } }),
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed" } }),
    ]);
    let resp = engine(Api::OpenAiResponses, serve_body(resp_created))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("responses created stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by.as_deref(), Some("resolved-resp-created"));

    let resp_completed = events(&[
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed", "model": "resolved-resp-completed" } }),
    ]);
    let resp = engine(Api::OpenAiResponses, serve_body(resp_completed))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("responses completed stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by.as_deref(), Some("resolved-resp-completed"));

    let resp_none = events(&[
        json!({ "type": "response.output_text.delta", "delta": "hi" }),
        json!({ "type": "response.completed", "response": { "status": "completed" } }),
    ]);
    let resp = engine(Api::OpenAiResponses, serve_body(resp_none))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("responses none stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by, None);
}
