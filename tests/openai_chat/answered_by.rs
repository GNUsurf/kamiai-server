//! `InferenceResponse::answered_by` reports the model named by a chat endpoint while keeping
//! `model_id`.

use kamiai::{Api, Budget, EndpointConfig, Engine, InferenceRequest, ModelInfo, SpendPolicy};
use serde_json::json;

use crate::common::answered_by::{engine, request, serve_body};
use crate::common::events;

#[tokio::test]
async fn non_stream_answered_by_on_a_chat_endpoint() {
    let cases = [
        (
            json!({
                "model": "resolved-chat-2026-01-01",
                "choices": [{ "message": { "content": "hi" }, "finish_reason": "stop" }]
            }),
            Some("resolved-chat-2026-01-01"),
        ),
        (
            json!({
                "choices": [{ "message": { "content": "hi" }, "finish_reason": "stop" }]
            }),
            None,
        ),
    ];

    for (payload, expected) in cases {
        let base_url = serve_body(payload.to_string());
        let resp = engine(Api::OpenAiChat, base_url)
            .infer(&request())
            .await
            .expect("infer");
        assert_eq!(resp.model_id, "requested-alias");
        assert_eq!(resp.answered_by.as_deref(), expected);
    }
}

#[tokio::test]
async fn stream_answered_by_on_a_chat_endpoint() {
    // Keeps the first chunk that reports a model.
    let chat_with = events(&[
        json!({ "choices": [{ "delta": { "content": "a" } }] }),
        json!({ "model": "resolved-chat-1", "choices": [{ "delta": { "content": "b" } }] }),
        json!({ "model": "other-chat", "choices": [{ "delta": { "content": "c" }, "finish_reason": "stop" }] }),
    ]);
    let resp = engine(Api::OpenAiChat, serve_body(chat_with))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("chat stream");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by.as_deref(), Some("resolved-chat-1"));

    let chat_none =
        events(&[json!({ "choices": [{ "delta": { "content": "a" }, "finish_reason": "stop" }] })]);
    let resp = engine(Api::OpenAiChat, serve_body(chat_none))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("chat stream none");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by, None);
}

#[tokio::test]
async fn pricing_and_model_id_remain_based_on_requested_model() {
    let mut model = ModelInfo::unknown("requested-alias");
    model.input_per_mtok = Some(3.0);
    model.output_per_mtok = Some(15.0);

    let payload = json!({
        "model": "resolved-other",
        "choices": [{ "message": { "content": "hi" }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 100, "completion_tokens": 50 }
    })
    .to_string();
    let engine = Engine::builder()
        .endpoint(EndpointConfig {
            id: "paid".into(),
            name: "Paid".into(),
            api: Api::OpenAiChat,
            base_url: serve_body(payload),
            key_service: None,
            free: false,
            locality_override: None,
            static_models: vec![model],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        })
        .budget(Budget::new(1_000_000))
        .build();

    let mut req = InferenceRequest::new("hello");
    req.policy.spend = SpendPolicy::Budgeted {
        limit_microdollars: 1_000_000,
    };
    let resp = engine.infer(&req).await.expect("paid infer");
    assert_eq!(resp.model_id, "requested-alias");
    assert_eq!(resp.answered_by.as_deref(), Some("resolved-other"));
    assert!(resp.cost_microdollars.is_some());
    assert!(engine.budget().expect("budget").spent_microdollars > 0);
}
