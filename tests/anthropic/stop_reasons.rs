//! Why an answer ended early is reported, and Anthropic always gets a token limit.

use kamiai::{
    Api, Budget, EndpointConfig, Engine, Error, InferenceRequest, ModelInfo, SpendPolicy,
};
use serde_json::json;

use crate::common::events;
use crate::common::stop_reasons::{
    fails_inside_a_stream, limits_sent, serve, stopped, stops_without_a_stream,
};

#[tokio::test]
async fn an_early_stop_is_told_by_its_reason() {
    for reason in ["refusal", "max_tokens"] {
        let end = [
            json!({ "type": "message_delta", "delta": { "stop_reason": reason } }),
            json!({ "type": "message_stop" }),
        ];
        assert_eq!(stopped(Api::Anthropic, &end).await.0, reason);
    }
}

#[tokio::test]
async fn an_error_inside_a_stream_is_not_lost() {
    let error = json!({ "code": "quota", "message": "used up" });
    fails_inside_a_stream(Api::Anthropic, json!({ "type": "error", "error": error })).await;
}

#[tokio::test]
async fn half_a_stream_is_not_an_answer() {
    let half = json!({ "type": "content_block_delta", "delta": { "text": "{\"a\":1}" } });
    assert_eq!(stopped(Api::Anthropic, &[half]).await.0, "unfinished");
    // A reason that was given counts, also when the last event is missing.
    let said = json!({ "type": "message_delta", "delta": { "stop_reason": "refusal" } });
    assert_eq!(stopped(Api::Anthropic, &[said]).await.0, "refusal");
}

#[tokio::test]
async fn an_answer_that_broke_off_is_paid_for_and_not_asked_for_again() {
    let half = events(&[json!({ "type": "content_block_delta", "delta": { "text": "Half" } })]);
    let (first, seen) = serve(half.clone(), usize::MAX);
    let (second, unseen) = serve(half, usize::MAX);
    let paid = |id: &str, base_url| {
        let mut m = ModelInfo::unknown("m");
        (m.input_per_mtok, m.output_per_mtok) = (Some(3.0), Some(15.0));
        EndpointConfig {
            id: id.into(),
            name: id.into(),
            api: Api::Anthropic,
            base_url,
            key_service: None,
            free: false,
            locality_override: None,
            static_models: vec![m],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        }
    };
    let engine = Engine::builder()
        .endpoint(paid("a", first))
        .endpoint(paid("b", second))
        .budget(Budget::new(1_000_000))
        .build();
    let mut r = InferenceRequest::new("hi");
    r.policy.spend = SpendPolicy::Budgeted {
        limit_microdollars: 1_000_000,
    };
    let mut heard = String::new();
    let end = engine
        .infer_stream(&r, &mut |c| {
            if let kamiai::StreamChunk::Text(t) = c {
                heard += &t;
            }
        })
        .await;
    assert!(matches!(end, Err(Error::Stopped { .. })), "{end:?}");
    assert_eq!(heard, "Half");
    assert_eq!(
        (
            seen.lock().expect("lock").len(),
            unseen.lock().expect("lock").len()
        ),
        (1, 0)
    );
    assert!(engine.budget().expect("budget").spent_microdollars > 0);
}

#[tokio::test]
async fn an_early_stop_is_told_without_a_stream_too() {
    stops_without_a_stream(
        Api::Anthropic,
        json!({ "stop_reason": "refusal", "content": [] }),
        "refusal",
    )
    .await;
}

#[tokio::test]
async fn a_limit_of_zero_means_the_default() {
    assert_eq!(
        limits_sent(Api::Anthropic, "max_tokens").await,
        (json!(kamiai::DEFAULT_MAX_TOKENS), json!(77))
    );
}

#[tokio::test]
async fn a_non_stream_answer_that_stopped_is_paid_for_and_not_asked_for_again() {
    let refusal = json!({ "stop_reason": "refusal", "content": [] }).to_string();
    let (first, seen) = serve(refusal.clone(), usize::MAX);
    let (second, unseen) = serve(refusal, usize::MAX);
    let paid = |id: &str, base_url| {
        let mut m = ModelInfo::unknown("m");
        (m.input_per_mtok, m.output_per_mtok) = (Some(3.0), Some(15.0));
        EndpointConfig {
            id: id.into(),
            name: id.into(),
            api: Api::Anthropic,
            base_url,
            key_service: None,
            free: false,
            locality_override: None,
            static_models: vec![m],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        }
    };
    let engine = Engine::builder()
        .endpoint(paid("a", first))
        .endpoint(paid("b", second))
        .budget(Budget::new(1_000_000))
        .build();
    let mut r = InferenceRequest::new("hi");
    r.json_schema = Some(json!({ "type": "object" }));
    r.policy.spend = SpendPolicy::Budgeted {
        limit_microdollars: 1_000_000,
    };
    let end = engine.infer(&r).await;
    assert!(
        matches!(end, Err(Error::Stopped { ref reason, .. }) if reason == "refusal"),
        "{end:?}"
    );
    assert_eq!(
        (
            seen.lock().expect("lock").len(),
            unseen.lock().expect("lock").len()
        ),
        (1, 0)
    );
    assert!(engine.budget().expect("budget").spent_microdollars > 0);
}
