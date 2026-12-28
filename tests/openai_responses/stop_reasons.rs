//! Why an answer ended early is reported, and the token limit can be left out.

use kamiai::Api;
use serde_json::{json, Value};

use crate::common::stop_reasons::{a_failure_is_told, limits_sent, stopped, stopped_whole};

#[tokio::test]
async fn an_early_stop_is_told_by_its_reason() {
    let cut = [
        json!({ "type": "response.incomplete", "response": { "status": "incomplete", "incomplete_details": { "reason": "max_output_tokens" } } }),
    ];
    assert_eq!(
        stopped(Api::OpenAiResponses, &cut).await.0,
        "max_output_tokens"
    );
    let no = [
        json!({ "type": "response.refusal.done" }),
        json!({ "type": "response.completed", "response": { "status": "completed" } }),
    ];
    assert_eq!(stopped(Api::OpenAiResponses, &no).await.0, "refusal");
}

#[tokio::test]
async fn an_error_inside_a_stream_is_not_lost() {
    let error = json!({ "code": "quota", "message": "used up" });
    for event in [
        json!({ "type": "response.failed", "response": { "status": "failed", "error": error } }),
        json!({ "type": "error", "code": "quota", "message": "used up" }),
    ] {
        a_failure_is_told(Api::OpenAiResponses, event).await;
    }
}

#[tokio::test]
async fn half_a_stream_is_not_an_answer() {
    let half = json!({ "type": "response.output_text.delta", "delta": "{\"a\":1}" });
    assert_eq!(stopped(Api::OpenAiResponses, &[half]).await.0, "unfinished");
}

#[tokio::test]
async fn an_early_stop_is_told_without_a_stream_too() {
    for (answer, reason) in [
        (
            json!({ "status": "incomplete", "incomplete_details": { "reason": "max_output_tokens" }, "output": [] }),
            "max_output_tokens",
        ),
        (
            json!({ "status": "completed", "output": [{ "content": [{ "type": "refusal", "refusal": "no" }] }] }),
            "refusal",
        ),
        (
            json!({ "status": "failed", "error": { "code": "quota" }, "output": [] }),
            "failed",
        ),
    ] {
        // Only a failure has words of its own.
        assert_eq!(
            stopped_whole(Api::OpenAiResponses, &answer, "quota").await,
            (reason.into(), reason == "failed")
        );
    }
}

#[tokio::test]
async fn the_limit_is_left_out_when_it_is_zero() {
    assert_eq!(
        limits_sent(Api::OpenAiResponses, "max_output_tokens").await,
        (Value::Null, json!(77))
    );
}
