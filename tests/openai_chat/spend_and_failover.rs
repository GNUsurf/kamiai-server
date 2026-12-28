//! Costs come from counted tokens, budgets hold, and one request gets one answer from the model
//! that was asked for.

use std::sync::{Arc, Mutex};

use kamiai::client::BoxFuture;
use kamiai::{
    Api, Budget, CustomBackend, Engine, Error, InferenceRequest, InferenceResponse, ModelInfo,
    NetworkKind, SpendPolicy, StreamChunk, Target,
};
use serde_json::{json, Value};

use crate::common::spend_and_failover::{
    a_stream_counts, breaks_after, costs, endpoint, events, free, http, listen, ok, priced, serve,
    within, Seen,
};

fn chat(tokens: Value) -> Value {
    json!({ "choices": [{ "message": { "content": "hi" }, "finish_reason": "stop" }], "usage": tokens })
}

#[tokio::test]
async fn an_answer_costs_what_the_service_counted() {
    for (api, answer, cost) in [
        (
            Api::OpenAiChat,
            chat(json!({ "prompt_tokens": 10, "completion_tokens": 4000 })),
            60_030,
        ),
        // Cached input is a part of the input here, and is charged at its own price.
        (
            Api::OpenAiChat,
            chat(
                json!({ "prompt_tokens": 1000, "completion_tokens": 10, "prompt_tokens_details": { "cached_tokens": 900 } }),
            ),
            300 + 270 + 150,
        ),
        // Thinking is only in the total here.
        (
            Api::Google,
            chat(json!({ "prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 1110 })),
            300 + 15_150,
        ),
    ] {
        costs(api, answer, cost).await;
    }
}

#[tokio::test]
async fn an_estimate_stands_in_when_nothing_was_counted() {
    let (base, _) = serve(|_, _| ok(&chat(Value::Null)));
    let e = Engine::builder()
        .endpoint(endpoint("e", Api::OpenAiChat, base, vec![priced("m")]))
        .build();
    let r = e.infer(&within(1_000_000)).await.expect("answer");
    assert!(r.cost_microdollars.expect("cost") > 0);
}

#[tokio::test]
async fn a_model_of_unknown_price_is_not_called_within_a_budget() {
    let (mystery, unseen) = serve(|_, _| ok(&chat(Value::Null)));
    let place = endpoint(
        "a",
        Api::OpenAiChat,
        mystery,
        vec![ModelInfo::unknown("mystery")],
    );

    let e = Engine::builder().endpoint(place.clone()).build();
    let end = e.infer(&within(1_000_000)).await;
    assert!(
        matches!(&end, Err(Error::PriceUnknown { model, .. }) if model == "mystery"),
        "{end:?}"
    );

    // The budget of the engine counts too, whatever the request says.
    let e = Engine::builder()
        .endpoint(place.clone())
        .budget(Budget::new(1))
        .build();
    let mut r = InferenceRequest::new("hi");
    r.policy.spend = SpendPolicy::Unrestricted;
    assert!(matches!(e.infer(&r).await, Err(Error::PriceUnknown { .. })));

    // A model with a price still answers.
    let (known, _) = serve(|_, _| ok(&chat(Value::Null)));
    let e = Engine::builder()
        .endpoint(place)
        .endpoint(endpoint("b", Api::OpenAiChat, known, vec![priced("m")]))
        .build();
    assert_eq!(
        e.infer(&within(1_000_000)).await.expect("answer").model_id,
        "m"
    );
    assert!(unseen.lock().expect("lock").is_empty());
}

#[tokio::test]
async fn the_limit_of_a_request_holds_beside_a_larger_budget() {
    let (base, unseen) = serve(|_, _| ok(&chat(Value::Null)));
    let e = Engine::builder()
        .endpoint(endpoint("e", Api::OpenAiChat, base, vec![priced("m")]))
        .budget(Budget::new(1_000_000))
        .build();
    let end = e.infer(&within(1)).await;
    assert!(
        matches!(
            end,
            Err(Error::BudgetExceeded {
                remaining_microdollars: 1,
                ..
            })
        ),
        "{end:?}"
    );
    assert!(unseen.lock().expect("lock").is_empty());
}

fn whole() -> (String, Seen) {
    serve(|_, _| {
        http(
            "200 OK",
            &events(&[
                json!({ "choices": [{ "delta": { "content": "Whole" }, "finish_reason": "stop" }] }),
            ]),
        )
    })
}

#[tokio::test]
async fn a_broken_stream_is_not_followed_by_another_answer() {
    let (first, _) = breaks_after(vec![
        json!({ "choices": [{ "delta": { "content": "Half" } }] }),
    ]);
    let (second, unseen) = whole();
    let e = Engine::builder()
        .endpoint(endpoint("a", Api::OpenAiChat, first, vec![priced("m")]))
        .endpoint(endpoint("b", Api::OpenAiChat, second, vec![priced("m")]))
        .budget(Budget::new(1_000_000))
        .build();
    let (heard, end) = listen(&e, &within(1_000_000)).await;
    assert_eq!(heard, "Half");
    assert!(
        matches!(&end, Err(Error::Stopped { reason, .. }) if reason == "unfinished"),
        "{end:?}"
    );
    assert!(unseen.lock().expect("lock").is_empty());
    assert!(e.budget().expect("budget").spent_microdollars > 0);
}

#[tokio::test]
async fn a_stream_that_broke_before_its_first_word_is_asked_for_elsewhere() {
    let (first, _) = breaks_after(vec![]);
    let (second, _) = whole();
    let e = Engine::builder()
        .endpoint(free(
            "a",
            Api::OpenAiChat,
            first,
            vec![ModelInfo::unknown("m")],
        ))
        .endpoint(free(
            "b",
            Api::OpenAiChat,
            second,
            vec![ModelInfo::unknown("m")],
        ))
        .build();
    let (heard, end) = listen(&e, &InferenceRequest::new("hi")).await;
    assert_eq!(
        (heard.as_str(), end.expect("answer").endpoint_id.as_str()),
        ("Whole", "b")
    );
}

struct Breaks;

impl CustomBackend for Breaks {
    fn id(&self) -> &str {
        "a-custom"
    }
    fn is_free(&self) -> bool {
        true
    }
    fn is_local(&self) -> bool {
        true
    }
    fn models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo::unknown("m")]
    }
    fn infer<'a>(
        &'a self,
        _: &'a str,
        _: &'a InferenceRequest,
    ) -> BoxFuture<'a, Result<InferenceResponse, Error>> {
        Box::pin(async { Err(Error::NoEndpoint) })
    }
    fn infer_stream<'a>(
        &'a self,
        _: &'a str,
        _: &'a InferenceRequest,
        on_chunk: &'a mut (dyn FnMut(StreamChunk) + Send),
    ) -> BoxFuture<'a, Result<InferenceResponse, Error>> {
        Box::pin(async move {
            on_chunk(StreamChunk::Text("Half".into()));
            Err(Error::Network {
                endpoint: "a-custom".into(),
                message: "gone".into(),
                kind: NetworkKind::Other,
            })
        })
    }
}

/// The chat endpoint behind a custom backend that broke off must stay unasked.
#[tokio::test]
async fn a_custom_backend_that_broke_off_is_not_followed_either() {
    let (second, unseen) = whole();
    let e = Engine::builder()
        .custom_backend(Arc::new(Breaks))
        .endpoint(free(
            "b",
            Api::OpenAiChat,
            second,
            vec![ModelInfo::unknown("m")],
        ))
        .build();
    let (heard, end) = listen(&e, &InferenceRequest::new("hi")).await;
    assert_eq!(heard, "Half");
    assert!(matches!(end, Err(Error::Stopped { .. })), "{end:?}");
    assert!(unseen.lock().expect("lock").is_empty());
}

/// A server that listed the model "old" once, and has only the models in now since.
fn swapped(now: &'static [&'static str]) -> (String, Seen) {
    let asked = Mutex::new(false);
    serve(move |path, body| {
        if path == "/v1/models" {
            let first = !std::mem::replace(&mut *asked.lock().expect("lock"), true);
            let ids = if first { &["old"] } else { now };
            let data: Vec<Value> = ids
                .iter()
                .map(|id| json!({ "id": id, "max_num_seqs": 4 }))
                .collect();
            return ok(&json!({ "data": data }));
        }
        if body["model"] == "old" {
            return http("404 Not Found", "{}");
        }
        ok(&chat(Value::Null))
    })
}

#[tokio::test]
async fn a_model_that_was_chosen_is_never_replaced() {
    let (base, seen) = swapped(&["new"]);
    let e = Engine::builder()
        .endpoint(free("e", Api::OpenAiChat, base, vec![]))
        .build();
    let mut r = InferenceRequest::new("hi");
    r.target = Target::Pinned {
        endpoint: "e".into(),
        model: "old".into(),
    };
    let end = e.infer(&r).await;
    assert!(
        matches!(&end, Err(Error::ModelNotFound { model, .. }) if model == "old"),
        "{end:?}"
    );
    assert!(seen
        .lock()
        .expect("lock")
        .iter()
        .all(|(_, body)| body["model"] != "new"));

    // Without a choice the new model answers, also when the old one is still listed.
    let (base, _) = swapped(&["old", "new"]);
    let e = Engine::builder()
        .endpoint(free("e", Api::OpenAiChat, base, vec![]))
        .build();
    assert_eq!(
        e.infer(&InferenceRequest::new("hi"))
            .await
            .expect("answer")
            .model_id,
        "new"
    );
}

#[tokio::test]
async fn a_stream_counts_its_tokens() {
    let all = vec![
        json!({ "choices": [{ "delta": { "content": "hi" }, "finish_reason": "stop" }], "usage": null }),
        json!({ "choices": [], "usage": { "prompt_tokens": 25, "completion_tokens": 500 } }),
    ];
    // A chat endpoint has to be asked for the count.
    assert!(a_stream_counts(Api::OpenAiChat, all).await);
}

#[tokio::test]
async fn a_server_that_does_not_know_the_count_is_asked_without_it() {
    for (schema, words) in [
        (false, "bad request"),
        (true, "bad request"),
        (true, "unknown field stream_options"),
    ] {
        let (base, seen) = serve(move |_, body| {
            if body.get("stream_options").is_some() {
                return http("400 Bad Request", words);
            }
            http(
                "200 OK",
                &events(&[
                    json!({ "choices": [{ "delta": { "content": "{\"a\":1}" }, "finish_reason": "stop" }] }),
                ]),
            )
        });
        let e = Engine::builder()
            .endpoint(free(
                "e",
                Api::OpenAiChat,
                base,
                vec![ModelInfo::unknown("m")],
            ))
            .build();
        let mut r = InferenceRequest::new("hi");
        r.json_schema = schema.then(|| json!({ "type": "object" }));
        listen(&e, &r).await.1.expect("answer");
        // A server that names the field keeps its strict schema.
        let seen = seen.lock().expect("lock");
        assert_eq!(
            seen[1].1.get("response_format").is_some(),
            words.contains("stream_options")
        );
        assert_eq!(seen.len(), 2);
    }
}

#[tokio::test]
async fn a_server_that_refuses_only_the_schema_still_counts() {
    let (base, seen) = serve(|_, body| {
        if body.get("response_format").is_some() {
            return http("400 Bad Request", "response_format is not supported");
        }
        http(
            "200 OK",
            &events(&[
                json!({ "choices": [{ "delta": { "content": "{\"a\":1}" }, "finish_reason": "stop" }] }),
            ]),
        )
    });
    let e = Engine::builder()
        .endpoint(free(
            "e",
            Api::OpenAiChat,
            base,
            vec![ModelInfo::unknown("m")],
        ))
        .build();
    let mut r = InferenceRequest::new("hi");
    r.json_schema = Some(json!({ "type": "object" }));
    listen(&e, &r).await.1.expect("answer");
    let seen = seen.lock().expect("lock");
    assert_eq!(
        (seen.len(), &seen[1].1["stream_options"]["include_usage"]),
        (2, &json!(true))
    );
}
