//! What a caller asks for reaches Anthropic in its own words, a server that refuses a part of it
//! loses only that part, and an answer of two models costs what both of them cost.

use std::sync::{Arc, OnceLock};

use kamiai::{
    Api, Budget, Effort, Engine, InferenceRequest, InferenceResponse, ModelInfo, SpendPolicy,
    Target,
};
use serde_json::{json, Value};

use crate::common::effort_and_fallback::{
    ask, asked_at_most, effort_gone, efforts_arrive, engine, fallback_goes_out, goes_on_refusing,
    good, loses_the_part_it_names, plain, refused, run, schema_in_words, serve, steps_back_twice,
    with, without, ANTHROPIC, TIGHT,
};
use crate::common::events;

/// Dollars per million tokens in and out.
fn priced(id: &str, input: f64, output: f64) -> ModelInfo {
    let mut m = ModelInfo::unknown(id);
    m.input_per_mtok = Some(input);
    m.output_per_mtok = Some(output);
    m
}

#[tokio::test]
async fn an_effort_reaches_anthropic_in_its_own_words() {
    let claude = |e: &str| json!({ "output_config": { "effort": e } });
    let (off, low, medium, high, max) = (
        Some(Effort::Off),
        Some(Effort::Low),
        Some(Effort::Medium),
        Some(Effort::High),
        Some(Effort::Max),
    );
    let nothing = || json!({});
    let cases = vec![
        (Api::Anthropic, "claude-opus-5-5", None, nothing()),
        (Api::Anthropic, "claude-opus-5-5", off, nothing()),
        (Api::Anthropic, "claude-opus-5-5", low, claude("low")),
        (Api::Anthropic, "claude-opus-5-5", medium, claude("medium")),
        (Api::Anthropic, "claude-opus-5-5", high, claude("high")),
        (Api::Anthropic, "claude-opus-5-5", max, claude("max")),
        (Api::Anthropic, "claude-sonnet-4-6", max, claude("max")),
        (Api::Anthropic, "claude-mythos-preview", max, claude("max")),
        (
            Api::Anthropic,
            "claude-opus-4-5-20251101",
            max,
            claude("high"),
        ),
        (
            Api::Anthropic,
            "claude-opus-4-20250514",
            max,
            claude("high"),
        ),
    ];
    efforts_arrive(cases).await;
}

#[tokio::test]
async fn a_server_that_names_one_part_loses_only_that() {
    let (api, model) = ANTHROPIC;
    for stream in [false, true] {
        loses_the_part_it_names(
            api,
            model,
            stream,
            &[
                &["This model does not support the effort parameter."],
                &["output_config: Extra inputs are not permitted"],
            ],
        )
        .await;

        // The effort and the schema are in one field, so its whole name decides.
        let sent = refused(api, model, stream, &["output_config.format: not supported"]).await;
        assert_eq!(
            (sent.len(), &sent[1]),
            (2, &schema_in_words(api, sent[0].clone()))
        );

        let sent = refused(
            api,
            model,
            stream,
            &["fallbacks: Extra inputs are not permitted"],
        )
        .await;
        assert_eq!(
            (sent.len(), &sent[1]),
            (2, &without(sent[0].clone(), &["fallbacks"]))
        );
    }
}

#[tokio::test]
async fn two_steps_back_can_be_taken_together_or_one_after_the_other() {
    let (api, model) = ANTHROPIC;
    for stream in [false, true] {
        steps_back_twice(api, model, stream).await;
    }
}

#[tokio::test]
async fn a_server_that_does_not_say_what_it_refused_gets_two_requests() {
    let (api, model) = ANTHROPIC;
    for stream in [false, true] {
        let sent = refused(api, model, stream, &["bad request"]).await;
        assert_eq!(sent.len(), 2);
        // Every optional part is gone at once.
        let bare = schema_in_words(api, effort_gone(api, sent[0].clone()));
        assert_eq!(sent[1], without(bare, &["fallbacks"]));

        // And one that goes on refusing is not asked a third time.
        goes_on_refusing(api, model, stream).await;
    }
}

#[tokio::test]
async fn one_call_makes_at_most_five_requests() {
    let (api, model) = ANTHROPIC;
    asked_at_most(
        api,
        model,
        true,
        5,
        &["fallbacks", "schema", TIGHT, "effort"],
    )
    .await;
    asked_at_most(
        api,
        model,
        false,
        5,
        &["effort", TIGHT, "fallbacks", "schema"],
    )
    .await;
}

#[tokio::test]
async fn another_model_may_answer_only_where_the_caller_said_so() {
    let (api, model) = ANTHROPIC;
    for stream in [false, true] {
        for on in [false, true] {
            fallback_goes_out(api, model, stream, on, on).await;
        }
    }
    assert!(!InferenceRequest::new("hi").refusal_fallback);
}

const FIRST: &str = "claude-opus-5-5";
const SECOND: &str = "claude-opus-4-8";

/// The count of each attempt, and beside it only that of the last.
fn two_attempts() -> Value {
    json!({
        "input_tokens": 412,
        "output_tokens": 264,
        "iterations": [
            { "type": "message", "model": FIRST, "input_tokens": 535, "output_tokens": 20, "cache_read_input_tokens": 0 },
            { "type": "fallback_message", "model": SECOND, "input_tokens": 412, "output_tokens": 264, "cache_read_input_tokens": 100 },
        ],
    })
}

/// An answer that the first model began or declined and the second one ended.
fn handed_over(stream: bool, begun: &str, rest: &str, usage: Value) -> String {
    let change =
        json!({ "type": "fallback", "from": { "model": FIRST }, "to": { "model": SECOND } });
    if !stream {
        return json!({ "model": SECOND, "content": [change, { "type": "text", "text": rest }], "stop_reason": "end_turn", "usage": usage })
            .to_string();
    }
    events(&[
        json!({ "type": "message_start", "message": { "model": FIRST, "usage": { "input_tokens": 535, "output_tokens": 1 } } }),
        json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } }),
        json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": begun } }),
        json!({ "type": "content_block_stop", "index": 0 }),
        json!({ "type": "content_block_start", "index": 1, "content_block": change }),
        json!({ "type": "content_block_stop", "index": 1 }),
        json!({ "type": "content_block_start", "index": 2, "content_block": { "type": "text", "text": "" } }),
        json!({ "type": "content_block_delta", "index": 2, "delta": { "type": "text_delta", "text": rest } }),
        json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" }, "usage": usage }),
        json!({ "type": "message_stop" }),
    ])
}

/// Asks the first model, and gives back the answer and what was charged. The budget that shows
/// the charge begins while the call is under way: with one from the start there is no fallback.
async fn paid(
    models: Vec<ModelInfo>,
    stream: bool,
    schema: bool,
    out: String,
) -> (String, InferenceResponse, u64) {
    charged(models, false, stream, schema, out).await
}

async fn charged(
    models: Vec<ModelInfo>,
    free: bool,
    stream: bool,
    schema: bool,
    out: String,
) -> (String, InferenceResponse, u64) {
    let asked: Arc<OnceLock<Arc<Engine>>> = Arc::default();
    let asker = asked.clone();
    let (base, seen) = serve(move |_, _| {
        asker
            .get()
            .expect("engine")
            .set_budget(Some(Budget::new(1_000_000)));
        (200, out.clone())
    });
    let e = Arc::new(engine(Api::Anthropic, &base, models, free));
    assert!(asked.set(e.clone()).is_ok());
    let mut r = ask(100, None, schema, true);
    r.target = Target::Pinned {
        endpoint: "e".into(),
        model: FIRST.into(),
    };
    let (heard, end) = run(&e, &r, stream).await;
    assert_eq!(seen.lock().expect("lock")[0].1["fallbacks"], "default");
    (
        heard,
        end.expect("answer"),
        e.budget().expect("budget").spent_microdollars,
    )
}

#[tokio::test]
async fn a_budget_keeps_the_fallback_out_but_not_the_request() {
    let capped = || SpendPolicy::Budgeted {
        limit_microdollars: 1_000_000,
    };
    for stream in [false, true] {
        for (engine_has_one, spend, free, sent) in [
            (true, SpendPolicy::Unrestricted, false, false),
            (false, capped(), false, false),
            (true, capped(), false, false),
            (false, SpendPolicy::Unrestricted, false, true),
            // What costs nothing needs no price.
            (true, SpendPolicy::Unrestricted, true, true),
            (false, capped(), true, true),
        ] {
            let (base, seen) = serve(move |_, _| good(Api::Anthropic, stream));
            let e = engine(Api::Anthropic, &base, vec![priced(FIRST, 4.0, 20.0)], free);
            if engine_has_one {
                e.set_budget(Some(Budget::new(1_000_000)));
            }
            let mut r = ask(100, None, false, true);
            r.policy.spend = spend;
            run(&e, &r, stream).await.1.expect("answer");
            let seen = seen.lock().expect("lock");
            let more = if sent {
                json!({ "fallbacks": "default" })
            } else {
                json!({})
            };
            assert_eq!(
                (seen.len(), &seen[0].1),
                (1, &with(plain(Api::Anthropic, FIRST, stream), &more))
            );
            assert_eq!(seen[0].0.contains("anthropic-beta"), sent);
        }
    }
}

/// A model without a price of its own does not make the endpoint free: the one that takes over may cost.
#[tokio::test]
async fn a_model_that_costs_nothing_does_not_let_a_paid_one_answer_unasked() {
    let capped = SpendPolicy::Budgeted {
        limit_microdollars: 5,
    };
    for stream in [false, true] {
        for (engine_has_one, spend, consent, sent) in [
            (true, SpendPolicy::Unrestricted, false, false),
            (false, capped, false, false),
            (false, SpendPolicy::FreeOnly, false, false),
            (false, SpendPolicy::FreePreferredWithConsent, false, false),
            (false, SpendPolicy::FreePreferredWithConsent, true, true),
            (false, SpendPolicy::Unrestricted, false, true),
        ] {
            let (base, seen) = serve(move |_, _| good(Api::Anthropic, stream));
            let e = engine(Api::Anthropic, &base, vec![priced(FIRST, 0.0, 0.0)], false);
            if engine_has_one {
                e.set_budget(Some(Budget::new(5)));
            }
            let mut r = ask(100, None, false, true);
            (r.policy.spend, r.consent_granted) = (spend, consent);
            let end = run(&e, &r, stream).await.1.expect("answer");
            assert_eq!((end.was_free, end.cost_microdollars), (true, Some(0)));
            assert_eq!(
                seen.lock().expect("lock")[0].1.get("fallbacks").is_some(),
                sent,
                "{spend:?} {consent}"
            );
        }

        // Where it may take over, it is paid.
        let out = || handed_over(stream, "Be", "gun", two_attempts());
        let second = 412 * 5 + 100 * 5 + 264 * 25;
        let (_, r, spent) = paid(
            vec![priced(FIRST, 0.0, 0.0), priced(SECOND, 5.0, 25.0)],
            stream,
            false,
            out(),
        )
        .await;
        assert_eq!(
            (r.was_free, r.cost_microdollars, spent),
            (false, Some(second), second)
        );
        let r = paid(vec![priced(FIRST, 0.0, 0.0)], stream, false, out())
            .await
            .1;
        assert_eq!((r.was_free, r.cost_microdollars), (false, None));
    }
}

#[tokio::test]
async fn each_model_is_paid_at_its_own_price() {
    let first = || priced(FIRST, 4.0, 20.0);
    let alone = 535 * 4 + 20 * 20;
    let both = alone + 412 * 5 + 100 * 5 + 264 * 25;
    for stream in [false, true] {
        let out = || handed_over(stream, "Be", "gun", two_attempts());
        let (_, r, spent) = paid(
            vec![first(), priced(SECOND, 5.0, 25.0)],
            stream,
            false,
            out(),
        )
        .await;
        assert_eq!(r.answered_by.as_deref(), Some(SECOND));
        assert_eq!(r.text, if stream { "Begun" } else { "gun" });
        assert_eq!(
            (
                r.usage.input_tokens,
                r.usage.output_tokens,
                r.usage.cache_read_tokens
            ),
            (947, 284, 100)
        );
        assert_eq!((r.cost_microdollars, spent), (Some(both), both));

        // The service may name a model by its full name.
        let dated = priced("claude-opus-4-8-20260601", 5.0, 25.0);
        assert_eq!(
            paid(vec![first(), dated], stream, false, out())
                .await
                .1
                .cost_microdollars,
            Some(both)
        );

        // Without the price of the second there is no cost, and it is charged at the first's.
        for models in [vec![first()], vec![first(), ModelInfo::unknown(SECOND)]] {
            let (_, r, spent) = paid(models, stream, false, out()).await;
            assert_eq!((r.cost_microdollars, r.usage.output_tokens), (None, 284));
            assert_eq!(spent, alone + (412 + 100) * 4 + 264 * 20);
            assert!(spent > alone);
        }

        // Of several known prices the highest counts, for each kind of token by itself.
        let mut cached = priced("other-cached", 1.0, 1.0);
        cached.cache_read_per_mtok = Some(7.0);
        let models = vec![first(), priced("other-output", 1.0, 30.0), cached];
        let (_, r, spent) = paid(models, stream, false, out()).await;
        assert_eq!(
            (r.cost_microdollars, spent),
            (None, alone + 412 * 4 + 100 * 7 + 264 * 30)
        );

        // No attempt has a name, so none has a price of its own.
        let nameless = json!({ "iterations": [
            { "type": "message", "input_tokens": 535, "output_tokens": 20 },
            { "type": "fallback_message", "input_tokens": 412, "output_tokens": 264 },
        ] });
        let models = vec![first(), priced(SECOND, 5.0, 25.0)];
        let (_, r, spent) = paid(
            models,
            stream,
            false,
            handed_over(stream, "Be", "gun", nameless),
        )
        .await;
        assert_eq!((r.cost_microdollars, spent), (None, 947 * 5 + 284 * 25));

        // What is free stays free, whatever its models would cost.
        for models in [vec![first()], vec![ModelInfo::unknown(FIRST)]] {
            let (_, r, spent) = charged(models, true, stream, false, out()).await;
            assert_eq!((r.cost_microdollars, spent), (Some(0), 0));
        }
    }
}

#[tokio::test]
async fn a_charge_is_never_less_than_the_estimate_when_a_price_is_unknown() {
    // At these prices the estimate of even a short question is far above what was counted.
    let dear = priced(FIRST, 1000.0, 1000.0);
    let usage = json!({ "iterations": [
        { "type": "message", "model": FIRST, "input_tokens": 1, "output_tokens": 0 },
        { "type": "fallback_message", "model": SECOND, "input_tokens": 1, "output_tokens": 1 },
    ] });
    for stream in [false, true] {
        let (_, r, spent) = paid(
            vec![dear.clone()],
            stream,
            false,
            handed_over(stream, "a", "b", usage.clone()),
        )
        .await;
        assert_eq!(r.cost_microdollars, None);
        assert!(spent > 60_000, "{spent}");

        // The same when the service told of a change of models, but not of their counts.
        let bare = json!({ "input_tokens": 1, "output_tokens": 1 });
        let models = vec![dear.clone(), priced(SECOND, 5.0, 25.0)];
        let (_, r, spent) = paid(models, stream, false, handed_over(stream, "a", "b", bare)).await;
        assert_eq!(r.cost_microdollars, None);
        assert!(spent > 60_000, "{spent}");
    }
}

#[tokio::test]
async fn counts_beyond_all_reason_do_not_wrap_around() {
    let usage = json!({ "iterations": [
        { "type": "message", "model": FIRST, "input_tokens": u64::MAX, "output_tokens": 1 },
        { "type": "fallback_message", "model": FIRST, "input_tokens": u64::MAX, "output_tokens": 1 },
    ] });
    for stream in [false, true] {
        let (_, r, spent) = paid(
            vec![priced(FIRST, 4.0, 20.0)],
            stream,
            false,
            handed_over(stream, "a", "b", usage.clone()),
        )
        .await;
        assert_eq!(
            (r.usage.input_tokens, r.cost_microdollars, spent),
            (u64::MAX, Some(u64::MAX), u64::MAX)
        );
    }
}

#[tokio::test]
async fn a_model_that_answered_alone_is_paid_alone() {
    let prices = || vec![priced(FIRST, 4.0, 20.0), priced(SECOND, 5.0, 25.0)];
    let one = |by: &str, kind: &str, list: bool| {
        let mut usage = json!({ "input_tokens": 10, "output_tokens": 10 });
        if list {
            usage["iterations"] =
                json!([{ "type": kind, "model": by, "input_tokens": 10, "output_tokens": 10 }]);
        }
        json!({ "model": by, "content": [{ "type": "text", "text": "hi" }], "stop_reason": "end_turn", "usage": usage })
    };
    for list in [true, false] {
        let r = paid(
            prices(),
            false,
            false,
            one(FIRST, "message", list).to_string(),
        )
        .await
        .1;
        assert_eq!(r.cost_microdollars, Some(240));
        // The service may go straight to the model that answered the last time.
        let r = paid(
            prices(),
            false,
            false,
            one(SECOND, "fallback_message", list).to_string(),
        )
        .await
        .1;
        assert_eq!(
            (r.cost_microdollars, r.answered_by.as_deref()),
            (Some(300), Some(SECOND))
        );
    }
}

#[tokio::test]
async fn an_object_that_the_first_model_left_unfinished_is_not_read() {
    let (heard, r, _) = paid(
        vec![priced(FIRST, 4.0, 20.0)],
        true,
        true,
        handed_over(true, "{\"a\": {\"b\"", "{\"a\":1}", two_attempts()),
    )
    .await;
    assert_eq!(heard, "{\"a\": {\"b\"{\"a\":1}");
    assert_eq!(
        (r.text.as_str(), r.json),
        ("{\"a\":1}", Some(json!({ "a": 1 })))
    );
}
