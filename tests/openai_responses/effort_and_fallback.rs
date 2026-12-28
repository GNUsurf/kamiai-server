//! What a caller asks for reaches the Responses API in its own words, and a server that refuses
//! a part of it loses only that part.

use kamiai::{Api, Effort};
use serde_json::json;

use crate::common::effort_and_fallback::{
    asked_at_most, effort_gone, efforts_arrive, fallback_goes_out, goes_on_refusing,
    loses_the_part_it_names, refused, schema_in_words, steps_back_twice, RESPONSES, TIGHT,
};

#[tokio::test]
async fn an_effort_reaches_the_responses_api_in_its_own_words() {
    let gpt = |e: &str| json!({ "reasoning": { "effort": e } });
    let (off, low, medium, high, max) = (
        Some(Effort::Off),
        Some(Effort::Low),
        Some(Effort::Medium),
        Some(Effort::High),
        Some(Effort::Max),
    );
    let nothing = || json!({});
    let cases = vec![
        (Api::OpenAiResponses, "gpt-5.6", None, nothing()),
        (Api::OpenAiResponses, "gpt-5.6", off, nothing()),
        (Api::OpenAiResponses, "gpt-5.6", low, gpt("low")),
        (Api::OpenAiResponses, "gpt-5.6", medium, gpt("medium")),
        (Api::OpenAiResponses, "gpt-5.6", high, gpt("high")),
        (Api::OpenAiResponses, "gpt-5.6", max, gpt("max")),
        (Api::OpenAiResponses, "gpt-6-luna", max, gpt("max")),
        (Api::OpenAiResponses, "gpt-5.5", max, gpt("high")),
        (Api::OpenAiResponses, "gpt-5-2025-08-07", max, gpt("high")),
        (Api::OpenAiResponses, "gpt-4o-2024-08-06", max, gpt("high")),
    ];
    efforts_arrive(cases).await;
}

#[tokio::test]
async fn a_server_that_names_one_part_loses_only_that() {
    let (api, model) = RESPONSES;
    for stream in [false, true] {
        loses_the_part_it_names(
            api,
            model,
            stream,
            &[
                &["Unsupported parameter: 'reasoning.effort' is not supported with this model."],
                &["unknown field reasoning"],
            ],
        )
        .await;
    }
}

#[tokio::test]
async fn two_steps_back_can_be_taken_together_or_one_after_the_other() {
    let (api, model) = RESPONSES;
    for stream in [false, true] {
        steps_back_twice(api, model, stream).await;
    }
}

#[tokio::test]
async fn a_server_that_does_not_say_what_it_refused_gets_two_requests() {
    let (api, model) = RESPONSES;
    for stream in [false, true] {
        let sent = refused(api, model, stream, &["bad request"]).await;
        assert_eq!(sent.len(), 2);
        // Every optional part is gone at once.
        let bare = schema_in_words(api, effort_gone(api, sent[0].clone()));
        assert_eq!(sent[1], bare);

        // And one that goes on refusing is not asked a third time.
        goes_on_refusing(api, model, stream).await;
    }
}

#[tokio::test]
async fn one_call_makes_at_most_four_requests() {
    let (api, model) = RESPONSES;
    asked_at_most(
        api,
        model,
        true,
        4,
        &["reasoning", "schema", TIGHT, "effort"],
    )
    .await;
}

/// Only Anthropic has a model of its own to answer what another one declines.
#[tokio::test]
async fn the_refusal_fallback_is_never_sent_to_the_responses_api() {
    let (api, model) = RESPONSES;
    for stream in [false, true] {
        for on in [false, true] {
            fallback_goes_out(api, model, stream, on, false).await;
        }
    }
}
