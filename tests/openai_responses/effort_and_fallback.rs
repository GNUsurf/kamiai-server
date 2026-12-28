//! What a caller asks for reaches the API in its own words, and a server that refuses a part of
//! it loses only that part.

use kamiai::{Api, Effort};
use serde_json::{json, Value};

use crate::common::effort_and_fallback::{
    an_effort_reaches, asked_with_fallback, events, makes_at_most, names_effort_or_schema,
    two_steps_back, unsaid_refusal_gets_two_requests, without, Words, TIGHT,
};

const MODEL: &str = "gpt-5.6";

const WORDS: Words = Words {
    api: Api::OpenAiResponses,
    good,
    plain,
    everything,
    schema_in_words,
    effort_gone,
};

/// A whole answer: a JSON object, so that it fits a schema too.
fn good(stream: bool) -> (u16, String) {
    let text = "{\"a\":1}";
    let out = if stream {
        events(&[
            json!({ "type": "response.output_text.delta", "delta": text }),
            json!({ "type": "response.completed", "response": { "status": "completed" } }),
        ])
    } else {
        json!({ "status": "completed", "output_text": text }).to_string()
    };
    (200, out)
}

/// The whole body of a request that asks for nothing special.
fn plain(model: &str, stream: bool) -> Value {
    json!({
        "model": model,
        "instructions": "",
        "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }],
        "store": false,
        "stream": stream,
        "max_output_tokens": 100,
    })
}

/// Everything optional that a request can hold.
fn everything() -> Value {
    let schema = json!({ "type": "object" });
    json!({
        "reasoning": { "effort": "high" },
        "text": { "format": { "type": "json_schema", "name": "answer", "strict": true, "schema": schema } },
    })
}

/// Moves the schema from its own field into the words, as a server without one is asked.
fn schema_in_words(mut body: Value) -> Value {
    let system =
        "\n\nRespond with a single JSON object matching this schema:\n{\"type\":\"object\"}";
    body["instructions"] = json!(system);
    without(body, &["text"])
}

/// What is left when a server refuses the effort.
fn effort_gone(body: Value) -> Value {
    without(body, &["reasoning"])
}

#[tokio::test]
async fn an_effort_reaches_the_api_in_its_own_words() {
    let gpt = |e: &str| json!({ "reasoning": { "effort": e } });
    let (off, low, medium, high, max) = (
        Some(Effort::Off),
        Some(Effort::Low),
        Some(Effort::Medium),
        Some(Effort::High),
        Some(Effort::Max),
    );
    let nothing = || json!({});
    let cases = [
        ("gpt-5.6", None, nothing()),
        ("gpt-5.6", off, nothing()),
        ("gpt-5.6", low, gpt("low")),
        ("gpt-5.6", medium, gpt("medium")),
        ("gpt-5.6", high, gpt("high")),
        ("gpt-5.6", max, gpt("max")),
        ("gpt-6-luna", max, gpt("max")),
        ("gpt-5.5", max, gpt("high")),
        ("gpt-5-2025-08-07", max, gpt("high")),
        ("gpt-4o-2024-08-06", max, gpt("high")),
    ];
    for (model, effort, more) in cases {
        an_effort_reaches(WORDS, model, effort, more).await;
    }
}

#[tokio::test]
async fn a_server_that_names_one_part_loses_only_that() {
    for stream in [false, true] {
        names_effort_or_schema(
            WORDS,
            MODEL,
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
    two_steps_back(WORDS, MODEL).await;
}

#[tokio::test]
async fn a_server_that_does_not_say_what_it_refused_gets_two_requests() {
    unsaid_refusal_gets_two_requests(WORDS, MODEL, |_| &[]).await;
}

/// The first, one for each of the two optional parts, and one for a smaller limit.
#[tokio::test]
async fn one_call_makes_at_most_four_requests() {
    makes_at_most(
        WORDS,
        MODEL,
        true,
        4,
        &["reasoning", "schema", TIGHT, "effort"],
    )
    .await;
}

/// Only Anthropic lets another model answer, so nothing of it is sent here.
#[tokio::test]
async fn a_refusal_fallback_is_never_sent() {
    for stream in [false, true] {
        for on in [false, true] {
            let (body, beta) = asked_with_fallback(WORDS, MODEL, stream, on).await;
            assert_eq!(body, plain(MODEL, stream));
            assert!(!beta);
        }
    }
}
