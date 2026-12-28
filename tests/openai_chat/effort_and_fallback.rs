//! What a caller asks for reaches the API in its own words, and a server that refuses a part of
//! it loses only that part.

use kamiai::{Api, Effort, Error, ModelInfo};
use serde_json::{json, Value};

use crate::common::effort_and_fallback::{
    an_effort_reaches, ask, asked_with_fallback, engine, events, makes_at_most,
    names_effort_or_schema, refused, run, serve, two_steps_back, unsaid_refusal_gets_two_requests,
    with, without, Words, TIGHT,
};

/// No family that is known, so a server of one's own that is told everything.
const MODEL: &str = "unheard-of";

/// OpenAI's own and self-hosted servers.
const CHAT: Words = words(Api::OpenAiChat);

/// Google, in the same words.
const GOOGLE: Words = words(Api::Google);

const fn words(api: Api) -> Words {
    Words {
        api,
        good,
        plain,
        everything,
        schema_in_words,
        effort_gone,
    }
}

/// A whole answer: a JSON object, so that it fits a schema too.
fn good(stream: bool) -> (u16, String) {
    let text = "{\"a\":1}";
    let out = if stream {
        events(&[json!({ "choices": [{ "delta": { "content": text }, "finish_reason": "stop" }] })])
    } else {
        json!({ "choices": [{ "message": { "content": text }, "finish_reason": "stop" }] })
            .to_string()
    };
    (200, out)
}

/// The whole body of a request that asks for nothing special.
fn plain(model: &str, stream: bool) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [{ "role": "user", "content": "hi" }],
        "stream": stream,
        "max_tokens": 100,
    });
    if stream {
        body["stream_options"] = json!({ "include_usage": true });
    }
    body
}

/// Everything optional that a request can hold.
fn everything() -> Value {
    let schema = json!({ "type": "object" });
    json!({
        "chat_template_kwargs": { "enable_thinking": true },
        "reasoning_effort": "high",
        "response_format": { "type": "json_schema", "json_schema": { "name": "answer", "strict": true, "schema": schema } },
    })
}

/// Moves the schema from its own field into the words, as a server without one is asked.
fn schema_in_words(mut body: Value) -> Value {
    let system =
        "\n\nRespond with a single JSON object matching this schema:\n{\"type\":\"object\"}";
    body["messages"] =
        json!([{ "role": "system", "content": system }, { "role": "user", "content": "hi" }]);
    without(body, &["response_format"])
}

/// What is left when a server refuses the effort. The switch for thinking is a part of its own.
fn effort_gone(body: Value) -> Value {
    without(body, &["reasoning_effort"])
}

#[tokio::test]
async fn an_effort_reaches_each_api_in_its_own_words() {
    let word = |e: &str| json!({ "reasoning_effort": e });
    let think = |on: bool| json!({ "chat_template_kwargs": { "enable_thinking": on } });
    let both = |e: &str| with(think(true), &word(e));
    let (off, low, medium, high, max) = (
        Some(Effort::Off),
        Some(Effort::Low),
        Some(Effort::Medium),
        Some(Effort::High),
        Some(Effort::Max),
    );
    let nothing = || json!({});
    let cases = [
        (GOOGLE, "gemini-4-neon", None, nothing()),
        (GOOGLE, "gemini-4-neon", off, word("low")),
        (GOOGLE, "gemini-4-neon", low, word("low")),
        (GOOGLE, "gemini-4-neon", medium, word("medium")),
        (GOOGLE, "gemini-4-neon", high, word("high")),
        (GOOGLE, "gemini-4-neon", max, word("high")),
        (GOOGLE, "gemini-2.5-flash-lite", off, word("none")),
        // No Gemini, and no server of one's own either.
        (GOOGLE, "unheard-of", high, nothing()),
        (CHAT, "unheard-of", None, nothing()),
        (CHAT, "unheard-of", off, think(false)),
        (CHAT, "unheard-of", low, both("low")),
        (CHAT, "unheard-of", medium, both("medium")),
        (CHAT, "unheard-of", high, both("high")),
        (CHAT, "unheard-of", max, both("high")),
        // The families that were known before are asked as before.
        (CHAT, "qwen-x", off, think(false)),
        (
            CHAT,
            "qwen-x",
            low,
            json!({ "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": "low" } }),
        ),
        (CHAT, "mistral-x", medium, word("high")),
        (CHAT, "claude-x", high, nothing()),
    ];
    for (w, model, effort, more) in cases {
        an_effort_reaches(w, model, effort, more).await;
    }
}

#[tokio::test]
async fn a_server_that_names_one_part_loses_only_that() {
    for stream in [false, true] {
        names_effort_or_schema(
            CHAT,
            MODEL,
            stream,
            &[
                &["reasoning_effort is not supported"],
                &["REASONING_EFFORT: extra field"],
            ],
        )
        .await;

        for words in [
            &["chat_template_kwargs is not supported"],
            &["CHAT_TEMPLATE_KWARGS: extra field"],
            &["unknown key enable_thinking"],
        ] {
            let sent = refused(CHAT, MODEL, stream, words).await;
            assert_eq!(
                (sent.len(), &sent[1]),
                (2, &without(sent[0].clone(), &["chat_template_kwargs"]))
            );
        }
        // A server that takes neither loses them one after the other, or both when it names both.
        let neither = |b: &Value| without(b.clone(), &["chat_template_kwargs", "reasoning_effort"]);
        let sent = refused(
            CHAT,
            MODEL,
            stream,
            &["no chat_template_kwargs", "no reasoning_effort"],
        )
        .await;
        assert_eq!((sent.len(), &sent[2]), (3, &neither(&sent[0])));
        let sent = refused(
            CHAT,
            MODEL,
            stream,
            &["no chat_template_kwargs, no reasoning_effort"],
        )
        .await;
        assert_eq!((sent.len(), &sent[1]), (2, &neither(&sent[0])));
    }
    let sent = refused(CHAT, MODEL, true, &["unknown field stream_options"]).await;
    assert_eq!(
        (sent.len(), &sent[1]),
        (2, &without(sent[0].clone(), &["stream_options"]))
    );
}

/// A server may speak of the schema of the request itself when it refuses the count.
#[tokio::test]
async fn the_word_schema_beside_the_count_does_not_cost_the_schema() {
    for word in [
        "Request does not match the schema: unknown field `stream_options`",
        "stream_options: not in the schema",
    ] {
        let words: &'static [&'static str] = Box::leak(Box::new([word]));
        let sent = refused(CHAT, MODEL, true, words).await;
        assert_eq!(
            (sent.len(), &sent[1]),
            (2, &without(sent[0].clone(), &["stream_options"]))
        );
    }
}

#[tokio::test]
async fn gemini_is_asked_without_an_effort_that_it_refuses() {
    for (words, stream) in [
        ("reasoning_effort: Unknown name", false),
        ("Thinking level is not supported for this model.", true),
    ] {
        let (base, seen) = serve(move |i, _| {
            if i == 0 {
                (400, words.into())
            } else {
                good(stream)
            }
        });
        let e = engine(
            Api::Google,
            &base,
            vec![ModelInfo::unknown("gemini-x")],
            true,
        );
        run(&e, &ask(100, Some(Effort::Low), false, false), stream)
            .await
            .1
            .expect("answer");
        let seen = seen.lock().expect("lock");
        let first = with(
            plain("gemini-x", stream),
            &json!({ "reasoning_effort": "low" }),
        );
        assert_eq!(
            (seen.len(), &seen[0].1, &seen[1].1),
            (2, &first, &plain("gemini-x", stream))
        );
    }
}

#[tokio::test]
async fn an_effort_inside_the_switch_is_left_out_with_it() {
    for stream in [false, true] {
        let (base, seen) = serve(move |i, _| {
            if i == 0 {
                (400, "reasoning_effort: no".into())
            } else {
                good(stream)
            }
        });
        let e = engine(
            Api::OpenAiChat,
            &base,
            vec![ModelInfo::unknown("qwen-x")],
            true,
        );
        run(&e, &ask(100, Some(Effort::Low), false, false), stream)
            .await
            .1
            .expect("answer");
        let seen = seen.lock().expect("lock");
        assert_eq!(seen[0].1["chat_template_kwargs"]["reasoning_effort"], "low");
        assert_eq!((seen.len(), &seen[1].1), (2, &plain("qwen-x", stream)));
    }
}

#[tokio::test]
async fn two_steps_back_can_be_taken_together_or_one_after_the_other() {
    two_steps_back(CHAT, MODEL).await;
}

#[tokio::test]
async fn a_server_that_does_not_say_what_it_refused_gets_two_requests() {
    unsaid_refusal_gets_two_requests(CHAT, MODEL, |stream| {
        if stream {
            &["chat_template_kwargs", "stream_options"]
        } else {
            &["chat_template_kwargs"]
        }
    })
    .await;

    // With nothing optional in it, a request is not sent again at all. Nor is one with a bad key.
    for (status, effort) in [
        (400, None),
        (401, Some(Effort::High)),
        (403, Some(Effort::High)),
    ] {
        let (base, seen) = serve(move |_, _| (status, "no effort".into()));
        let e = engine(Api::OpenAiChat, &base, vec![ModelInfo::unknown("m")], true);
        run(&e, &ask(100, effort, false, false), false)
            .await
            .1
            .expect_err("refused");
        assert_eq!(seen.lock().expect("lock").len(), 1);
    }
}

#[tokio::test]
async fn a_refused_key_ends_the_call_before_any_step_back() {
    // A 400 that is about the key, though it names parts of the request too.
    let words = json!([{ "error": { "code": 400, "message": "API key not valid. (reasoning_effort, response_format)" } }]).to_string();
    for stream in [false, true] {
        let words = words.clone();
        let (base, seen) = serve(move |_, _| (400, words.clone()));
        let e = engine(
            Api::Google,
            &base,
            vec![ModelInfo::unknown("gemini-x")],
            true,
        );
        let end = run(&e, &ask(100, Some(Effort::High), true, false), stream)
            .await
            .1;
        assert!(matches!(end, Err(Error::Unauthorized { .. })), "{end:?}");
        let seen = seen.lock().expect("lock");
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].1["reasoning_effort"], "high");
        assert_eq!(seen[0].1["response_format"]["type"], "json_schema");
    }
}

/// The first, one for each of the four optional parts that a stream can have (the count, the
/// schema, the switch for thinking and the effort), and one for a smaller limit. Without a
/// stream there is no count, so five.
#[tokio::test]
async fn one_call_makes_at_most_six_requests() {
    makes_at_most(
        CHAT,
        MODEL,
        true,
        6,
        &[
            "stream_options",
            "schema",
            TIGHT,
            "chat_template_kwargs",
            "reasoning_effort",
        ],
    )
    .await;
    makes_at_most(
        CHAT,
        MODEL,
        false,
        5,
        &["schema", TIGHT, "reasoning_effort", "chat_template_kwargs"],
    )
    .await;
}

/// Only Anthropic lets another model answer, so nothing of it is sent here.
#[tokio::test]
async fn a_refusal_fallback_is_never_sent() {
    for stream in [false, true] {
        for on in [false, true] {
            let (body, beta) = asked_with_fallback(CHAT, MODEL, stream, on).await;
            assert_eq!(body, plain(MODEL, stream));
            assert!(!beta);
        }
    }
}
