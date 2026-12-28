//! What a caller asks for reaches a chat endpoint in its own words, and a server that refuses a
//! part of it loses only that part.

use kamiai::{Api, Effort, Error, ModelInfo};
use serde_json::{json, Value};

use crate::common::effort_and_fallback::{
    ask, asked_at_most, effort_gone, efforts_arrive, engine, fallback_goes_out, goes_on_refusing,
    good, loses_the_part_it_names, plain, refused, run, schema_in_words, serve, steps_back_twice,
    with, without, CHAT, TIGHT,
};

#[tokio::test]
async fn an_effort_reaches_chat_endpoints_in_their_own_words() {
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
    let cases = vec![
        (Api::Google, "gemini-4-neon", None, nothing()),
        (Api::Google, "gemini-4-neon", off, word("low")),
        (Api::Google, "gemini-4-neon", low, word("low")),
        (Api::Google, "gemini-4-neon", medium, word("medium")),
        (Api::Google, "gemini-4-neon", high, word("high")),
        (Api::Google, "gemini-4-neon", max, word("high")),
        (Api::Google, "gemini-2.5-flash-lite", off, word("none")),
        // No Gemini, and no server of one's own either.
        (Api::Google, "unheard-of", high, nothing()),
        (Api::OpenAiChat, "unheard-of", None, nothing()),
        (Api::OpenAiChat, "unheard-of", off, think(false)),
        (Api::OpenAiChat, "unheard-of", low, both("low")),
        (Api::OpenAiChat, "unheard-of", medium, both("medium")),
        (Api::OpenAiChat, "unheard-of", high, both("high")),
        (Api::OpenAiChat, "unheard-of", max, both("high")),
        // The families that were known before are asked as before.
        (Api::OpenAiChat, "qwen-x", off, think(false)),
        (
            Api::OpenAiChat,
            "qwen-x",
            low,
            json!({ "chat_template_kwargs": { "enable_thinking": true, "reasoning_effort": "low" } }),
        ),
        (Api::OpenAiChat, "mistral-x", medium, word("high")),
        (Api::OpenAiChat, "claude-x", high, nothing()),
    ];
    efforts_arrive(cases).await;
}

#[tokio::test]
async fn a_server_that_names_one_part_loses_only_that() {
    let (api, model) = CHAT;
    for stream in [false, true] {
        loses_the_part_it_names(
            api,
            model,
            stream,
            &[
                &["reasoning_effort is not supported"],
                &["REASONING_EFFORT: extra field"],
            ],
        )
        .await;
    }

    for stream in [false, true] {
        for words in [
            &["chat_template_kwargs is not supported"],
            &["CHAT_TEMPLATE_KWARGS: extra field"],
            &["unknown key enable_thinking"],
        ] {
            let sent = refused(api, model, stream, words).await;
            assert_eq!(
                (sent.len(), &sent[1]),
                (2, &without(sent[0].clone(), &["chat_template_kwargs"]))
            );
        }
        // A server that takes neither loses them one after the other, or both when it names both.
        let neither = |b: &Value| without(b.clone(), &["chat_template_kwargs", "reasoning_effort"]);
        let sent = refused(
            api,
            model,
            stream,
            &["no chat_template_kwargs", "no reasoning_effort"],
        )
        .await;
        assert_eq!((sent.len(), &sent[2]), (3, &neither(&sent[0])));
        let sent = refused(
            api,
            model,
            stream,
            &["no chat_template_kwargs, no reasoning_effort"],
        )
        .await;
        assert_eq!((sent.len(), &sent[1]), (2, &neither(&sent[0])));
    }
    let sent = refused(api, model, true, &["unknown field stream_options"]).await;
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
        let sent = refused(Api::OpenAiChat, "unheard-of", true, words).await;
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
                good(Api::Google, stream)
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
            plain(Api::Google, "gemini-x", stream),
            &json!({ "reasoning_effort": "low" }),
        );
        assert_eq!(
            (seen.len(), &seen[0].1, &seen[1].1),
            (2, &first, &plain(Api::Google, "gemini-x", stream))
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
                good(Api::OpenAiChat, stream)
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
        assert_eq!(
            (seen.len(), &seen[1].1),
            (2, &plain(Api::OpenAiChat, "qwen-x", stream))
        );
    }
}

#[tokio::test]
async fn two_steps_back_can_be_taken_together_or_one_after_the_other() {
    let (api, model) = CHAT;
    for stream in [false, true] {
        steps_back_twice(api, model, stream).await;
    }
}

#[tokio::test]
async fn a_server_that_does_not_say_what_it_refused_gets_two_requests() {
    let (api, model) = CHAT;
    for stream in [false, true] {
        let sent = refused(api, model, stream, &["bad request"]).await;
        assert_eq!(sent.len(), 2);
        // Every optional part is gone at once.
        let mut bare = schema_in_words(api, effort_gone(api, sent[0].clone()));
        bare = without(bare, &["chat_template_kwargs"]);
        if stream {
            bare = without(bare, &["stream_options"]);
        }
        assert_eq!(sent[1], bare);

        // And one that goes on refusing is not asked a third time.
        goes_on_refusing(api, model, stream).await;
    }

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
async fn a_key_that_google_refuses_ends_the_call_before_any_step_back() {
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

#[tokio::test]
async fn one_call_makes_at_most_six_requests() {
    let (api, model) = CHAT;
    asked_at_most(
        api,
        model,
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
    asked_at_most(
        api,
        model,
        false,
        5,
        &["schema", TIGHT, "reasoning_effort", "chat_template_kwargs"],
    )
    .await;
}

/// Only Anthropic has a model of its own to answer what another one declines.
#[tokio::test]
async fn the_refusal_fallback_is_never_sent_to_a_chat_endpoint() {
    let (api, model) = CHAT;
    for stream in [false, true] {
        for on in [false, true] {
            fallback_goes_out(api, model, stream, on, false).await;
        }
    }
}
