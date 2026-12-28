//! A server that answers by the place of a request in the row, and what a request holds for each
//! API when everything optional is asked for.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use kamiai::{
    Api, Effort, EndpointConfig, Engine, Error, InferenceRequest, InferenceResponse,
    MemorySecretStore, ModelInfo, SpendPolicy, StreamChunk,
};
use serde_json::{json, Value};

use super::events;

/// Head and JSON body of every request a server got.
pub type Seen = Arc<Mutex<Vec<(String, Value)>>>;

/// Answers each request with what `answer` returns for its place in the row and its body.
pub fn serve(answer: impl Fn(usize, &Value) -> (u16, String) + Send + 'static) -> (String, Seen) {
    let door = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", door.local_addr().expect("addr"));
    let seen = Seen::default();
    let kept = seen.clone();
    std::thread::spawn(move || {
        for (i, c) in door.incoming().enumerate() {
            let mut c = BufReader::new(c.expect("connection"));
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") && c.read_line(&mut head).unwrap_or(0) > 0 {}
            let head = head.to_lowercase();
            let long = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:")?.trim().parse().ok())
                .unwrap_or(0);
            let mut body = vec![0; long];
            c.read_exact(&mut body).expect("body");
            let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let (status, out) = answer(i, &body);
            kept.lock().expect("lock").push((head, body));
            let _ = write!(
                c.get_mut(),
                "HTTP/1.1 {status} X\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{out}",
                out.len()
            );
        }
    });
    (base, seen)
}

/// A whole answer in the words of an API: a JSON object, so that it fits a schema too.
pub fn good(api: Api, stream: bool) -> (u16, String) {
    let text = "{\"a\":1}";
    let out = match (api, stream) {
        (Api::OpenAiChat | Api::Google, false) => {
            json!({ "choices": [{ "message": { "content": text }, "finish_reason": "stop" }] })
                .to_string()
        }
        (Api::OpenAiChat | Api::Google, true) => events(&[
            json!({ "choices": [{ "delta": { "content": text }, "finish_reason": "stop" }] }),
        ]),
        (Api::OpenAiResponses, false) => {
            json!({ "status": "completed", "output_text": text }).to_string()
        }
        (Api::OpenAiResponses, true) => events(&[
            json!({ "type": "response.output_text.delta", "delta": text }),
            json!({ "type": "response.completed", "response": { "status": "completed" } }),
        ]),
        (Api::Anthropic, false) => {
            json!({ "content": [{ "type": "text", "text": text }], "stop_reason": "end_turn" })
                .to_string()
        }
        (Api::Anthropic, true) => events(&[
            json!({ "type": "content_block_delta", "delta": { "text": text } }),
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" } }),
            json!({ "type": "message_stop" }),
        ]),
    };
    (200, out)
}

pub fn engine(api: Api, base_url: &str, models: Vec<ModelInfo>, free: bool) -> Engine {
    let secrets = Arc::new(MemorySecretStore::new());
    secrets.insert("e", "k");
    Engine::builder()
        .secrets(secrets)
        .endpoint(EndpointConfig {
            id: "e".into(),
            name: "e".into(),
            api,
            base_url: base_url.into(),
            key_service: Some("e".into()),
            free,
            locality_override: None,
            static_models: models,
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        })
        .build()
}

pub fn ask(
    max_tokens: u32,
    effort: Option<Effort>,
    schema: bool,
    fallback: bool,
) -> InferenceRequest {
    let mut r = InferenceRequest::new("hi");
    r.max_tokens = max_tokens;
    r.job.effort = effort;
    r.json_schema = schema.then(|| json!({ "type": "object" }));
    r.refusal_fallback = fallback;
    r.policy.spend = SpendPolicy::Unrestricted;
    r
}

/// Asks, streamed or not, and gives back what a caller of a stream heard too.
pub async fn run(
    e: &Engine,
    r: &InferenceRequest,
    stream: bool,
) -> (String, Result<InferenceResponse, Error>) {
    let mut heard = String::new();
    let end = if stream {
        e.infer_stream(r, &mut |c| {
            if let StreamChunk::Text(t) = c {
                heard += &t;
            }
        })
        .await
    } else {
        e.infer(r).await
    };
    (heard, end)
}

/// The whole body of a request that asks for nothing special.
pub fn plain(api: Api, model: &str, stream: bool) -> Value {
    match api {
        Api::OpenAiChat | Api::Google => {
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
        Api::OpenAiResponses => json!({
            "model": model,
            "instructions": "",
            "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }],
            "store": false,
            "stream": stream,
            "max_output_tokens": 100,
        }),
        Api::Anthropic => json!({
            "model": model,
            "max_tokens": 100,
            "stream": stream,
            "messages": [{ "role": "user", "content": [{ "type": "text", "text": "hi" }] }],
        }),
    }
}

/// Puts the fields of `more` into `body`.
pub fn with(mut body: Value, more: &Value) -> Value {
    for (name, value) in more.as_object().expect("object") {
        body[name] = value.clone();
    }
    body
}

pub fn without(mut body: Value, names: &[&str]) -> Value {
    for name in names {
        body.as_object_mut()
            .expect("object")
            .remove(*name)
            .expect("was there");
    }
    body
}

/// Asks with each effort, streamed and not, and holds the one body that was sent against the
/// plain one with the fields of the case.
pub async fn efforts_arrive(cases: Vec<(Api, &'static str, Option<Effort>, Value)>) {
    for (api, model, effort, more) in cases {
        for stream in [false, true] {
            let (base, seen) = serve(move |_, _| good(api, stream));
            let e = engine(api, &base, vec![ModelInfo::unknown(model)], true);
            run(&e, &ask(100, effort, false, false), stream)
                .await
                .1
                .expect("answer");
            let seen = seen.lock().expect("lock");
            assert_eq!(seen.len(), 1);
            assert_eq!(
                seen[0].1,
                with(plain(api, model, stream), &more),
                "{model} {effort:?}"
            );
        }
    }
}

/// A model of each API that takes everything optional.
pub const ANTHROPIC: (Api, &str) = (Api::Anthropic, "claude-opus-5-5");
pub const RESPONSES: (Api, &str) = (Api::OpenAiResponses, "gpt-5.6");
pub const CHAT: (Api, &str) = (Api::OpenAiChat, "unheard-of");

/// Everything optional that a request can hold.
pub fn everything(api: Api) -> Value {
    let schema = json!({ "type": "object" });
    match api {
        Api::Anthropic => json!({
            "output_config": { "effort": "high", "format": { "type": "json_schema", "schema": schema } },
            "fallbacks": "default",
        }),
        Api::OpenAiResponses => json!({
            "reasoning": { "effort": "high" },
            "text": { "format": { "type": "json_schema", "name": "answer", "strict": true, "schema": schema } },
        }),
        _ => json!({
            "chat_template_kwargs": { "enable_thinking": true },
            "reasoning_effort": "high",
            "response_format": { "type": "json_schema", "json_schema": { "name": "answer", "strict": true, "schema": schema } },
        }),
    }
}

/// Moves the schema from its own field into the words, as a server without one is asked.
pub fn schema_in_words(api: Api, mut body: Value) -> Value {
    let system =
        "\n\nRespond with a single JSON object matching this schema:\n{\"type\":\"object\"}";
    match api {
        Api::Anthropic => {
            body["system"] = json!(system);
            body["output_config"]
                .as_object_mut()
                .expect("object")
                .remove("format")
                .expect("was there");
            if body["output_config"] == json!({}) {
                return without(body, &["output_config"]);
            }
            body
        }
        Api::OpenAiResponses => {
            body["instructions"] = json!(system);
            without(body, &["text"])
        }
        _ => {
            body["messages"] = json!([{ "role": "system", "content": system }, { "role": "user", "content": "hi" }]);
            without(body, &["response_format"])
        }
    }
}

/// What is left when a server refuses the effort. The switch for thinking is a part of its own.
pub fn effort_gone(api: Api, mut body: Value) -> Value {
    match api {
        Api::Anthropic => {
            body["output_config"]
                .as_object_mut()
                .expect("object")
                .remove("effort")
                .expect("was there");
            body
        }
        Api::OpenAiResponses => without(body, &["reasoning"]),
        _ => without(body, &["reasoning_effort"]),
    }
}

/// Asks for everything and refuses with each of `words` in turn. Gives back the bodies.
pub async fn refused(
    api: Api,
    model: &str,
    stream: bool,
    words: &'static [&'static str],
) -> Vec<Value> {
    let (base, seen) = serve(move |i, _| match words.get(i) {
        Some(w) => (if i % 2 == 0 { 400 } else { 422 }, (*w).to_string()),
        None => good(api, stream),
    });
    let e = engine(api, &base, vec![ModelInfo::unknown(model)], true);
    let r = run(&e, &ask(100, Some(Effort::High), true, true), stream)
        .await
        .1
        .expect("answer");
    assert_eq!(r.json, Some(json!({ "a": 1 })));
    let seen = seen.lock().expect("lock");
    // The beta goes along with its field, and only with it.
    for (head, body) in seen.iter() {
        let beta = head.contains("anthropic-beta: server-side-fallback-2026-07-01\r\n");
        assert_eq!(beta, body.get("fallbacks").is_some());
        assert_eq!(head.contains("anthropic-beta"), beta);
    }
    let bodies: Vec<Value> = seen.iter().map(|(_, body)| body.clone()).collect();
    assert_eq!(bodies[0], with(plain(api, model, stream), &everything(api)));
    bodies
}

/// A server that names one part loses the effort for each of `words`, and only the schema when
/// it names that.
pub async fn loses_the_part_it_names(
    api: Api,
    model: &str,
    stream: bool,
    words: &[&'static [&'static str]],
) {
    for w in words {
        let sent = refused(api, model, stream, w).await;
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1], effort_gone(api, sent[0].clone()), "{w:?}");
    }

    let sent = refused(api, model, stream, &["the schema is not supported"]).await;
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1], schema_in_words(api, sent[0].clone()));
}

/// The effort and the schema are given up one after the other, or both at once.
pub async fn steps_back_twice(api: Api, model: &str, stream: bool) {
    let both = |b: Value| schema_in_words(api, effort_gone(api, b));
    let sent = refused(api, model, stream, &["no effort", "no schema"]).await;
    assert_eq!(sent.len(), 3);
    assert_eq!(sent[1], effort_gone(api, sent[0].clone()));
    assert_eq!(sent[2], both(sent[0].clone()));

    let sent = refused(api, model, stream, &["neither effort nor schema"]).await;
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1], both(sent[0].clone()));
}

/// A server that goes on refusing without a reason is not asked a third time.
pub async fn goes_on_refusing(api: Api, model: &str, stream: bool) {
    let (base, seen) = serve(|_, _| (400, "bad request".into()));
    let e = engine(api, &base, vec![ModelInfo::unknown(model)], true);
    let end = run(&e, &ask(100, Some(Effort::High), true, true), stream)
        .await
        .1;
    assert!(
        matches!(end, Err(Error::Provider { status: 400, .. })),
        "{end:?}"
    );
    assert_eq!(seen.lock().expect("lock").len(), 2);
}

/// A refusal that leaves room for a smaller answer.
pub const TIGHT: &str = "This model's maximum context length is 4096 tokens. However, your messages resulted in 1000 tokens.";

/// A server that refuses with one of `words` after the other gets `most` requests: one that gives
/// in at last, and one that never does and names the same parts again.
pub async fn asked_at_most(
    api: Api,
    model: &str,
    stream: bool,
    most: usize,
    words: &'static [&'static str],
) {
    for gives_in in [true, false] {
        let (base, seen) = serve(move |i, _| {
            if gives_in && i + 1 == most {
                return good(api, stream);
            }
            (400, words[i % words.len()].to_string())
        });
        let e = engine(api, &base, vec![ModelInfo::unknown(model)], true);
        let end = run(&e, &ask(3800, Some(Effort::High), true, true), stream)
            .await
            .1;
        assert_eq!(end.is_ok(), gives_in, "{end:?}");
        assert_eq!(seen.lock().expect("lock").len(), most, "{api:?} {stream}");
    }
}

/// Asks with the refusal fallback on or off. Its field and its beta go out only when `sent`.
pub async fn fallback_goes_out(api: Api, model: &str, stream: bool, on: bool, sent: bool) {
    let (base, seen) = serve(move |_, _| good(api, stream));
    let e = engine(api, &base, vec![ModelInfo::unknown(model)], true);
    run(&e, &ask(100, None, false, on), stream)
        .await
        .1
        .expect("answer");
    let seen = seen.lock().expect("lock");
    let more = if sent {
        json!({ "fallbacks": "default" })
    } else {
        json!({})
    };
    assert_eq!(seen[0].1, with(plain(api, model, stream), &more));
    assert_eq!(
        seen[0]
            .0
            .contains("anthropic-beta: server-side-fallback-2026-07-01\r\n"),
        sent
    );
    assert_eq!(seen[0].0.contains("anthropic-beta"), sent);
}
