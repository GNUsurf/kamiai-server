//! What a caller asks for reaches each API in its own words, a server that refuses a part of it
//! loses only that part, and an answer of two models costs what both of them cost.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use kamiai::{
    Api, Effort, EndpointConfig, Engine, Error, InferenceRequest, InferenceResponse,
    MemorySecretStore, ModelInfo, SpendPolicy, StreamChunk,
};
use serde_json::{json, Value};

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

pub fn events(all: &[Value]) -> String {
    all.iter().map(|v| format!("data: {v}\n\n")).collect()
}

/// Dollars per million tokens in and out.
pub fn priced(id: &str, input: f64, output: f64) -> ModelInfo {
    let mut m = ModelInfo::unknown(id);
    m.input_per_mtok = Some(input);
    m.output_per_mtok = Some(output);
    m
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

/// The header of the beta under which another model may answer, as a server sees it.
pub const FALLBACK_BETA: &str = "anthropic-beta: server-side-fallback-2026-07-01\r\n";

/// One protocol in the words of its own tests.
#[derive(Clone, Copy)]
pub struct Words {
    pub api: Api,
    /// A whole answer, streamed or not: a JSON object, so that it fits a schema too.
    pub good: fn(bool) -> (u16, String),
    /// The whole body of a request to a model that asks for nothing special.
    pub plain: fn(&str, bool) -> Value,
    /// Everything optional that a request can hold.
    pub everything: fn() -> Value,
    /// Moves the schema from its own field into the words, as a server without one is asked.
    pub schema_in_words: fn(Value) -> Value,
    /// What is left when a server refuses the effort.
    pub effort_gone: fn(Value) -> Value,
}

/// An effort reaches a model as the fields of `more`, streamed or not.
pub async fn an_effort_reaches(w: Words, model: &'static str, effort: Option<Effort>, more: Value) {
    for stream in [false, true] {
        let (base, seen) = serve(move |_, _| (w.good)(stream));
        let e = engine(w.api, &base, vec![ModelInfo::unknown(model)], true);
        run(&e, &ask(100, effort, false, false), stream)
            .await
            .1
            .expect("answer");
        let seen = seen.lock().expect("lock");
        assert_eq!(seen.len(), 1);
        assert_eq!(
            seen[0].1,
            with((w.plain)(model, stream), &more),
            "{model} {effort:?}"
        );
    }
}

/// Asks for everything and refuses with each of `words` in turn. Gives back the bodies.
pub async fn refused(
    w: Words,
    model: &str,
    stream: bool,
    words: &'static [&'static str],
) -> Vec<Value> {
    let (base, seen) = serve(move |i, _| match words.get(i) {
        Some(said) => (if i % 2 == 0 { 400 } else { 422 }, (*said).to_string()),
        None => (w.good)(stream),
    });
    let e = engine(w.api, &base, vec![ModelInfo::unknown(model)], true);
    let r = run(&e, &ask(100, Some(Effort::High), true, true), stream)
        .await
        .1
        .expect("answer");
    assert_eq!(r.json, Some(json!({ "a": 1 })));
    let seen = seen.lock().expect("lock");
    // The beta goes along with its field, and only with it.
    for (head, body) in seen.iter() {
        let beta = head.contains(FALLBACK_BETA);
        assert_eq!(beta, body.get("fallbacks").is_some());
        assert_eq!(head.contains("anthropic-beta"), beta);
    }
    let bodies: Vec<Value> = seen.iter().map(|(_, body)| body.clone()).collect();
    assert_eq!(bodies[0], with((w.plain)(model, stream), &(w.everything)()));
    bodies
}

/// A server that names the effort, in any of these words, loses only the effort, and one that
/// names the schema only the schema.
pub async fn names_effort_or_schema(
    w: Words,
    model: &str,
    stream: bool,
    effort_words: &[&'static [&'static str]],
) {
    for said in effort_words {
        let sent = refused(w, model, stream, said).await;
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1], (w.effort_gone)(sent[0].clone()), "{said:?}");
    }

    let sent = refused(w, model, stream, &["the schema is not supported"]).await;
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1], (w.schema_in_words)(sent[0].clone()));
}

/// Two steps back can be taken together or one after the other.
pub async fn two_steps_back(w: Words, model: &str) {
    for stream in [false, true] {
        let both = |b: Value| (w.schema_in_words)((w.effort_gone)(b));
        let sent = refused(w, model, stream, &["no effort", "no schema"]).await;
        assert_eq!(sent.len(), 3);
        assert_eq!(sent[1], (w.effort_gone)(sent[0].clone()));
        assert_eq!(sent[2], both(sent[0].clone()));

        let sent = refused(w, model, stream, &["neither effort nor schema"]).await;
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1], both(sent[0].clone()));
    }
}

/// A server that does not say what it refused gets two requests: the second without anything
/// optional, which is the effort, the schema and what `also_gone` names for a stream or not.
pub async fn unsaid_refusal_gets_two_requests(
    w: Words,
    model: &str,
    also_gone: fn(bool) -> &'static [&'static str],
) {
    for stream in [false, true] {
        let sent = refused(w, model, stream, &["bad request"]).await;
        assert_eq!(sent.len(), 2);
        // Every optional part is gone at once.
        let bare = (w.schema_in_words)((w.effort_gone)(sent[0].clone()));
        assert_eq!(sent[1], without(bare, also_gone(stream)));

        // And one that goes on refusing is not asked a third time.
        let (base, seen) = serve(|_, _| (400, "bad request".into()));
        let e = engine(w.api, &base, vec![ModelInfo::unknown(model)], true);
        let end = run(&e, &ask(100, Some(Effort::High), true, true), stream)
            .await
            .1;
        assert!(
            matches!(end, Err(Error::Provider { status: 400, .. })),
            "{end:?}"
        );
        assert_eq!(seen.lock().expect("lock").len(), 2);
    }
}

/// A server that names one part after the other gets `most` requests, whether it gives in at
/// last or never does and names the same parts again.
pub async fn makes_at_most(
    w: Words,
    model: &str,
    stream: bool,
    most: usize,
    words: &'static [&'static str],
) {
    for gives_in in [true, false] {
        let (base, seen) = serve(move |i, _| {
            if gives_in && i + 1 == most {
                return (w.good)(stream);
            }
            (400, words[i % words.len()].to_string())
        });
        let e = engine(w.api, &base, vec![ModelInfo::unknown(model)], true);
        let end = run(&e, &ask(3800, Some(Effort::High), true, true), stream)
            .await
            .1;
        assert_eq!(end.is_ok(), gives_in, "{end:?}");
        assert_eq!(
            seen.lock().expect("lock").len(),
            most,
            "{:?} {stream}",
            w.api
        );
    }
}

/// A server whose first refusal is that the prompt does not fit.
pub const TIGHT: &str = "This model's maximum context length is 4096 tokens. However, your messages resulted in 1000 tokens.";

/// What a server gets when the caller does or does not let another model answer: the body, and
/// whether the header of the beta came with it. No other header of that name ever comes.
pub async fn asked_with_fallback(w: Words, model: &str, stream: bool, on: bool) -> (Value, bool) {
    let (base, seen) = serve(move |_, _| (w.good)(stream));
    let e = engine(w.api, &base, vec![ModelInfo::unknown(model)], true);
    run(&e, &ask(100, None, false, on), stream)
        .await
        .1
        .expect("answer");
    let seen = seen.lock().expect("lock");
    let beta = seen[0].0.contains(FALLBACK_BETA);
    assert_eq!(seen[0].0.contains("anthropic-beta"), beta);
    (seen[0].1.clone(), beta)
}
