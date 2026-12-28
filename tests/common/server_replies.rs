//! What servers answer is read whole: replies in parts, thinking in the text, the reasons they give
//! for a refusal, how long to wait, and what a cut-off answer cost.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use kamiai::{
    Api, EndpointConfig, Engine, Error, InferenceRequest, InferenceResponse, MemorySecretStore,
    ModelInfo, StreamChunk, Usage,
};
use serde_json::{json, Value};

/// Answers each request with what `answer` returns for its method and path, and notes those.
pub fn serve(
    answer: impl Fn(&str) -> String + Send + 'static,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let door = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}", door.local_addr().expect("addr"));
    let seen = Arc::<Mutex<Vec<String>>>::default();
    let kept = seen.clone();
    std::thread::spawn(move || {
        for c in door.incoming() {
            let mut c = BufReader::new(c.expect("connection"));
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") && c.read_line(&mut head).unwrap_or(0) > 0 {}
            let long = head
                .to_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length:")?.trim().parse().ok())
                .unwrap_or(0);
            c.read_exact(&mut vec![0; long]).expect("body");
            let asked = head.split(" HTTP/").next().unwrap_or_default().to_string();
            let out = answer(&asked);
            kept.lock().expect("lock").push(asked);
            let _ = c.get_mut().write_all(out.as_bytes());
        }
    });
    (base, seen)
}

pub fn http(status: u16, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status} X\r\n{headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub fn events(all: &[Value]) -> String {
    all.iter().map(|v| format!("data: {v}\n\n")).collect()
}

pub fn endpoint(api: Api, base_url: String, dynamic: bool) -> EndpointConfig {
    EndpointConfig {
        id: "e".into(),
        name: "e".into(),
        api,
        base_url,
        key_service: Some("e".into()),
        free: true,
        locality_override: None,
        static_models: if dynamic {
            vec![]
        } else {
            vec![ModelInfo::unknown("m")]
        },
        dynamic_models: dynamic,
        connect_timeout_ms: 1000,
        max_concurrency: None,
    }
}

pub fn engine(endpoint: EndpointConfig, exact: Option<bool>) -> Engine {
    let secrets = Arc::new(MemorySecretStore::new());
    secrets.insert("e", "k-of-the-test");
    let mut b = Engine::builder().secrets(secrets).endpoint(endpoint);
    if let Some(exact) = exact {
        b = b.exact_base_urls(exact);
    }
    b.build()
}

/// Asks, streamed or not, and gives back what a caller of a stream heard too.
pub async fn run(
    e: &Engine,
    schema: bool,
    stream: bool,
) -> (String, Result<InferenceResponse, Error>) {
    let mut r = InferenceRequest::new("words of the question");
    r.json_schema = schema.then(|| json!({ "type": "object" }));
    let mut heard = String::new();
    let end = if stream {
        e.infer_stream(&r, &mut |c| {
            if let StreamChunk::Text(t) = c {
                heard += &t;
            }
        })
        .await
    } else {
        e.infer(&r).await
    };
    (heard, end)
}

/// Asks a server that always answers `out`.
pub async fn answered(
    api: Api,
    schema: bool,
    stream: bool,
    out: String,
) -> (String, Result<InferenceResponse, Error>) {
    let (base, _) = serve(move |_| out.clone());
    run(&engine(endpoint(api, base, false), None), schema, stream).await
}

/// How a call ended that was to give an object, and what it had used by then.
pub async fn used(api: Api, stream: bool, out: String) -> (String, Usage) {
    match answered(api, true, stream, out).await.1 {
        Err(Error::Stopped { reason, usage, .. }) => (reason, usage),
        other => panic!("{other:?}"),
    }
}

/// A count of tokens in, out and for thinking.
pub fn count(input_tokens: u64, output_tokens: u64, reasoning_tokens: Option<u32>) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        reasoning_tokens,
        ..Usage::default()
    }
}

/// What a server is asked first when its base URL ends in `/v4` and is used as it was given.
pub async fn asked_behind_v4(api: Api, stream: bool) -> String {
    let (base, seen) = serve(|_| http(500, "", ""));
    let e = engine(endpoint(api, base + "/v4", false), Some(true));
    run(&e, false, stream).await.1.expect_err("refused");
    let seen = seen.lock().expect("lock");
    seen[0].clone()
}
