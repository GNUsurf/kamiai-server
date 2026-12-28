//! Costs come from counted tokens, budgets hold, and one request gets one answer from the model
//! that was asked for.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use kamiai::{
    Api, Budget, EndpointConfig, Engine, Error, InferenceRequest, InferenceResponse, ModelInfo,
    SpendPolicy, StreamChunk,
};
use serde_json::Value;

/// Path and JSON body of every request a server got.
pub type Seen = Arc<Mutex<Vec<(String, Value)>>>;

/// Answers each request with the raw HTTP text that answer returns for its path and body.
pub fn serve(answer: impl Fn(&str, &Value) -> String + Send + 'static) -> (String, Seen) {
    let door = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", door.local_addr().expect("addr"));
    let seen = Seen::default();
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
            let mut body = vec![0; long];
            c.read_exact(&mut body).expect("body");
            let path = head.split(' ').nth(1).unwrap_or_default().to_string();
            let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let out = answer(&path, &body);
            kept.lock().expect("lock").push((path, body));
            let _ = c.get_mut().write_all(out.as_bytes());
        }
    });
    (base, seen)
}

pub fn http(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
}

pub fn ok(body: &Value) -> String {
    http("200 OK", &body.to_string())
}

pub fn events(all: &[Value]) -> String {
    all.iter().map(|v| format!("data: {v}\n\n")).collect()
}

/// Three dollars in, fifteen out, thirty cents for cached input, per million tokens.
pub fn priced(id: &str) -> ModelInfo {
    let mut m = ModelInfo::unknown(id);
    m.input_per_mtok = Some(3.0);
    m.output_per_mtok = Some(15.0);
    m.cache_read_per_mtok = Some(0.3);
    m
}

pub fn endpoint(id: &str, api: Api, base_url: String, models: Vec<ModelInfo>) -> EndpointConfig {
    EndpointConfig {
        id: id.into(),
        name: id.into(),
        api,
        base_url,
        key_service: None,
        free: false,
        locality_override: None,
        dynamic_models: models.is_empty(),
        static_models: models,
        connect_timeout_ms: 1000,
        max_concurrency: None,
    }
}

pub fn free(id: &str, api: Api, base_url: String, models: Vec<ModelInfo>) -> EndpointConfig {
    EndpointConfig {
        free: true,
        ..endpoint(id, api, base_url, models)
    }
}

pub fn within(limit_microdollars: u64) -> InferenceRequest {
    let mut r = InferenceRequest::new("hi");
    r.policy.spend = SpendPolicy::Budgeted { limit_microdollars };
    r
}

/// Streams a request and gives back what the caller heard and how it ended.
pub async fn listen(
    e: &Engine,
    r: &InferenceRequest,
) -> (String, Result<InferenceResponse, Error>) {
    let mut heard = String::new();
    let end = e
        .infer_stream(r, &mut |c| {
            if let StreamChunk::Text(t) = c {
                heard += &t;
            }
        })
        .await;
    (heard, end)
}

/// A server that sends all and then breaks the connection.
pub fn breaks_after(all: Vec<Value>) -> (String, Seen) {
    serve(move |_, _| {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-length: 99999\r\n\r\n{}",
            events(&all)
        )
    })
}

/// A whole answer costs this much, and the budget is charged the same.
pub async fn costs(api: Api, answer: Value, cost: u64) {
    let (base, _) = serve(move |_, _| ok(&answer));
    let e = Engine::builder()
        .endpoint(endpoint("e", api, base, vec![priced("m")]))
        .budget(Budget::new(1_000_000))
        .build();
    let r = e.infer(&within(1_000_000)).await.expect("answer");
    assert_eq!(r.cost_microdollars, Some(cost), "{api:?}");
    assert_eq!(
        e.budget().expect("budget").spent_microdollars,
        cost,
        "{api:?}"
    );
}

/// A stream of these events counts 25 tokens in and 500 out, and costs what they cost. Gives
/// back whether the request asked for the count.
pub async fn a_stream_counts(api: Api, all: Vec<Value>) -> bool {
    let (base, seen) = serve(move |_, _| http("200 OK", &events(&all)));
    let e = Engine::builder()
        .endpoint(endpoint("e", api, base, vec![priced("m")]))
        .build();
    let r = listen(&e, &within(1_000_000)).await.1.expect("answer");
    assert_eq!(
        (r.usage.input_tokens, r.usage.output_tokens),
        (25, 500),
        "{api:?}"
    );
    assert_eq!(r.cost_microdollars, Some(75 + 7500), "{api:?}");
    let seen = seen.lock().expect("lock");
    seen[0].1["stream_options"]["include_usage"] == true
}
