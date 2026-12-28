//! A server that gives every request the same answer, and a request for an object.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kamiai::{
    Api, EndpointConfig, Engine, Error, InferenceRequest, ModelInfo, SpendPolicy, Target,
};
use serde_json::{json, Value};

use super::events;

pub type Seen = Arc<Mutex<Vec<Value>>>;

/// Gives every request the same answer, in pieces of `piece` bytes.
pub fn serve(answer: String, piece: usize) -> (String, Seen) {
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
            kept.lock()
                .expect("lock")
                .push(serde_json::from_slice(&body).expect("JSON"));
            let to = c.get_mut();
            let _ = to.set_nodelay(true);
            let _ = write!(
                to,
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                answer.len()
            );
            for p in answer.as_bytes().chunks(piece) {
                let _ = to.write_all(p);
                let _ = to.flush();
                if piece < 64 {
                    std::thread::sleep(Duration::from_millis(2));
                }
            }
        }
    });
    (base, seen)
}

pub fn engine(api: Api, base_url: String) -> Engine {
    Engine::builder()
        .endpoint(EndpointConfig {
            id: "e".into(),
            name: "E".into(),
            api,
            base_url,
            key_service: None,
            free: true,
            locality_override: None,
            static_models: vec![ModelInfo::unknown("m")],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        })
        .build()
}

pub fn request(max_tokens: u32) -> InferenceRequest {
    let mut r = InferenceRequest::new("hi");
    r.max_tokens = max_tokens;
    r.json_schema = Some(json!({ "type": "object" }));
    r.policy.spend = SpendPolicy::Unrestricted;
    r.target = Target::Pinned {
        endpoint: "e".into(),
        model: "m".into(),
    };
    r
}

/// The reason and message of an answer that was streamed and stopped early.
pub async fn stopped(api: Api, all: &[Value]) -> (String, String) {
    let (base, _) = serve(events(all), usize::MAX);
    match engine(api, base)
        .infer_stream(&request(100), &mut |_| {})
        .await
    {
        Err(Error::Stopped {
            reason, message, ..
        }) => (reason, message),
        other => panic!("{other:?}"),
    }
}

/// An error inside a stream ends it as failed, with the words of the error.
pub async fn fails_inside_a_stream(api: Api, event: Value) {
    let (reason, message) = stopped(api, &[event]).await;
    assert_eq!(reason, "failed");
    assert!(
        message.contains("quota") && message.contains("used up"),
        "{message}"
    );
}

/// A whole answer that stopped early is told by its reason, and by the error when it failed.
pub async fn stops_without_a_stream(api: Api, answer: Value, reason: &str) {
    let (base, _) = serve(answer.to_string(), usize::MAX);
    match engine(api, base).infer(&request(100)).await {
        Err(Error::Stopped {
            reason: r, message, ..
        }) => {
            assert_eq!(r, reason);
            assert_eq!(message.contains("quota"), reason == "failed", "{message}");
        }
        other => panic!("{other:?}"),
    }
}

/// What `field` holds in a request with a limit of zero, and in one with a limit of 77.
pub async fn limits_sent(api: Api, field: &str) -> (Value, Value) {
    let (base, seen) = serve("{}".into(), usize::MAX);
    let e = engine(api, base);
    let _ = e.infer(&request(0)).await;
    let _ = e.infer(&request(77)).await;
    let seen = seen.lock().expect("lock");
    (seen[0][field].clone(), seen[1][field].clone())
}
