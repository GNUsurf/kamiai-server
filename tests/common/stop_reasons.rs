//! Why an answer ended early is reported, and the token limit can be left out.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kamiai::{
    Api, Budget, EndpointConfig, Engine, Error, InferenceRequest, ModelInfo, SpendPolicy, Target,
};
use serde_json::{json, Value};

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

pub fn events(all: &[Value]) -> String {
    all.iter().map(|v| format!("data: {v}\n\n")).collect()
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

/// The reason of an answer that came whole and stopped early, and whether its message names
/// `word`.
pub async fn stopped_whole(api: Api, answer: &Value, word: &str) -> (String, bool) {
    let (base, _) = serve(answer.to_string(), usize::MAX);
    match engine(api, base).infer(&request(100)).await {
        Err(Error::Stopped {
            reason, message, ..
        }) => (reason, message.contains(word)),
        other => panic!("{other:?}"),
    }
}

/// An error inside a stream ends it as failed, and its code and words are kept.
pub async fn a_failure_is_told(api: Api, event: Value) {
    let (reason, message) = stopped(api, &[event]).await;
    assert_eq!(reason, "failed");
    assert!(
        message.contains("quota") && message.contains("used up"),
        "{message}"
    );
}

/// The limit a server was told, for a request without one and for one of 77 tokens.
pub async fn limits_sent(api: Api, field: &str) -> (Value, Value) {
    let (base, seen) = serve("{}".into(), usize::MAX);
    let e = engine(api, base);
    let _ = e.infer(&request(0)).await;
    let _ = e.infer(&request(77)).await;
    let seen = seen.lock().expect("lock");
    (seen[0][field].clone(), seen[1][field].clone())
}

/// Two paid endpoints that give the same answer, within a budget. The second must stay unasked.
pub struct Pair {
    pub engine: Engine,
    pub seen: Seen,
    pub unseen: Seen,
}

pub fn paid_pair(api: Api, answer: String) -> Pair {
    let (first, seen) = serve(answer.clone(), usize::MAX);
    let (second, unseen) = serve(answer, usize::MAX);
    let paid = |id: &str, base_url| {
        let mut m = ModelInfo::unknown("m");
        (m.input_per_mtok, m.output_per_mtok) = (Some(3.0), Some(15.0));
        EndpointConfig {
            id: id.into(),
            name: id.into(),
            api,
            base_url,
            key_service: None,
            free: false,
            locality_override: None,
            static_models: vec![m],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        }
    };
    let engine = Engine::builder()
        .endpoint(paid("a", first))
        .endpoint(paid("b", second))
        .budget(Budget::new(1_000_000))
        .build();
    Pair {
        engine,
        seen,
        unseen,
    }
}

impl Pair {
    /// Only the first endpoint was asked, once, and the budget was charged.
    pub fn asked_once_and_paid(&self) {
        assert_eq!(
            (
                self.seen.lock().expect("lock").len(),
                self.unseen.lock().expect("lock").len()
            ),
            (1, 0)
        );
        assert!(self.engine.budget().expect("budget").spent_microdollars > 0);
    }
}
