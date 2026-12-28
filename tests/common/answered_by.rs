//! `InferenceResponse::answered_by` reports the model named by the service while keeping `model_id`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

use kamiai::{Api, EndpointConfig, Engine, InferenceRequest, ModelInfo, Target};
use serde_json::Value;

pub fn serve_body(body: String) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base_url = format!("http://{}/v1", listener.local_addr().expect("addr"));
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(stream) = conn else { break };
            let mut reader = BufReader::new(stream);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") && reader.read_line(&mut head).unwrap_or(0) > 0 {}
            let len = head
                .to_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length:")?.trim().parse().ok())
                .unwrap_or(0);
            let mut req_body = vec![0; len];
            let _ = reader.read_exact(&mut req_body);
            let out = reader.get_mut();
            let _ = write!(
                out,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = out.flush();
        }
    });
    base_url
}

pub fn events(items: &[Value]) -> String {
    items.iter().map(|v| format!("data: {v}\n\n")).collect()
}

pub fn engine(api: Api, base_url: String) -> Engine {
    Engine::builder()
        .endpoint(EndpointConfig {
            id: "ep".into(),
            name: "EP".into(),
            api,
            base_url,
            key_service: None,
            free: true,
            locality_override: None,
            static_models: vec![ModelInfo::unknown("requested-alias")],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: None,
        })
        .build()
}

pub fn request() -> InferenceRequest {
    let mut r = InferenceRequest::new("hello");
    r.target = Target::Pinned {
        endpoint: "ep".into(),
        model: "requested-alias".into(),
    };
    r
}

/// Who answered a request that came whole, by the service's own word. The model that was asked
/// for stays the model of the response.
pub async fn named_whole(api: Api, payload: Value) -> Option<String> {
    let resp = engine(api, serve_body(payload.to_string()))
        .infer(&request())
        .await
        .expect("infer");
    assert_eq!(resp.model_id, "requested-alias");
    resp.answered_by
}

/// The same for a stream of these events.
pub async fn named_in_stream(api: Api, all: &[Value]) -> Option<String> {
    let resp = engine(api, serve_body(events(all)))
        .infer_stream(&request(), &mut |_| {})
        .await
        .expect("stream");
    assert_eq!(resp.model_id, "requested-alias");
    resp.answered_by
}
