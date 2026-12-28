//! Why an answer ended early is reported, and the token limit can be left out.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use kamiai::{Api, EndpointConfig, Engine, Error, ModelInfo};
use serde_json::{json, Value};

use crate::common::events;
use crate::common::stop_reasons::{
    engine, fails_inside_a_stream, limits_sent, request, serve, stopped,
};

#[tokio::test]
async fn an_early_stop_is_told_by_its_reason() {
    let cut =
        [json!({ "choices": [{ "delta": { "content": "{\"a\":" }, "finish_reason": "length" }] })];
    assert_eq!(stopped(Api::OpenAiChat, &cut).await.0, "length");
}

#[tokio::test]
async fn an_error_inside_a_stream_is_not_lost() {
    let error = json!({ "code": "quota", "message": "used up" });
    fails_inside_a_stream(Api::OpenAiChat, json!({ "error": error })).await;
}

#[tokio::test]
async fn the_limit_is_left_out_when_it_is_zero() {
    assert_eq!(
        limits_sent(Api::OpenAiChat, "max_tokens").await,
        (Value::Null, json!(77))
    );
}

#[tokio::test]
async fn a_character_split_between_chunks_stays_whole() {
    let all = [
        json!({ "choices": [{ "delta": { "content": "{\"a\":\"結理愛 é\"}" }, "finish_reason": "stop" }] }),
    ];
    let (base, _) = serve(events(&all), 1);
    let r = engine(Api::OpenAiChat, base)
        .infer_stream(&request(100), &mut |_| {})
        .await
        .expect("answer");
    assert_eq!(r.json.expect("json")["a"], "結理愛 é");
}

fn serve_sequence(answers: Vec<String>) -> String {
    let door = TcpListener::bind("127.0.0.1:0").expect("bind");
    let base = format!("http://{}/v1", door.local_addr().expect("addr"));
    let count = Arc::new(AtomicUsize::new(0));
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
            let idx = count.fetch_add(1, Ordering::SeqCst);
            let answer = answers.get(idx).or_else(|| answers.last()).expect("answer");
            let to = c.get_mut();
            let _ = to.set_nodelay(true);
            let _ = write!(
                to,
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                answer.len()
            );
            let _ = to.write_all(answer.as_bytes());
            let _ = to.flush();
        }
    });
    base
}

#[tokio::test]
async fn concurrency_permit_is_released_when_an_answer_stops_early() {
    // 1. Streaming answer ends in Error::Stopped; permit is released at once for the next call.
    let stream_stopped = events(&[json!({
        "choices": [{ "delta": { "content": "{\"a\":" }, "finish_reason": "length" }]
    })]);
    let stream_ok = events(&[json!({
        "choices": [{ "delta": { "content": "{\"ok\":true}" }, "finish_reason": "stop" }]
    })]);
    let base = serve_sequence(vec![stream_stopped, stream_ok]);
    let engine = Engine::builder()
        .endpoint(EndpointConfig {
            id: "e".into(),
            name: "E".into(),
            api: Api::OpenAiChat,
            base_url: base,
            key_service: None,
            free: true,
            locality_override: None,
            static_models: vec![ModelInfo::unknown("m")],
            dynamic_models: false,
            connect_timeout_ms: 1000,
            max_concurrency: Some(1),
        })
        .slot_wait_timeout(Duration::from_millis(500))
        .build();

    let first = engine.infer_stream(&request(100), &mut |_| {}).await;
    assert!(matches!(first, Err(Error::Stopped { .. })), "{first:?}");
    assert_eq!(engine.concurrency().in_flight("e"), 0);

    let start = Instant::now();
    let second = engine
        .infer_stream(&request(100), &mut |_| {})
        .await
        .expect("second request gets slot immediately");
    assert_eq!(second.json.expect("json")["ok"], true);
    assert!(start.elapsed() < Duration::from_millis(400));

    // 2. Non-stream answer ends in Error::Stopped; a concurrent waiter receives the slot right away.
    let non_stream_stopped = json!({
        "choices": [{ "message": { "content": "{\"a\":" }, "finish_reason": "length" }]
    })
    .to_string();
    let non_stream_ok = json!({
        "choices": [{ "message": { "content": "{\"ok\":true}" }, "finish_reason": "stop" }]
    })
    .to_string();
    let base = serve_sequence(vec![non_stream_stopped, non_stream_ok]);
    let engine = Arc::new(
        Engine::builder()
            .endpoint(EndpointConfig {
                id: "e".into(),
                name: "E".into(),
                api: Api::OpenAiChat,
                base_url: base,
                key_service: None,
                free: true,
                locality_override: None,
                static_models: vec![ModelInfo::unknown("m")],
                dynamic_models: false,
                connect_timeout_ms: 1000,
                max_concurrency: Some(1),
            })
            .slot_wait_timeout(Duration::from_millis(500))
            .build(),
    );

    let e1 = engine.clone();
    let e2 = engine.clone();
    let start = Instant::now();
    let (r1, r2) = tokio::join!(async move { e1.infer(&request(100)).await }, async move {
        e2.infer(&request(100)).await
    });
    let results = [r1, r2];
    assert!(
        results
            .iter()
            .any(|r| matches!(r, Err(Error::Stopped { .. }))),
        "{results:?}"
    );
    assert!(
        results
            .iter()
            .any(|r| matches!(r, Ok(resp) if resp.json.as_ref().is_some_and(|v| v["ok"] == true))),
        "{results:?}"
    );
    assert_eq!(engine.concurrency().in_flight("e"), 0);
    assert!(start.elapsed() < Duration::from_millis(400));
}
