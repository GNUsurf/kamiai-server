//! What a server answers is read whole: where it is asked, and what a cut-off answer cost.

use kamiai::Api;
use serde_json::json;

use crate::common::events;
use crate::common::server_replies::{count, endpoint, engine, http, run, serve, used};

#[tokio::test]
async fn a_base_url_is_used_as_it_was_given_when_the_caller_says_so() {
    for stream in [false, true] {
        let (base, seen) = serve(|_| http(500, "", ""));
        let e = engine(endpoint(Api::Anthropic, base + "/v4", false), Some(true));
        run(&e, false, stream).await.1.expect_err("refused");
        assert_eq!(seen.lock().expect("lock")[0], "POST /v4/messages");
    }
}

#[tokio::test]
async fn a_stopped_answer_keeps_its_count() {
    let begun = [
        json!({ "type": "message_start", "message": { "model": "m", "usage": { "input_tokens": 9, "output_tokens": 1 } } }),
        json!({ "type": "content_block_delta", "delta": { "text": "{" } }),
    ];

    // Cut off by the limit.
    let whole = json!({ "content": [], "stop_reason": "max_tokens", "usage": { "input_tokens": 9, "output_tokens": 70 } });
    assert_eq!(
        used(Api::Anthropic, false, http(200, "", &whole.to_string())).await,
        ("max_tokens".into(), count(9, 70, None))
    );

    // Failed, closed too soon, and broken off, each after the service had begun to count.
    let failed = events(&begun)
        + &events(&[json!({ "type": "error", "error": { "message": "overloaded" } })]);
    assert_eq!(
        used(Api::Anthropic, true, http(200, "", &failed)).await,
        ("failed".into(), count(9, 1, None))
    );
    let closed = events(&begun);
    assert_eq!(
        used(Api::Anthropic, true, http(200, "", &closed)).await,
        ("unfinished".into(), count(9, 1, None))
    );
    let broken = format!("HTTP/1.1 200 OK\r\ncontent-length: 9000\r\n\r\n{closed}");
    assert_eq!(
        used(Api::Anthropic, true, broken).await,
        ("unfinished".into(), count(9, 1, None))
    );
}
