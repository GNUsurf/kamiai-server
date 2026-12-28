//! What a server answers is read whole: where it is asked, and what a cut-off answer cost.

use kamiai::Api;
use serde_json::json;

use crate::common::events;
use crate::common::server_replies::{count, endpoint, engine, http, run, serve, used};

#[tokio::test]
async fn a_base_url_is_used_as_it_was_given_when_the_caller_says_so() {
    for stream in [false, true] {
        let (base, seen) = serve(|_| http(500, "", ""));
        let e = engine(
            endpoint(Api::OpenAiResponses, base + "/v4", false),
            Some(true),
        );
        run(&e, false, stream).await.1.expect_err("refused");
        assert_eq!(seen.lock().expect("lock")[0], "POST /v4/responses");
    }
}

#[tokio::test]
async fn a_stopped_answer_keeps_its_count() {
    let own_usage = json!({
        "input_tokens": 9, "output_tokens": 5120, "output_tokens_details": { "reasoning_tokens": 4096 }
    });
    let cut = json!({ "status": "incomplete", "incomplete_details": { "reason": "max_output_tokens" }, "usage": own_usage });
    let all = count(9, 5120, Some(4096));

    // Cut off by the limit.
    let streamed = events(&[json!({ "type": "response.incomplete", "response": cut })]);
    assert_eq!(
        used(Api::OpenAiResponses, false, http(200, "", &cut.to_string())).await,
        ("max_output_tokens".into(), all)
    );
    assert_eq!(
        used(Api::OpenAiResponses, true, http(200, "", &streamed)).await,
        ("max_output_tokens".into(), all)
    );

    // Failed after the service had begun to count.
    let failure =
        json!({ "status": "failed", "error": { "message": "overloaded" }, "usage": own_usage });
    let failed = events(&[json!({ "type": "response.failed", "response": failure })]);
    assert_eq!(
        used(Api::OpenAiResponses, true, http(200, "", &failed)).await,
        ("failed".into(), all)
    );
}
