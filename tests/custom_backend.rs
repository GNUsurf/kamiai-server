//! A custom backend answers without a wire protocol, and what it says of itself is kept.

use std::sync::Arc;

use kamiai::client::{BoxFuture, CustomBackend};
use kamiai::{Engine, Error, InferenceRequest, InferenceResponse, ModelInfo, Target, Usage};

struct EchoAnsweredByBackend {
    id: &'static str,
    answered_by: Option<&'static str>,
}

impl CustomBackend for EchoAnsweredByBackend {
    fn id(&self) -> &str {
        self.id
    }
    fn is_free(&self) -> bool {
        true
    }
    fn is_local(&self) -> bool {
        true
    }
    fn models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo::unknown("custom-m")]
    }
    fn infer<'a>(
        &'a self,
        model: &'a str,
        _req: &'a InferenceRequest,
    ) -> BoxFuture<'a, Result<InferenceResponse, Error>> {
        let id = self.id.to_string();
        let model_id = model.to_string();
        let answered_by = self.answered_by.map(str::to_string);
        Box::pin(async move {
            Ok(InferenceResponse {
                text: "ok".into(),
                json: None,
                usage: Usage::default(),
                cost_microdollars: Some(0),
                endpoint_id: id,
                model_id,
                answered_by,
                was_free: true,
                stop_reason: "stop".into(),
                decision_reason: "test".into(),
            })
        })
    }
}

#[tokio::test]
async fn custom_backend_answered_by_defaults_to_none_or_preserves_value() {
    let engine = Engine::builder()
        .custom_backend(Arc::new(EchoAnsweredByBackend {
            id: "c-none",
            answered_by: None,
        }))
        .custom_backend(Arc::new(EchoAnsweredByBackend {
            id: "c-set",
            answered_by: Some("custom-v2"),
        }))
        .build();

    let mut r1 = InferenceRequest::new("hi");
    r1.target = Target::Pinned {
        endpoint: "c-none".into(),
        model: "custom-m".into(),
    };
    assert_eq!(engine.infer(&r1).await.expect("c-none").answered_by, None);

    let mut r2 = InferenceRequest::new("hi");
    r2.target = Target::Pinned {
        endpoint: "c-set".into(),
        model: "custom-m".into(),
    };
    assert_eq!(
        engine
            .infer(&r2)
            .await
            .expect("c-set")
            .answered_by
            .as_deref(),
        Some("custom-v2")
    );
}
