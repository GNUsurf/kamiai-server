//! The types that every part of the client shares: what a caller asks, what comes back, and what
//! one attempt on the wire gives the engine.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::Notify;

use crate::error::Error;
use crate::policy::{JobSpec, Policy, Target};
use crate::provider::ModelInfo;
use crate::secret::{AsyncSecretStore, SecretStore, SyncSecretStore};

/// Answer limit of a new [`InferenceRequest`].
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Conversation role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// Base64-encoded image attachment whose `Debug` output never prints raw image bytes.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Picture {
    pub media_type: String,
    pub data: String,
}

impl std::fmt::Debug for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Picture")
            .field("media_type", &self.media_type)
            .field("bytes", &self.data.len())
            .finish()
    }
}

/// One message turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pictures: Vec<Picture>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            text: text.into(),
            pictures: Vec::new(),
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            text: text.into(),
            pictures: Vec::new(),
        }
    }
}

/// Cancellation handle safe to share across threads and async tasks.
#[derive(Debug, Default, Clone)]
pub struct StopHandle {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl StopHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn stop(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_stopped(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn check(&self) -> Result<(), Error> {
        if self.is_stopped() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    pub async fn cancelled(&self) {
        loop {
            if self.is_stopped() {
                return;
            }
            let notified = self.notify.notified();
            if self.is_stopped() {
                return;
            }
            notified.await;
        }
    }
}

#[derive(Clone)]
pub(crate) struct SecretOverride(pub(crate) Arc<dyn AsyncSecretStore>);

impl std::fmt::Debug for SecretOverride {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("<secret-store>")
    }
}

/// Top-level inference request passed to `Engine::infer` / `Engine::infer_stream`.
#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub system: String,
    pub messages: Vec<Message>,
    /// The most tokens to answer with. `0` leaves the limit out, for endpoints that do not
    /// accept one. Anthropic requires a limit, so there `0` means [`DEFAULT_MAX_TOKENS`].
    pub max_tokens: u32,
    pub json_schema: Option<Value>,
    pub job: JobSpec,
    pub policy: Policy,
    pub target: Target,
    /// Set to true when retrying after the user approves `Error::ConsentRequired`. It holds for this
    /// request whichever paid endpoint answers: when the quoted one fails, another may be asked,
    /// at its own price. Set [`InferenceRequest::target`] to allow only one.
    pub consent_granted: bool,
    /// Anthropic only: when the model declines, the service may have another model answer in the
    /// same call. Turn it on for models that support it. `InferenceResponse::answered_by` says
    /// who answered. Each model is paid at its own price, which is read from the
    /// `static_models` of the endpoint.
    ///
    /// Not sent to a paid endpoint within a budget, be it the engine's or
    /// `SpendPolicy::Budgeted`, under `SpendPolicy::FreeOnly`, or before a consent that the policy
    /// asks for: the service picks the other model, so its price cannot be known beforehand. The
    /// request itself still goes. An endpoint counts as free by its own `free`, not by the price
    /// of the model that was asked.
    pub refusal_fallback: bool,
    pub stop: StopHandle,
    pub(crate) secrets: Option<SecretOverride>,
}

impl InferenceRequest {
    pub fn new(user_text: impl Into<String>) -> Self {
        Self {
            system: String::new(),
            messages: vec![Message::user(user_text)],
            max_tokens: DEFAULT_MAX_TOKENS,
            json_schema: None,
            job: JobSpec::default(),
            policy: Policy::default(),
            target: Target::Auto,
            consent_granted: false,
            refusal_fallback: false,
            stop: StopHandle::new(),
            secrets: None,
        }
    }

    /// Overrides the engine's credential store for this single request (for example per-tenant
    /// or per-user BYOK credentials).
    pub fn with_secrets(mut self, secrets: Arc<dyn SecretStore>) -> Self {
        self.set_secrets(secrets);
        self
    }

    /// Overrides the engine's credential store for this single request using an
    /// [`AsyncSecretStore`].
    pub fn with_async_secrets(mut self, secrets: Arc<dyn AsyncSecretStore>) -> Self {
        self.set_async_secrets(secrets);
        self
    }

    /// Sets a synchronous per-request credential store override.
    pub fn set_secrets(&mut self, secrets: Arc<dyn SecretStore>) {
        self.secrets = Some(SecretOverride(SyncSecretStore::arc(secrets)));
    }

    /// Sets an async per-request credential store override.
    pub fn set_async_secrets(&mut self, secrets: Arc<dyn AsyncSecretStore>) {
        self.secrets = Some(SecretOverride(secrets));
    }

    pub(crate) fn secrets_ref(&self) -> Option<&dyn AsyncSecretStore> {
        self.secrets.as_ref().map(|s| s.0.as_ref())
    }
}

/// Token usage returned by an inference call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_tokens: u64,
    pub reasoning_tokens: Option<u32>,
}

/// Final inference response returned by `Engine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub text: String,
    pub json: Option<Value>,
    pub usage: Usage,
    /// Cost from the tokens in `usage`, or the estimate when the service counted none.
    /// `None` when the price of the model is unknown.
    pub cost_microdollars: Option<u64>,
    pub endpoint_id: String,
    pub model_id: String,
    /// Model identifier reported by the service in the response, if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answered_by: Option<String>,
    pub was_free: bool,
    pub stop_reason: String,
    pub decision_reason: String,
}

/// Streamed delta emitted during `infer_stream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamChunk {
    Text(String),
    Reasoning(String),
}

/// Boxed future helper for object-safe `CustomBackend`.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Extension hook for non-HTTP backends (on-device OS models, CLI wrappers, test doubles).
pub trait CustomBackend: Send + Sync {
    fn id(&self) -> &str;
    fn is_free(&self) -> bool;
    fn is_local(&self) -> bool;
    fn models(&self) -> Vec<ModelInfo>;
    /// Optional concurrency cap for this backend (`None` means unbounded unless overridden).
    fn max_concurrency(&self) -> Option<usize> {
        None
    }
    fn infer<'a>(
        &'a self,
        model: &'a str,
        req: &'a InferenceRequest,
    ) -> BoxFuture<'a, Result<InferenceResponse, Error>>;
    /// Optional streaming hook; default calls `infer` and emits the full text as one chunk.
    fn infer_stream<'a>(
        &'a self,
        model: &'a str,
        req: &'a InferenceRequest,
        on_chunk: &'a mut (dyn FnMut(StreamChunk) + Send),
    ) -> BoxFuture<'a, Result<InferenceResponse, Error>> {
        let model = model.to_string();
        Box::pin(async move {
            let resp = self.infer(&model, req).await?;
            if !resp.text.is_empty() {
                on_chunk(StreamChunk::Text(resp.text.clone()));
            }
            Ok(resp)
        })
    }
}

/// Result of a single wire attempt before routing/fallback.
pub(crate) struct WireOutcome {
    pub text: String,
    pub usage: Usage,
    pub stop_reason: String,
    /// What the endpoint said about a stop that was not a normal end.
    pub detail: String,
    /// Model identifier reported by the service in the response, if present.
    pub answered_by: Option<String>,
    /// Every model that worked on the answer, when the request let another one take over.
    /// `usage` is then the sum of them.
    pub attempts: Vec<Attempt>,
}

/// What one model did for an answer. The model is empty when the service did not name it.
pub(crate) struct Attempt {
    pub model: String,
    pub usage: Usage,
}

/// What the engine decides about a call, beside the request itself.
#[derive(Clone, Copy)]
pub(crate) struct CallRules {
    /// Use the base URL as it was given, without adding `/v1`.
    pub exact_base: bool,
    /// Let another model answer what this one declines.
    pub refusal_fallback: bool,
}
