use serde_json::Value;

use super::types::{InferenceResponse, WireOutcome};
use crate::error::Error;
use crate::quirks::extract_json;

/// True when an answer did not come to its own end, so structured output cannot be trusted.
fn stopped_early(reason: &str) -> bool {
    matches!(
        reason,
        "length"
            | "max_tokens"
            | "max_output_tokens"
            | "model_context_window_exceeded"
            | "incomplete"
            | "refusal"
            | "content_filter"
            | "failed"
            | "cancelled"
            | "schema_enforcement_failed"
    )
}

pub(crate) fn finalize_response(
    outcome: WireOutcome,
    json_schema: Option<&Value>,
    endpoint_id: String,
    model_id: String,
    was_free: bool,
    cost_microdollars: Option<u64>,
    decision_reason: String,
) -> Result<InferenceResponse, Error> {
    let parsed_json = if json_schema.is_some() {
        // Say why there is no whole object, not only that there is none.
        if stopped_early(&outcome.stop_reason) {
            return Err(Error::Stopped {
                endpoint: endpoint_id,
                reason: outcome.stop_reason,
                message: outcome.detail,
                usage: outcome.usage,
            });
        }
        Some(extract_json(&outcome.text)?)
    } else {
        None
    };
    Ok(InferenceResponse {
        text: outcome.text,
        json: parsed_json,
        usage: outcome.usage,
        cost_microdollars,
        endpoint_id,
        model_id,
        answered_by: outcome.answered_by,
        was_free,
        stop_reason: outcome.stop_reason,
        decision_reason,
    })
}
