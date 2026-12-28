//! One call to an HTTP endpoint: the request, asked again with less when the server refuses a
//! part of it, and the answer made ready for the caller.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::discovery::EndpointConfig;
use crate::error::Error;
use crate::quirks::extract_json;
use crate::secret::Secret;

use super::http::{read_error, read_json, truncate, MAX_ERROR_CHARS};
use super::shape::{Shape, THINKING_SWITCH};
use super::stream::read_stream;
use super::types::{CallRules, InferenceRequest, InferenceResponse, StreamChunk, WireOutcome};
use super::wire::{wire_for, RequestParts};

/// Executes a request against an HTTP endpoint. A server that refuses the request is asked again
/// with less: without the count of streamed tokens, with the schema in the prompt, without the
/// effort, without the refusal fallback, or with a smaller `max_tokens`. Each step is taken at
/// most once. A server that does not say what it refused loses every optional part at once, so
/// it gets at most two requests. One that names one part after the other gets at most six: the
/// first, one for each of the four optional parts that a chat endpoint can have in a stream (the
/// count, the schema, the switch for thinking and the effort), and one for a smaller
/// `max_tokens`. The other APIs have at most three such parts, so five.
pub(crate) async fn call_endpoint<'cb>(
    http: &reqwest::Client,
    endpoint: &EndpointConfig,
    key: Option<&Secret>,
    model_id: &str,
    req: &InferenceRequest,
    rules: CallRules,
    mut on_chunk: Option<&mut (dyn FnMut(StreamChunk) + Send + 'cb)>,
) -> Result<WireOutcome, Error> {
    let wire = wire_for(endpoint.api);
    let stream = on_chunk.is_some();
    let effort = wire.effort_fields(endpoint, model_id, req.job.effort);
    let mut shape = Shape {
        max_tokens: req.max_tokens,
        strict_schema: req.json_schema.is_some(),
        stream,
        stream_usage: stream && wire.counts_a_stream_when_asked(),
        thinking_switch: effort.iter().any(|(name, _)| *name == THINKING_SWITCH),
        effort: effort.iter().any(|(name, _)| *name != THINKING_SWITCH),
        refusal_fallback: rules.refusal_fallback && wire.has_refusal_fallback(),
    };
    let mut shrunk = false;

    loop {
        req.stop.check()?;
        let parts = RequestParts::new(wire, endpoint, model_id, req, shape, rules.exact_base);
        let (url, body) = wire.request(&parts);
        let mut rb = http.post(&url).json(&body);
        if let Some(secret) = key {
            rb = wire.authorize(rb, secret);
        }
        rb = wire.headers(rb, shape);

        let resp = tokio::select! {
            _ = req.stop.cancelled() => return Err(Error::Cancelled),
            res = rb.send() => res.map_err(|e| Error::network(&endpoint.id, "", e))?,
        };

        let status = resp.status();
        if status.is_success() {
            if stream {
                return read_stream(
                    wire,
                    endpoint,
                    resp,
                    shape,
                    &req.stop,
                    on_chunk.as_deref_mut(),
                )
                .await;
            }
            let payload: Value = tokio::select! {
                _ = req.stop.cancelled() => return Err(Error::Cancelled),
                res = read_json(&endpoint.id, "invalid JSON body: ", resp) => res?,
            };
            return Ok(wire.parse(&payload, shape));
        }

        let retry_after_ms = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| retry_after_ms(s, SystemTime::now()));
        let text = read_error(resp).await;
        let code = status.as_u16();

        if wire.key_refused(code, &text) {
            return Err(Error::Unauthorized {
                endpoint: endpoint.id.clone(),
                message: truncate(&text, MAX_ERROR_CHARS),
            });
        }
        if code == 404 {
            return Err(Error::ModelNotFound {
                endpoint: endpoint.id.clone(),
                model: model_id.to_string(),
                message: truncate(&text, MAX_ERROR_CHARS),
            });
        }
        if code == 429 {
            return Err(Error::RateLimited {
                endpoint: endpoint.id.clone(),
                message: truncate(&text, MAX_ERROR_CHARS),
                retry_after_ms,
            });
        }
        if code == 400 || code == 422 {
            if looks_like_context_error(&text) {
                if !shrunk && shape.max_tokens > 256 {
                    if let Some(fits) = compute_shrunk_max_tokens(&text, shape.max_tokens) {
                        shape.max_tokens = fits;
                        shrunk = true;
                        continue;
                    }
                }
                return Err(Error::ContextTooLarge {
                    endpoint: endpoint.id.clone(),
                    model: model_id.to_string(),
                    message: truncate(&text, MAX_ERROR_CHARS),
                    max_window: parse_context_window(&text),
                });
            }
            if shape.give_up(wire.effort_holder(), &text) {
                continue;
            }
        }
        return Err(Error::Provider {
            endpoint: endpoint.id.clone(),
            status: code,
            message: truncate(&text, MAX_ERROR_CHARS),
        });
    }
}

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

/// A `Retry-After` header as milliseconds from `now`: a count of seconds, or a date in the one
/// format that HTTP still writes (`Wed, 21 Oct 2015 07:28:00 GMT`). A date in the past is no wait.
fn retry_after_ms(value: &str, now: SystemTime) -> Option<u64> {
    let value = value.trim();
    if let Ok(secs) = value.parse::<u64>() {
        return Some(secs.saturating_mul(1000));
    }
    let (_, date) = value.strip_suffix(" GMT")?.split_once(", ")?;
    let mut parts = date.split([' ', ':']);
    let day: u64 = parts.next()?.parse().ok()?;
    let name = parts.next()?;
    let month = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    .iter()
    .position(|m| *m == name)?;
    let mut number = || parts.next()?.parse::<u64>().ok();
    let (year, hour, minute, second) = (number()?, number()?, number()?, number()?);
    if !(1970..=9999).contains(&year)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let leap = |y: u64| y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    let days = (1970..year)
        .map(|y| if leap(y) { 366 } else { 365 })
        .sum::<u64>()
        + [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][month]
        + u64::from(leap(year) && month > 1)
        + day
        - 1;
    let at = Duration::from_secs(((days * 24 + hour) * 60 + minute) * 60 + second);
    let wait = at.saturating_sub(now.duration_since(UNIX_EPOCH).ok()?);
    u64::try_from(wait.as_millis()).ok()
}

fn looks_like_context_error(text: &str) -> bool {
    let lower = text.to_lowercase();
    lower.contains("maximum context length")
        || lower.contains("context length exceeded")
        || lower.contains("prompt is too long")
        || lower.contains("too many tokens")
}

fn parse_context_window(text: &str) -> Option<u64> {
    // Matches patterns like "maximum context length is 8192 tokens".
    let lower = text.to_lowercase();
    for marker in [
        "maximum context length is ",
        "context length is ",
        "context window of ",
    ] {
        if let Some(rest) = lower.split(marker).nth(1) {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u64>() {
                return Some(n);
            }
        }
    }
    None
}

fn compute_shrunk_max_tokens(text: &str, current_max: u32) -> Option<u32> {
    let window = parse_context_window(text)?;
    // Look for "has X tokens" or "your messages resulted in X tokens".
    let lower = text.to_lowercase();
    let input_tokens = ["your messages resulted in ", "request has ", "prompt has "]
        .iter()
        .find_map(|marker| {
            let rest = lower.split(marker).nth(1)?;
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u64>().ok()
        })?;
    if input_tokens + 64 >= window {
        return None;
    }
    let available = (window - input_tokens).saturating_sub(32) as u32;
    if available < current_max && available >= 64 {
        Some(available)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_is_read_from_seconds_and_from_a_date() {
        let at = |secs| UNIX_EPOCH + Duration::from_secs(secs);
        let date = "Wed, 21 Oct 2015 07:28:00 GMT";
        for (value, now, wait) in [
            ("7", 0, Some(7000)),
            (" 30 ", 0, Some(30_000)),
            ("99999999999999999999", 0, None),
            ("18446744073709551615", 0, Some(u64::MAX)),
            (date, 1_445_412_480 - 12, Some(12_000)),
            (date, 1_445_412_480, Some(0)),
            (date, 1_445_412_480 + 5, Some(0)),
            // The last day of a leap year, a leap day and the day after one.
            ("Thu, 31 Dec 2026 23:59:59 GMT", 1_798_761_599, Some(0)),
            (
                "Tue, 29 Feb 2028 00:00:00 GMT",
                1_835_395_200 - 1,
                Some(1000),
            ),
            (
                "Wed, 01 Mar 2028 00:00:00 GMT",
                1_835_395_200,
                Some(86_400_000),
            ),
            ("soon", 0, None),
            ("", 0, None),
            ("Wed, 21 Oct 2015 07:28:00", 0, None),
            ("Wed, 21 Okt 2015 07:28:00 GMT", 0, None),
            ("Wed, 99 Oct 2015 07:28:00 GMT", 0, None),
            ("Wed, 21 Oct 2015 07:28 GMT", 0, None),
        ] {
            assert_eq!(retry_after_ms(value, at(now)), wait, "{value}");
        }
    }
}
