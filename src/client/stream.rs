//! The reading of a stream of server-sent events: its lines, the caller who may stop it, and
//! its size. What an event means is left to the adapter of the protocol.

use futures_util::StreamExt;
use serde_json::Value;

use crate::discovery::EndpointConfig;
use crate::error::Error;

use super::http::{too_large, MAX_ANSWER_BYTES};
use super::shape::Shape;
use super::types::{StopHandle, StreamChunk, Usage, WireOutcome};
use super::wire::{Answer, Step, Wire};

pub(super) async fn read_stream<'cb>(
    wire: &dyn Wire,
    endpoint: &EndpointConfig,
    resp: reqwest::Response,
    shape: Shape,
    stop: &StopHandle,
    on_chunk: Option<&mut (dyn FnMut(StreamChunk) + Send + 'cb)>,
) -> Result<WireOutcome, Error> {
    let mut events = wire.stream(shape);
    let mut answer = Answer::new(on_chunk);
    let mut stream = resp.bytes_stream();
    // Bytes, not text: a character may arrive in two chunks.
    let mut buf: Vec<u8> = Vec::new();
    // How much of it is known to hold no end of a line.
    let mut searched = 0;

    'read: loop {
        let next = tokio::select! {
            _ = stop.cancelled() => return Err(Error::Cancelled),
            item = stream.next() => item,
        };
        let Some(chunk_res) = next else {
            break;
        };
        let broken = |e: Error, heard: bool, usage: Usage| {
            if !heard {
                return e;
            }
            // No other model may begin a new answer, and what was counted so far is kept.
            Error::Stopped {
                endpoint: endpoint.id.clone(),
                reason: "unfinished".into(),
                message: e.to_string(),
                usage,
            }
        };
        let bytes = chunk_res.map_err(|e| {
            broken(
                Error::network(&endpoint.id, "", e),
                answer.heard,
                answer.usage,
            )
        })?;
        buf.extend_from_slice(&bytes);

        while let Some(found) = buf[searched..].iter().position(|b| *b == b'\n') {
            let pos = searched + found;
            let line = String::from_utf8_lossy(&buf[..pos])
                .trim_end_matches('\r')
                .to_string();
            buf.drain(..=pos);
            searched = 0;
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                return Ok(answer.outcome(Vec::new()));
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            match events.event(data, &v, &mut answer) {
                Step::More => {}
                Step::Done => return Ok(answer.outcome(Vec::new())),
                Step::Close => break 'read,
                Step::Failed(message) => {
                    return Err(Error::Stopped {
                        endpoint: endpoint.id.clone(),
                        reason: "failed".into(),
                        message,
                        usage: answer.usage,
                    });
                }
            }
        }
        searched = buf.len();
        if buf.len().max(answer.told) > MAX_ANSWER_BYTES {
            return Err(broken(too_large(&endpoint.id), answer.heard, answer.usage));
        }
    }

    // A protocol that always says why an answer ended has given only a part without it.
    if !answer.ended && !events.may_close_unsaid() {
        return Err(Error::Stopped {
            endpoint: endpoint.id.clone(),
            reason: "unfinished".into(),
            message: "the stream closed before the answer ended".into(),
            usage: answer.usage,
        });
    }
    Ok(events.finish(answer))
}
