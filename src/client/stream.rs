use futures_util::StreamExt;
use serde_json::Value;

use super::http::{too_large, MAX_ANSWER_BYTES};
use super::shape::Shape;
use super::types::{StopHandle, StreamChunk, Usage, WireOutcome};
use super::wire::{stream_failure, Wire};
use crate::discovery::EndpointConfig;
use crate::error::Error;

/// What a stream has given so far.
pub(super) struct Partial {
    pub(super) text: String,
    pub(super) usage: Usage,
    pub(super) stop_reason: String,
    pub(super) answered_by: Option<String>,
    /// True once the endpoint has said why it stopped.
    pub(super) ended: bool,
}

impl Partial {
    pub(super) fn new() -> Self {
        Self {
            text: String::new(),
            usage: Usage::default(),
            stop_reason: "stop".to_string(),
            answered_by: None,
            ended: false,
        }
    }

    /// The answer of one model, as far as it came.
    pub(super) fn into_outcome(self) -> WireOutcome {
        WireOutcome {
            text: self.text,
            usage: self.usage,
            stop_reason: self.stop_reason,
            detail: String::new(),
            answered_by: self.answered_by,
            attempts: Vec::new(),
        }
    }
}

/// Passes the parts of an answer on to the caller, and keeps count of them.
pub(super) struct Said<'a, 'cb> {
    /// The length of all text and thinking so far.
    told: usize,
    /// True once the caller has a part of the answer.
    heard: bool,
    on_chunk: Option<&'a mut (dyn FnMut(StreamChunk) + Send + 'cb)>,
}

impl<'a, 'cb> Said<'a, 'cb> {
    pub(super) fn new(on_chunk: Option<&'a mut (dyn FnMut(StreamChunk) + Send + 'cb)>) -> Self {
        Self {
            told: 0,
            heard: false,
            on_chunk,
        }
    }

    pub(super) fn say(&mut self, chunk: StreamChunk) {
        let (StreamChunk::Text(part) | StreamChunk::Reasoning(part)) = &chunk;
        self.told += part.len();
        self.heard = true;
        if let Some(cb) = self.on_chunk.as_deref_mut() {
            cb(chunk);
        }
    }
}

/// What follows an event of a stream.
pub(super) enum Next {
    More,
    /// The answer is whole, and is returned as it stands.
    Answered,
    /// The protocol's last event came: nothing more is read.
    Closed,
}

/// Reads the events of one stream, each in the form of its protocol.
pub(super) trait Events: Send {
    fn event(&mut self, event: &Value, so_far: &mut Partial, said: &mut Said<'_, '_>) -> Next;

    /// The outcome of a stream that closed.
    fn finish(self: Box<Self>, so_far: Partial) -> WireOutcome {
        so_far.into_outcome()
    }
}

/// Reads a stream of server-sent events. It knows the lines, the stop of the caller and the
/// limit of the size; what an event means is left to the protocol.
pub(super) async fn read_stream<'cb>(
    endpoint: &EndpointConfig,
    wire: &dyn Wire,
    resp: reqwest::Response,
    shape: Shape,
    stop: &StopHandle,
    on_chunk: Option<&mut (dyn FnMut(StreamChunk) + Send + 'cb)>,
) -> Result<WireOutcome, Error> {
    let mut stream = resp.bytes_stream();
    // Bytes, not text: a character may arrive in two chunks.
    let mut buf: Vec<u8> = Vec::new();
    // How much of it is known to hold no end of a line.
    let mut searched = 0;
    let mut so_far = Partial::new();
    let mut said = Said::new(on_chunk);
    let mut events = wire.events(shape);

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
                said.heard,
                so_far.usage,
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
                return Ok(so_far.into_outcome());
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(message) = stream_failure(&v, data) {
                // The event of the failure may hold the count.
                wire.read_usage(&mut so_far.usage, wire.failure_usage(&v));
                return Err(Error::Stopped {
                    endpoint: endpoint.id.clone(),
                    reason: "failed".into(),
                    message,
                    usage: so_far.usage,
                });
            }
            match events.event(&v, &mut so_far, &mut said) {
                Next::More => {}
                Next::Answered => return Ok(so_far.into_outcome()),
                Next::Closed => break 'read,
            }
        }
        searched = buf.len();
        if buf.len().max(said.told) > MAX_ANSWER_BYTES {
            return Err(broken(too_large(&endpoint.id), said.heard, so_far.usage));
        }
    }

    if !so_far.ended && wire.stream_always_ends() {
        return Err(Error::Stopped {
            endpoint: endpoint.id.clone(),
            reason: "unfinished".into(),
            message: "the stream closed before the answer ended".into(),
            usage: so_far.usage,
        });
    }
    Ok(events.finish(so_far))
}
