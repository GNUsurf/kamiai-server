//! The HTTP client and the reading of whole bodies, each up to a size.

use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::error::{Error, NetworkKind, NotResolved};

/// How much of a server's error text is kept. What tells one error from another can come late.
pub(super) const MAX_ERROR_CHARS: usize = 4000;

/// The most that is read of an error, so that a server cannot fill the memory.
const MAX_ERROR_BYTES: usize = 1024 * 1024;

/// The same for an answer, a list of models and the text of a stream. No real one comes near it.
pub(super) const MAX_ANSWER_BYTES: usize = 32 * 1024 * 1024;

/// Builds a shared `reqwest::Client` that never follows redirects so credentials cannot leak across hosts.
/// It uses the proxy that the environment names (`HTTP_PROXY` and the like), for every address: for
/// a server on this machine or a private network, use [`build_direct_http_client`].
pub fn build_http_client(timeout: Duration) -> reqwest::Client {
    http_client(timeout).build().expect("build HTTP client")
}

/// The same, but it never goes through a proxy, which would get to see the prompt and the key.
pub fn build_direct_http_client(timeout: Duration) -> reqwest::Client {
    http_client(timeout)
        .no_proxy()
        .build()
        .expect("build HTTP client")
}

fn http_client(timeout: Duration) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(Arc::new(SystemNames))
}

/// Reads a body up to `most` bytes. False when there was more.
async fn read_up_to(
    resp: &mut reqwest::Response,
    body: &mut Vec<u8>,
    most: usize,
) -> Result<bool, reqwest::Error> {
    while let Some(part) = resp.chunk().await? {
        let room = most - body.len();
        if part.len() > room {
            body.extend_from_slice(&part[..room]);
            return Ok(false);
        }
        body.extend_from_slice(&part);
    }
    Ok(true)
}

/// What a server says beside an error: its beginning, or as much as came.
pub(crate) async fn read_error(mut resp: reqwest::Response) -> String {
    let mut body = Vec::new();
    let _ = read_up_to(&mut resp, &mut body, MAX_ERROR_BYTES).await;
    String::from_utf8_lossy(&body).into_owned()
}

/// A whole body, unless it is too large.
pub(crate) async fn read_body(
    endpoint: &str,
    during: &str,
    mut resp: reqwest::Response,
) -> Result<Vec<u8>, Error> {
    let mut body = Vec::new();
    match read_up_to(&mut resp, &mut body, MAX_ANSWER_BYTES).await {
        Ok(true) => Ok(body),
        Ok(false) => Err(too_large(endpoint)),
        Err(e) => Err(Error::network(endpoint, during, e)),
    }
}

/// A whole body as JSON.
pub(crate) async fn read_json(
    endpoint: &str,
    during: &str,
    resp: reqwest::Response,
) -> Result<Value, Error> {
    let body = read_body(endpoint, during, resp).await?;
    serde_json::from_slice(&body).map_err(|e| Error::Network {
        endpoint: endpoint.to_string(),
        message: format!("{during}{e}"),
        kind: NetworkKind::Other,
    })
}

pub(super) fn too_large(endpoint: &str) -> Error {
    Error::Network {
        endpoint: endpoint.to_string(),
        message: format!("the answer is larger than {} MiB", MAX_ANSWER_BYTES >> 20),
        kind: NetworkKind::Other,
    }
}

/// The system's own name lookup, with a failure that can be told from others by its type.
struct SystemNames;

impl reqwest::dns::Resolve for SystemNames {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            // The client puts the port in.
            match tokio::net::lookup_host((name.as_str(), 0)).await {
                Ok(found) => {
                    Ok(Box::new(found.collect::<Vec<_>>().into_iter()) as reqwest::dns::Addrs)
                }
                Err(e) => Err(NotResolved(e).into()),
            }
        })
    }
}

pub(super) fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}
