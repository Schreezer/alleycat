//! Hermes gateway API client.
//!
//! HTTP client for the Hermes gateway REST API:
//!   - `GET  /v1/capabilities` — authenticated contract negotiation
//!   - `POST /v1/runs` — start a new run
//!   - `GET  /v1/runs/{run_id}` — reconcile authoritative run status
//!   - `GET  /v1/runs/{run_id}/events` — stream SSE events
//!   - `POST /v1/runs/{run_id}/approval` — resolve a tool approval
//!   - `POST /v1/runs/{run_id}/stop` — interrupt a running turn
//!   - `POST /api/sessions/{session_id}/fork` — create an isolated fork

use directories::BaseDirs;
use futures::StreamExt;
use reqwest::{Client, Response, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::Duration;
use thiserror::Error;

/// Default Hermes gateway address (loopback only).
pub const DEFAULT_API_BASE: &str = "http://127.0.0.1:8642";

/// Environment variable checked for the API key.
/// The key is used server-side only and MUST NOT be sent to mobile clients.
pub const DEFAULT_API_KEY_ENV: &str = "HERMES_API_KEY";

pub fn discover_api_key() -> Option<String> {
    for name in [DEFAULT_API_KEY_ENV, "API_SERVER_KEY"] {
        if let Ok(key) = std::env::var(name)
            && !key.trim().is_empty()
        {
            return Some(key);
        }
    }
    let hermes_home = std::env::var_os("HERMES_HOME")
        .map(PathBuf::from)
        .or_else(|| BaseDirs::new().map(|dirs| dirs.home_dir().join(".hermes")))?;
    let contents = std::fs::read_to_string(hermes_home.join(".env")).ok()?;
    contents.lines().find_map(|line| {
        let line = line.trim().strip_prefix("export ").unwrap_or(line.trim());
        let (key, value) = line.split_once('=')?;
        if key.trim() != "API_SERVER_KEY" {
            return None;
        }
        let value = value.trim();
        let unquoted = value
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .or_else(|| {
                value
                    .strip_prefix('\'')
                    .and_then(|value| value.strip_suffix('\''))
            })
            .unwrap_or(value)
            .trim();
        (!unquoted.is_empty()).then(|| unquoted.to_string())
    })
}

pub fn capabilities_support_runs(value: &Value) -> bool {
    let features = value.get("features");
    [
        "run_submission",
        "run_status",
        "run_events_sse",
        "run_stop",
        "run_approval_response",
        "session_fork",
    ]
    .iter()
    .all(|feature| {
        features
            .and_then(|features| features.get(*feature))
            .and_then(Value::as_bool)
            == Some(true)
    })
}

pub async fn authenticated_api_available(api_base: &str) -> bool {
    let Some(key) = discover_api_key() else {
        return false;
    };
    // Agent enumeration is a user-facing handshake. Bound discovery tightly;
    // full turn requests retain the normal request timeout and return their
    // structured error instead of making pairing appear hung.
    tokio::time::timeout(
        Duration::from_secs(2),
        HermesApiClient::new(api_base, Some(key)).capabilities(),
    )
    .await
    .is_ok_and(|result| result.is_ok_and(|capabilities| capabilities_support_runs(&capabilities)))
}

const MAX_ERROR_BODY_BYTES: usize = 16 * 1024;

#[derive(Debug, Error)]
pub enum HermesApiError {
    #[error("{operation} transport error: {source}")]
    Transport {
        operation: &'static str,
        #[source]
        source: reqwest::Error,
    },
    #[error("{operation} returned HTTP {status}: {message}")]
    Http {
        operation: &'static str,
        status: StatusCode,
        code: Option<String>,
        message: String,
        retry_after: Option<String>,
    },
    #[error("{operation} returned malformed JSON: {source}")]
    Decode {
        operation: &'static str,
        #[source]
        source: reqwest::Error,
    },
}

impl HermesApiError {
    pub fn status(&self) -> Option<StatusCode> {
        match self {
            Self::Http { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub fn code(&self) -> Option<&str> {
        match self {
            Self::Http { code, .. } => code.as_deref(),
            _ => None,
        }
    }

    pub fn retry_after(&self) -> Option<&str> {
        match self {
            Self::Http { retry_after, .. } => retry_after.as_deref(),
            _ => None,
        }
    }
}

/// Request body for `POST /v1/runs`.
#[derive(Debug, Serialize)]
pub struct CreateRunRequest {
    /// The prompt or message to send (stock Hermes API field).
    pub input: String,
    /// Optional session ID for thread continuity.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Optional model override.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Prior user/assistant messages for multi-turn continuity.
    ///
    /// Stock Hermes accepts this field and gives it precedence over
    /// `previous_response_id`. Supplying it keeps continuity correct on
    /// versions whose Runs API correlates `session_id` but does not reload the
    /// session transcript automatically.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub conversation_history: Vec<CreateRunMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CreateRunMessage {
    pub role: String,
    pub content: String,
}

/// Response from `POST /v1/runs`.
#[derive(Debug, Deserialize)]
pub struct CreateRunResponse {
    #[serde(alias = "runId")]
    pub run_id: String,
    #[serde(default, alias = "sessionId")]
    pub session_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunStatusResponse {
    pub status: String,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub error: Option<Value>,
}

impl RunStatusResponse {
    pub fn is_terminal(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }

    pub fn error_message(&self) -> Option<String> {
        match self.error.as_ref()? {
            Value::String(message) => Some(message.clone()),
            Value::Object(object) => object
                .get("message")
                .or_else(|| object.get("error"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            _ => None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ForkSessionEnvelope {
    session: ForkSession,
}

#[derive(Debug, Deserialize)]
struct ForkSession {
    id: String,
}

/// A single Hermes SSE frame parsed from `event:` + `data:` lines.
#[derive(Debug, Clone, PartialEq)]
pub struct HermesEvent {
    pub event: String,
    pub data: Value,
}

impl HermesEvent {
    pub fn message_delta(&self) -> Option<String> {
        if self.event != "message.delta" {
            return None;
        }
        self.data
            .get("delta")
            .or_else(|| self.data.get("text"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
    }

    pub fn is_terminal_success(&self) -> bool {
        self.event == "run.completed"
    }

    pub fn is_cancelled(&self) -> bool {
        self.event == "run.cancelled"
    }

    pub fn terminal_error(&self) -> Option<String> {
        match self.event.as_str() {
            "run.failed" | "run.cancelled" => Some(
                self.data
                    .get("message")
                    .or_else(|| self.data.get("error"))
                    .and_then(Value::as_str)
                    .unwrap_or(self.event.as_str())
                    .to_string(),
            ),
            _ => None,
        }
    }
}

/// Hermes API client — talks to the gateway REST + SSE endpoints.
pub struct HermesApiClient {
    request_client: Client,
    stream_client: Client,
    base_url: String,
    api_key: Option<String>,
}

impl HermesApiClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Self {
        let request_client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .build()
            .expect("reqwest client should build");
        // Hermes runs are intentionally long-lived and send SSE keepalives.
        // A total request timeout would abort healthy tool-using turns.
        let stream_client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .expect("reqwest streaming client should build");
        Self {
            request_client,
            stream_client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
        }
    }

    fn authenticate(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.api_key.as_ref() {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn checked(
        &self,
        response: Result<Response, reqwest::Error>,
        operation: &'static str,
    ) -> Result<Response, HermesApiError> {
        let response =
            response.map_err(|source| HermesApiError::Transport { operation, source })?;
        if response.status().is_success() {
            return Ok(response);
        }
        let status = response.status();
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(ToOwned::to_owned);
        let mut body = Vec::with_capacity(MAX_ERROR_BODY_BYTES.min(4096));
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|source| HermesApiError::Transport { operation, source })?;
            let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(body.len());
            body.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
            if body.len() == MAX_ERROR_BODY_BYTES {
                break;
            }
        }
        let parsed = serde_json::from_slice::<Value>(&body).ok();
        let error = parsed.as_ref().and_then(|value| value.get("error"));
        let message = error
            .and_then(|value| value.get("message"))
            .or_else(|| parsed.as_ref().and_then(|value| value.get("message")))
            .and_then(Value::as_str)
            .unwrap_or_else(|| status.canonical_reason().unwrap_or("Hermes API error"))
            .to_string();
        let code = error
            .and_then(|value| value.get("code"))
            .or_else(|| parsed.as_ref().and_then(|value| value.get("code")))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        Err(HermesApiError::Http {
            operation,
            status,
            code,
            message,
            retry_after,
        })
    }

    async fn decode<T: for<'de> Deserialize<'de>>(
        &self,
        response: Response,
        operation: &'static str,
    ) -> Result<T, HermesApiError> {
        response
            .json()
            .await
            .map_err(|source| HermesApiError::Decode { operation, source })
    }

    /// Authenticated capability negotiation. Public `/health` is liveness
    /// only and must never be used to select an API that may reject turns.
    pub async fn capabilities(&self) -> Result<Value, HermesApiError> {
        let request = self.authenticate(
            self.request_client
                .get(format!("{}/v1/capabilities", self.base_url)),
        );
        let response = self
            .checked(request.send().await, "GET /v1/capabilities")
            .await?;
        self.decode(response, "GET /v1/capabilities").await
    }

    /// Start a new run (turn) on the Hermes gateway.
    pub async fn create_run(
        &self,
        req: CreateRunRequest,
    ) -> Result<CreateRunResponse, HermesApiError> {
        let url = format!("{}/v1/runs", self.base_url);
        let request = self.authenticate(self.request_client.post(url)).json(&req);
        let response = self.checked(request.send().await, "POST /v1/runs").await?;
        self.decode(response, "POST /v1/runs").await
    }

    /// Return a streaming `reqwest::Response` for `/v1/runs/{run_id}/events`.
    /// The caller is responsible for parsing the SSE stream.
    pub async fn events_stream(&self, run_id: &str) -> Result<Response, HermesApiError> {
        let url = format!("{}/v1/runs/{}/events", self.base_url, run_id);
        let request = self.authenticate(self.stream_client.get(url));
        self.checked(request.send().await, "GET /v1/runs/{id}/events")
            .await
    }

    pub async fn run_status(&self, run_id: &str) -> Result<RunStatusResponse, HermesApiError> {
        let url = format!("{}/v1/runs/{}", self.base_url, run_id);
        let request = self.authenticate(self.request_client.get(url));
        let response = self
            .checked(request.send().await, "GET /v1/runs/{id}")
            .await?;
        self.decode(response, "GET /v1/runs/{id}").await
    }

    /// Interrupt a running turn.
    pub async fn stop_run(&self, run_id: &str) -> Result<(), HermesApiError> {
        let url = format!("{}/v1/runs/{}/stop", self.base_url, run_id);
        let request = self.authenticate(self.request_client.post(url));
        self.checked(request.send().await, "POST /v1/runs/{id}/stop")
            .await?;
        Ok(())
    }

    /// Resolve a pending tool approval for a running turn.
    pub async fn resolve_approval(&self, run_id: &str, choice: &str) -> Result<(), HermesApiError> {
        let url = format!("{}/v1/runs/{}/approval", self.base_url, run_id);
        let request = self
            .authenticate(self.request_client.post(url))
            .json(&serde_json::json!({ "choice": choice }));
        self.checked(request.send().await, "POST /v1/runs/{id}/approval")
            .await?;
        Ok(())
    }

    pub async fn fork_session(
        &self,
        source_session_id: &str,
        new_session_id: &str,
        title: Option<&str>,
    ) -> Result<String, HermesApiError> {
        let url = format!("{}/api/sessions/{}/fork", self.base_url, source_session_id);
        let mut body = serde_json::json!({ "id": new_session_id });
        if let Some(title) = title {
            body["title"] = Value::String(title.to_string());
        }
        let request = self.authenticate(self.request_client.post(url)).json(&body);
        let response = self
            .checked(request.send().await, "POST /api/sessions/{id}/fork")
            .await?;
        let envelope: ForkSessionEnvelope = self
            .decode(response, "POST /api/sessions/{id}/fork")
            .await?;
        Ok(envelope.session.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_run_request_uses_stock_input_field() {
        let req = CreateRunRequest {
            input: "hello".to_string(),
            session_id: Some("thread-1".to_string()),
            model: None,
            conversation_history: vec![CreateRunMessage {
                role: "user".to_string(),
                content: "remember blue".to_string(),
            }],
        };
        let value = serde_json::to_value(req).unwrap();
        assert_eq!(
            value.get("input"),
            Some(&Value::String("hello".to_string()))
        );
        assert!(value.get("prompt").is_none());
        assert_eq!(
            value.get("session_id"),
            Some(&Value::String("thread-1".to_string()))
        );
        assert!(value.get("sessionId").is_none());
        assert!(value.get("cwd").is_none());
        assert_eq!(
            value["conversation_history"][0]["content"],
            Value::String("remember blue".to_string())
        );
    }

    #[tokio::test]
    async fn fake_hermes_api_server_covers_authenticated_lifecycle() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..7 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 8192];
                let n = socket.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(req.contains("authorization: Bearer test-key"));
                let (status, content_type, body) = if req.starts_with("GET /v1/capabilities ") {
                    (
                        "200 OK",
                        "application/json",
                        "{\"features\":{\"run_submission\":true}}".to_string(),
                    )
                } else if req.starts_with("POST /v1/runs ") {
                    assert!(req.contains("\"input\":\"hello\""));
                    assert!(!req.contains("\"prompt\""));
                    (
                        "200 OK",
                        "application/json",
                        "{\"run_id\":\"run-1\",\"status\":\"running\"}".to_string(),
                    )
                } else if req.starts_with("GET /v1/runs/run-1/events ") {
                    (
                        "200 OK",
                        "text/event-stream",
                        "event: message.delta\ndata: {\"delta\":\"hi\"}\n\nevent: run.completed\ndata: {\"status\":\"completed\"}\n\n".to_string(),
                    )
                } else if req.starts_with("GET /v1/runs/run-1 ") {
                    (
                        "200 OK",
                        "application/json",
                        "{\"status\":\"completed\",\"output\":\"hi\"}".to_string(),
                    )
                } else if req.starts_with("POST /v1/runs/run-1/approval ") {
                    assert!(req.contains("\"choice\":\"session\""));
                    ("200 OK", "application/json", "{}".to_string())
                } else if req.starts_with("POST /v1/runs/run-1/stop ") {
                    ("200 OK", "application/json", "{}".to_string())
                } else if req.starts_with("POST /api/sessions/session-1/fork ") {
                    assert!(req.contains("\"id\":\"session-2\""));
                    (
                        "201 Created",
                        "application/json",
                        "{\"session\":{\"id\":\"session-2\"}}".to_string(),
                    )
                } else {
                    ("404 Not Found", "text/plain", "not found".to_string())
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let client = HermesApiClient::new(&format!("http://{addr}"), Some("test-key".into()));
        assert_eq!(
            client.capabilities().await.unwrap()["features"]["run_submission"],
            Value::Bool(true)
        );
        let run = client
            .create_run(CreateRunRequest {
                input: "hello".to_string(),
                session_id: Some("session-1".to_string()),
                model: None,
                conversation_history: vec![],
            })
            .await
            .unwrap();
        assert_eq!(run.run_id, "run-1");
        let body = client
            .events_stream("run-1")
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        let events = crate::sse::parse_sse_frames(&body);
        assert_eq!(events[0].message_delta().as_deref(), Some("hi"));
        let status = client.run_status("run-1").await.unwrap();
        assert!(status.is_terminal());
        assert_eq!(status.output.as_deref(), Some("hi"));
        client.resolve_approval("run-1", "session").await.unwrap();
        client.stop_run("run-1").await.unwrap();
        assert_eq!(
            client
                .fork_session("session-1", "session-2", Some("fork"))
                .await
                .unwrap(),
            "session-2"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn structured_http_error_preserves_code_without_raw_body() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 2048];
            let _ = socket.read(&mut buf).await.unwrap();
            let body = r#"{"error":{"message":"bad key","code":"invalid_api_key"}}"#;
            let response = format!(
                "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let client = HermesApiClient::new(&format!("http://{addr}"), Some("wrong".into()));
        let error = client.capabilities().await.unwrap_err();
        assert_eq!(error.status(), Some(StatusCode::UNAUTHORIZED));
        assert_eq!(error.code(), Some("invalid_api_key"));
        assert!(error.to_string().contains("bad key"));
        server.await.unwrap();
    }
}
