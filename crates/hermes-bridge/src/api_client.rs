//! Authenticated Hermes gateway API client.
//!
//! The bridge relies on Hermes' advertised `/v1/runs` and session-resource
//! contract. Long-lived SSE requests deliberately have no total timeout;
//! bounded waits are applied only to connection establishment and lifecycle
//! reconciliation.

use anyhow::{Context, Result, ensure};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::time::Duration;

/// Default Hermes gateway address (loopback only).
pub const DEFAULT_API_BASE: &str = "http://127.0.0.1:8642";

/// Environment variable checked for the API key.
/// The key is used server-side only and MUST NOT be sent to mobile clients.
pub const DEFAULT_API_KEY_ENV: &str = "HERMES_API_KEY";

/// Lifecycle requests must never be able to pin a bridge task forever after
/// the TCP connection has been established. SSE intentionally does not use
/// this deadline because its response body is the lifetime of the run.
const LIFECYCLE_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Deserialize)]
pub struct CapabilitiesResponse {
    #[serde(default)]
    pub runtime: RuntimeCapabilities,
    #[serde(default)]
    pub features: Value,
}

#[derive(Debug, Default, Deserialize)]
pub struct RuntimeCapabilities {
    #[serde(default)]
    pub tool_execution: String,
    #[serde(default)]
    pub split_runtime: bool,
}

impl CapabilitiesResponse {
    pub fn validate_runs_contract(&self) -> Result<()> {
        for feature in [
            "run_submission",
            "run_submission_idempotency",
            "run_status",
            "run_events_sse",
            "run_stop",
            "run_approval_response",
            "approval_events",
            "session_resources",
        ] {
            ensure!(
                self.features.get(feature).and_then(Value::as_bool) == Some(true),
                "Hermes gateway is missing required capability `{feature}`. Use a compatible Hermes release or the reviewed Learnfold baseline Schreezer/hermes-agent@95574e945cea3c404e6bc36be695634c14e0b9c7"
            );
        }
        ensure!(
            self.runtime.tool_execution == "server" && !self.runtime.split_runtime,
            "unsupported Hermes runtime boundary: expected server-side tool execution"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct CreateRunRequest {
    pub input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Hermes' Runs API does not accept or enforce `cwd`. The bridge puts an
    /// honest description of the requested workspace in ephemeral system
    /// instructions instead of serializing a field the server ignores.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub conversation_history: Vec<CreateRunMessage>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CreateRunMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct CreateRunResponse {
    #[serde(alias = "runId")]
    pub run_id: String,
    #[serde(default, alias = "sessionId")]
    pub session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ModelsResponse {
    #[serde(default)]
    pub data: Vec<HermesModel>,
}

#[derive(Debug, Deserialize)]
pub struct HermesModel {
    pub id: String,
    #[serde(default)]
    pub root: Option<String>,
}

#[derive(Debug)]
pub struct CreateRunError {
    source: anyhow::Error,
    ambiguous_acceptance: bool,
}

impl CreateRunError {
    fn definitive(source: anyhow::Error) -> Self {
        Self {
            source,
            ambiguous_acceptance: false,
        }
    }

    fn ambiguous(source: anyhow::Error) -> Self {
        Self {
            source,
            ambiguous_acceptance: true,
        }
    }

    pub fn acceptance_is_ambiguous(&self) -> bool {
        self.ambiguous_acceptance
    }
}

impl fmt::Display for CreateRunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.source.fmt(formatter)
    }
}

impl std::error::Error for CreateRunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.source()
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RunStatusResponse {
    #[serde(alias = "runId")]
    pub run_id: String,
    pub status: String,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

impl RunStatusResponse {
    pub fn is_terminal(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }
}

#[derive(Debug, Deserialize)]
struct SessionResponse {
    session: HermesSession,
}

#[derive(Debug, Deserialize)]
struct HermesSession {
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

pub struct HermesApiClient {
    client: Client,
    base_url: String,
    api_key: Option<String>,
    lifecycle_request_timeout: Duration,
}

impl HermesApiClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Self {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()
            .expect("reqwest client should build");
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            lifecycle_request_timeout: LIFECYCLE_REQUEST_TIMEOUT,
        }
    }

    #[cfg(test)]
    fn new_with_lifecycle_timeout(
        base_url: &str,
        api_key: Option<String>,
        lifecycle_request_timeout: Duration,
    ) -> Self {
        let mut client = Self::new(base_url, api_key);
        client.lifecycle_request_timeout = lifecycle_request_timeout;
        client
    }

    fn authenticated(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match self.api_key.as_ref() {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn require_success(
        response: reqwest::Response,
        operation: &str,
    ) -> Result<reqwest::Response> {
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let bytes = response.bytes().await.unwrap_or_default();
        let bounded = &bytes[..bytes.len().min(8 * 1024)];
        let detail = serde_json::from_slice::<Value>(bounded)
            .ok()
            .and_then(|value| {
                value
                    .pointer("/error/message")
                    .or_else(|| value.get("message"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| String::from_utf8_lossy(bounded).trim().to_string());
        if detail.is_empty() {
            anyhow::bail!("{operation} failed with HTTP {status}");
        }
        anyhow::bail!("{operation} failed with HTTP {status}: {detail}");
    }

    pub async fn capabilities(&self) -> Result<CapabilitiesResponse> {
        let response = self
            .authenticated(
                self.client
                    .get(format!("{}/v1/capabilities", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .send()
            .await
            .context("GET /v1/capabilities")?;
        Self::require_success(response, "capabilities probe")
            .await?
            .json()
            .await
            .context("parsing capabilities response")
    }

    pub async fn ensure_runs_contract(&self) -> Result<CapabilitiesResponse> {
        let capabilities = self.capabilities().await?;
        capabilities.validate_runs_contract()?;
        Ok(capabilities)
    }

    pub async fn models(&self) -> Result<ModelsResponse> {
        let response = self
            .authenticated(
                self.client
                    .get(format!("{}/v1/models", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .send()
            .await
            .context("GET /v1/models")?;
        Self::require_success(response, "model catalog")
            .await?
            .json()
            .await
            .context("parsing model catalog response")
    }

    pub async fn create_run(
        &self,
        request: CreateRunRequest,
        idempotency_key: &str,
    ) -> std::result::Result<CreateRunResponse, CreateRunError> {
        let mut last_ambiguous = None;
        for attempt in 0..2 {
            let response = match self
                .authenticated(
                    self.client
                        .post(format!("{}/v1/runs", self.base_url))
                        .timeout(self.lifecycle_request_timeout),
                )
                .header("Idempotency-Key", idempotency_key)
                .json(&request)
                .send()
                .await
            {
                Ok(response) => response,
                Err(error) if error.is_connect() && attempt == 0 => {
                    return Err(CreateRunError::definitive(
                        anyhow::Error::new(error).context("POST /v1/runs"),
                    ));
                }
                Err(error) => {
                    last_ambiguous = Some(
                        anyhow::Error::new(error).context("POST /v1/runs acceptance is unknown"),
                    );
                    if attempt == 0 {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    continue;
                }
            };
            if response.status().is_server_error() {
                last_ambiguous = Some(
                    Self::require_success(response, "create run")
                        .await
                        .expect_err("server-error response cannot be successful")
                        .context(
                            "Hermes may have accepted the idempotent run before its server error",
                        ),
                );
                if attempt == 0 {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                continue;
            }
            let response = Self::require_success(response, "create run")
                .await
                .map_err(CreateRunError::definitive)?;
            match response.json().await {
                Ok(run) => return Ok(run),
                Err(error) => {
                    last_ambiguous = Some(
                        anyhow::Error::new(error)
                            .context("parsing create run response after Hermes accepted it"),
                    );
                    if attempt == 0 {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
        }
        Err(CreateRunError::ambiguous(last_ambiguous.unwrap_or_else(
            || anyhow::anyhow!("POST /v1/runs acceptance is unknown"),
        )))
    }

    pub async fn events_stream(&self, run_id: &str) -> Result<reqwest::Response> {
        let response = self
            .authenticated(
                self.client
                    .get(format!("{}/v1/runs/{run_id}/events", self.base_url)),
            )
            .send()
            .await
            .with_context(|| format!("GET /v1/runs/{run_id}/events"))?;
        Self::require_success(response, "events stream request").await
    }

    pub async fn run_status(&self, run_id: &str) -> Result<RunStatusResponse> {
        let response = self
            .authenticated(
                self.client
                    .get(format!("{}/v1/runs/{run_id}", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .send()
            .await
            .with_context(|| format!("GET /v1/runs/{run_id}"))?;
        Self::require_success(response, "get run status")
            .await?
            .json()
            .await
            .context("parsing run status response")
    }

    pub async fn stop_run(&self, run_id: &str) -> Result<RunStatusResponse> {
        let response = self
            .authenticated(
                self.client
                    .post(format!("{}/v1/runs/{run_id}/stop", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .send()
            .await
            .context("POST /v1/runs/{id}/stop")?;
        Self::require_success(response, "stop run")
            .await?
            .json()
            .await
            .context("parsing stop response")
    }

    pub async fn resolve_approval(&self, run_id: &str, choice: &str) -> Result<()> {
        let response = self
            .authenticated(
                self.client
                    .post(format!("{}/v1/runs/{run_id}/approval", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .json(&serde_json::json!({ "choice": choice }))
            .send()
            .await
            .context("POST /v1/runs/{id}/approval")?;
        Self::require_success(response, "resolve approval").await?;
        Ok(())
    }

    pub async fn create_session(&self, session_id: &str, model: Option<&str>) -> Result<String> {
        let response = self
            .authenticated(
                self.client
                    .post(format!("{}/api/sessions", self.base_url))
                    .timeout(self.lifecycle_request_timeout),
            )
            .json(&serde_json::json!({ "id": session_id, "model": model }))
            .send()
            .await
            .context("POST /api/sessions")?;
        let envelope: SessionResponse = Self::require_success(response, "create session")
            .await?
            .json()
            .await
            .context("parsing create session response")?;
        Ok(envelope.session.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> String {
        use tokio::io::AsyncReadExt;
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let count = socket.read(&mut chunk).await.unwrap();
            if count == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..count]);
            let Some(header_end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") else {
                continue;
            };
            let headers = String::from_utf8_lossy(&bytes[..header_end]);
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if bytes.len() >= header_end + 4 + content_length {
                break;
            }
        }
        String::from_utf8(bytes).unwrap()
    }

    async fn write_http_response(
        socket: &mut tokio::net::TcpStream,
        status: &str,
        content_type: &str,
        body: &str,
    ) {
        use tokio::io::AsyncWriteExt;
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
    }

    #[test]
    fn create_run_request_uses_supported_fields_and_never_claims_cwd() {
        let request = CreateRunRequest {
            input: "hello".to_string(),
            session_id: Some("thread-1".to_string()),
            instructions: Some("Use /tmp as the intended workspace.".to_string()),
            model: None,
            conversation_history: vec![CreateRunMessage {
                role: "user".to_string(),
                content: "remember blue".to_string(),
            }],
        };
        let value = serde_json::to_value(request).unwrap();
        assert_eq!(value["input"], Value::String("hello".to_string()));
        assert!(value.get("prompt").is_none());
        assert!(value.get("cwd").is_none());
        assert!(value.get("instructions").is_some());
        assert_eq!(value["conversation_history"][0]["content"], "remember blue");
    }

    #[test]
    fn capabilities_require_authenticated_runs_and_server_tool_boundary() {
        let capabilities: CapabilitiesResponse = serde_json::from_value(serde_json::json!({
            "runtime": {"tool_execution": "server", "split_runtime": false},
            "features": {
                "run_submission": true,
                "run_submission_idempotency": true,
                "run_status": true,
                "run_events_sse": true,
                "run_stop": true,
                "run_approval_response": true,
                "approval_events": true,
                "session_resources": true,
                "session_fork": true
            }
        }))
        .unwrap();
        capabilities.validate_runs_contract().unwrap();
    }

    #[test]
    fn incompatible_gateway_names_the_reviewed_hermes_baseline() {
        let capabilities: CapabilitiesResponse = serde_json::from_value(serde_json::json!({
            "runtime": {"tool_execution": "server", "split_runtime": false},
            "features": {"run_submission": true}
        }))
        .unwrap();

        let error = capabilities
            .validate_runs_contract()
            .unwrap_err()
            .to_string();
        assert!(error.contains("run_submission_idempotency"));
        assert!(error.contains("95574e945cea3c404e6bc36be695634c14e0b9c7"));
    }

    #[test]
    fn terminal_status_is_explicit() {
        for status in ["completed", "failed", "cancelled"] {
            assert!(
                RunStatusResponse {
                    run_id: "run-1".to_string(),
                    status: status.to_string(),
                    output: None,
                    error: None,
                }
                .is_terminal()
            );
        }
        assert!(
            !RunStatusResponse {
                run_id: "run-1".to_string(),
                status: "stopping".to_string(),
                output: None,
                error: None,
            }
            .is_terminal()
        );
    }

    #[tokio::test]
    async fn authenticated_contract_covers_sessions_runs_events_approval_and_stop() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..8 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_http_request(&mut socket).await;
                assert!(request.contains("authorization: Bearer secret-key\r\n"));
                let (status, content_type, body) = if request.starts_with("GET /v1/capabilities ") {
                    (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "runtime": {"tool_execution": "server", "split_runtime": false},
                            "features": {
                                "run_submission": true, "run_submission_idempotency": true, "run_status": true,
                                "run_events_sse": true, "run_stop": true,
                                "run_approval_response": true, "approval_events": true,
                                "session_resources": true, "session_fork": true
                            }
                        })
                        .to_string(),
                    )
                } else if request.starts_with("GET /v1/models ") {
                    (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "object": "list",
                            "data": [
                                {"id": "learnfoldflawless", "root": "learnfoldflawless"},
                                {"id": "fast", "root": "gpt-5.6-luna"}
                            ]
                        })
                        .to_string(),
                    )
                } else if request.starts_with("POST /api/sessions ") {
                    assert!(request.contains("\"id\":\"session-1\""));
                    (
                        "201 Created",
                        "application/json",
                        "{\"session\":{\"id\":\"session-1\"}}".to_string(),
                    )
                } else if request.starts_with("POST /v1/runs ") {
                    assert!(request.contains("\"instructions\":\"workspace\""));
                    (
                        "202 Accepted",
                        "application/json",
                        "{\"run_id\":\"run-1\",\"status\":\"started\"}".to_string(),
                    )
                } else if request.starts_with("GET /v1/runs/run-1/events ") {
                    (
                        "200 OK",
                        "text/event-stream",
                        "data: {\"event\":\"run.completed\",\"output\":\"done\"}\n\n".to_string(),
                    )
                } else if request.starts_with("GET /v1/runs/run-1 ") {
                    (
                        "200 OK",
                        "application/json",
                        "{\"run_id\":\"run-1\",\"status\":\"completed\",\"output\":\"done\"}"
                            .to_string(),
                    )
                } else if request.starts_with("POST /v1/runs/run-1/approval ") {
                    assert!(request.contains("\"choice\":\"session\""));
                    ("200 OK", "application/json", "{}".to_string())
                } else if request.starts_with("POST /v1/runs/run-1/stop ") {
                    (
                        "200 OK",
                        "application/json",
                        "{\"run_id\":\"run-1\",\"status\":\"stopping\"}".to_string(),
                    )
                } else {
                    ("404 Not Found", "application/json", "{}".to_string())
                };
                write_http_response(&mut socket, status, content_type, &body).await;
            }
        });

        let client =
            HermesApiClient::new(&format!("http://{address}"), Some("secret-key".to_string()));
        client.ensure_runs_contract().await.unwrap();
        let models = client.models().await.unwrap();
        assert_eq!(models.data[0].id, "learnfoldflawless");
        assert_eq!(models.data[1].root.as_deref(), Some("gpt-5.6-luna"));
        assert_eq!(
            client.create_session("session-1", None).await.unwrap(),
            "session-1"
        );
        let run = client
            .create_run(
                CreateRunRequest {
                    input: "hello".to_string(),
                    session_id: Some("session-1".to_string()),
                    instructions: Some("workspace".to_string()),
                    model: None,
                    conversation_history: vec![],
                },
                "test-turn-1",
            )
            .await
            .unwrap();
        assert_eq!(run.run_id, "run-1");
        let events = client
            .events_stream("run-1")
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(crate::sse::parse_sse_frames(&events)[0].is_terminal_success());
        assert!(client.run_status("run-1").await.unwrap().is_terminal());
        client.resolve_approval("run-1", "session").await.unwrap();
        assert_eq!(client.stop_run("run-1").await.unwrap().status, "stopping");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn non_success_errors_include_the_bounded_server_message() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            write_http_response(
                &mut socket,
                "401 Unauthorized",
                "application/json",
                "{\"error\":{\"message\":\"invalid API key\"}}",
            )
            .await;
        });
        let client = HermesApiClient::new(&format!("http://{address}"), Some("wrong".to_string()));
        let error = client.capabilities().await.unwrap_err().to_string();
        assert!(error.contains("401 Unauthorized"));
        assert!(error.contains("invalid API key"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn lifecycle_requests_have_a_bounded_response_deadline() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let client = HermesApiClient::new_with_lifecycle_timeout(
            &format!("http://{address}"),
            None,
            Duration::from_millis(25),
        );
        let error = client.capabilities().await.unwrap_err().to_string();
        assert!(error.contains("GET /v1/capabilities"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn timed_out_run_submission_is_marked_acceptance_ambiguous() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut socket).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        let client = HermesApiClient::new_with_lifecycle_timeout(
            &format!("http://{address}"),
            None,
            Duration::from_millis(25),
        );
        let error = client
            .create_run(
                CreateRunRequest {
                    input: "mobile result".to_string(),
                    session_id: Some("session-1".to_string()),
                    instructions: None,
                    model: None,
                    conversation_history: vec![],
                },
                "test-turn-timeout",
            )
            .await
            .unwrap_err();
        assert!(error.acceptance_is_ambiguous());
        assert!(error.to_string().contains("acceptance is unknown"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn lost_accepted_response_replays_identical_idempotent_run_submission() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut first_socket, _) = listener.accept().await.unwrap();
            let first_request = read_http_request(&mut first_socket).await;
            assert!(first_request.contains("idempotency-key: stable-turn-key\r\n"));
            drop(first_socket);

            let (mut second_socket, _) = listener.accept().await.unwrap();
            let second_request = read_http_request(&mut second_socket).await;
            assert!(second_request.contains("idempotency-key: stable-turn-key\r\n"));
            assert_eq!(
                first_request.split("\r\n\r\n").nth(1),
                second_request.split("\r\n\r\n").nth(1)
            );
            write_http_response(
                &mut second_socket,
                "202 Accepted",
                "application/json",
                "{\"run_id\":\"run-original\",\"status\":\"started\"}",
            )
            .await;
        });
        let client = HermesApiClient::new_with_lifecycle_timeout(
            &format!("http://{address}"),
            None,
            Duration::from_secs(1),
        );
        let run = client
            .create_run(
                CreateRunRequest {
                    input: "mobile result".to_string(),
                    session_id: Some("session-1".to_string()),
                    instructions: Some("device protocol".to_string()),
                    model: None,
                    conversation_history: vec![],
                },
                "stable-turn-key",
            )
            .await
            .unwrap();
        assert_eq!(run.run_id, "run-original");
        server.await.unwrap();
    }
}
