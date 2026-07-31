//! Hermes Bridge — Bridge trait implementation.
//!
//! Translates between the codex app-server JSON-RPC surface and the
//! Hermes Agent backend (API or CLI mode). Core chat/thread methods are
//! implemented; unsupported Codex-only features return explicit -32601 errors.

use async_trait::async_trait;
use directories::BaseDirs;
use futures::StreamExt;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::process::Command;

use alleycat_bridge_core::{Bridge, Conn, JsonRpcError};
use alleycat_codex_proto::account::{
    Account, CancelLoginAccountResponse, CancelLoginAccountStatus, GetAccountRateLimitsResponse,
    GetAccountResponse, LoginAccountResponse, LogoutAccountResponse,
};
use alleycat_codex_proto::command_exec::{
    CommandExecParams, CommandExecResizeResponse, CommandExecResponse,
    CommandExecTerminateResponse, CommandExecWriteResponse,
};
use alleycat_codex_proto::common::{
    ApprovalsReviewer, AskForApproval, ReasoningEffort, SandboxMode, SessionSource, ThreadStatus,
    TurnStatus,
};
use alleycat_codex_proto::config::{
    ConfigReadResponse, ConfigRequirementsReadResponse, ConfigWriteResponse, WriteStatus,
};
use alleycat_codex_proto::items::{ThreadItem, UserInput};
use alleycat_codex_proto::lifecycle::InitializeResponse;
use alleycat_codex_proto::mcp::{
    ListMcpServerStatusResponse, McpServerOauthLoginResponse, McpServerRefreshResponse,
};
use alleycat_codex_proto::model::ModelListResponse;
use alleycat_codex_proto::notifications::{
    AgentMessageDeltaNotification, ItemCompletedNotification, ItemStartedNotification,
    ThreadIdOnly, ThreadNameUpdatedNotification, ThreadStartedNotification,
    TurnCompletedNotification, TurnStartedNotification,
};
use alleycat_codex_proto::skills::{SkillsConfigWriteResponse, SkillsListResponse};
use alleycat_codex_proto::thread::{
    Thread, ThreadArchiveParams, ThreadArchiveResponse, ThreadBackgroundTerminalsCleanResponse,
    ThreadForkParams, ThreadForkResponse, ThreadListParams, ThreadListResponse,
    ThreadLoadedListResponse, ThreadReadParams, ThreadReadResponse, ThreadResumeParams,
    ThreadResumeResponse, ThreadRollbackParams, ThreadSetNameParams, ThreadSetNameResponse,
    ThreadStartParams, ThreadStartResponse, ThreadTurnsListParams, ThreadTurnsListResponse, Turn,
};
use alleycat_codex_proto::turn::{
    TurnInterruptParams, TurnInterruptResponse, TurnStartParams, TurnStartResponse,
};

use crate::api_client::{
    CreateRunMessage, CreateRunRequest, HermesApiClient, HermesApiError, HermesEvent,
    capabilities_support_runs, discover_api_key,
};
use crate::config::HermesBridgeConfig;
use crate::index::{HermesBinding, ThreadIndex};
use crate::state::{ActiveTurn, TurnState};
use crate::turn_log::TurnLog;

fn random_hex(len: usize) -> String {
    use rand::RngCore;
    let mut rng = rand::thread_rng();
    std::iter::repeat_with(|| rng.next_u32() as u8)
        .take(len)
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

fn rpc_error(code: i64, message: impl Into<String>) -> JsonRpcError {
    JsonRpcError {
        code,
        message: message.into(),
        data: None,
    }
}

fn error_response(code: i64, message: &str) -> Result<Value, JsonRpcError> {
    Err(rpc_error(code, message))
}

fn api_rpc_error(context: &str, error: &HermesApiError) -> JsonRpcError {
    let code = match error.status().map(|status| status.as_u16()) {
        Some(400) => -32602,
        Some(401 | 403) => -32001,
        Some(404) => -32004,
        Some(409) => -32009,
        Some(429) => -32029,
        Some(500..=599) => -32603,
        _ => -32603,
    };
    JsonRpcError {
        code,
        message: format!("{context}: {error}"),
        data: Some(json!({
            "hermesCode": error.code(),
            "httpStatus": error.status().map(|status| status.as_u16()),
            "retryAfter": error.retry_after(),
        })),
    }
}

fn to_value<T: serde::Serialize>(value: T) -> Result<Value, JsonRpcError> {
    serde_json::to_value(value).map_err(|e| rpc_error(-32603, format!("serialize response: {e}")))
}

fn yaml_scalar(value: &str) -> String {
    let value = value.trim();
    value
        .strip_prefix('"')
        .and_then(|value| value.strip_suffix('"'))
        .or_else(|| {
            value
                .strip_prefix('\'')
                .and_then(|value| value.strip_suffix('\''))
        })
        .unwrap_or(value)
        .to_string()
}

fn configured_gateway_cwd() -> String {
    if let Ok(cwd) = std::env::var("TERMINAL_CWD")
        && !cwd.trim().is_empty()
        && !matches!(cwd.trim(), "." | "auto" | "cwd")
    {
        return cwd;
    }
    let home = BaseDirs::new()
        .map(|dirs| dirs.home_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let hermes_home = std::env::var_os("HERMES_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join(".hermes"));
    let mut in_terminal = false;
    let mut backend = "local".to_string();
    let mut configured = None;
    if let Ok(contents) = std::fs::read_to_string(hermes_home.join("config.yaml")) {
        for line in contents.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indentation = line.len() - line.trim_start().len();
            if indentation == 0 {
                in_terminal = trimmed == "terminal:";
                continue;
            }
            if !in_terminal {
                continue;
            }
            if let Some(value) = trimmed.strip_prefix("backend:") {
                backend = yaml_scalar(value);
            } else if let Some(value) = trimmed.strip_prefix("cwd:") {
                configured = Some(yaml_scalar(value));
            }
        }
    }
    match configured.as_deref().map(str::trim) {
        Some(value) if !value.is_empty() && !matches!(value, "." | "auto" | "cwd") => {
            value.to_string()
        }
        _ if backend.eq_ignore_ascii_case("local") => home.to_string_lossy().to_string(),
        _ => std::env::var("MESSAGING_CWD").unwrap_or_else(|_| "/workspace".to_string()),
    }
}

fn user_text(input: &[UserInput]) -> String {
    input
        .iter()
        .filter_map(|inp| match inp {
            UserInput::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<&str>>()
        .join("\n")
}

fn preview_for(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.chars().take(120).collect())
    }
}

fn truncate_string(value: &mut String, cap: usize) {
    if value.len() <= cap {
        return;
    }
    let mut end = cap;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    value.truncate(end);
    value.push_str("\n...[truncated]");
}

fn in_progress_turn(turn_id: &str) -> Turn {
    Turn {
        id: turn_id.to_string(),
        items: vec![],
        items_view: "full".to_string(),
        status: TurnStatus::InProgress,
        error: None,
        started_at: Some(epoch_ms()),
        completed_at: None,
        duration_ms: None,
    }
}

#[derive(Clone)]
pub struct HermesBridge {
    config: HermesBridgeConfig,
    index: Arc<ThreadIndex>,
    state: Arc<TurnState>,
    turns: Arc<TurnLog>,
    api_client: Arc<HermesApiClient>,
    gateway_cwd: String,
}

enum PumpTerminal {
    Completed,
    Failed(String),
    Interrupted(String),
}

impl HermesBridge {
    pub fn new(config: HermesBridgeConfig) -> Self {
        let api_base = match &config.mode {
            crate::config::HermesMode::Api { api_base } => api_base.clone(),
            crate::config::HermesMode::Auto { api_base, .. } => api_base.clone(),
            crate::config::HermesMode::Cli { .. } => {
                crate::api_client::DEFAULT_API_BASE.to_string()
            }
        };
        let api_key = discover_api_key();
        let index = config
            .state_dir
            .as_ref()
            .and_then(|dir| ThreadIndex::open_sync(PathBuf::from(dir).join("threads.json")).ok())
            .unwrap_or_else(ThreadIndex::new_in_memory);
        let turns = config
            .state_dir
            .as_ref()
            .and_then(|dir| TurnLog::open_sync(PathBuf::from(dir).join("turns.json")).ok())
            .unwrap_or_else(TurnLog::new_in_memory);
        Self {
            config,
            index: Arc::new(index),
            state: Arc::new(TurnState::new()),
            turns: Arc::new(turns),
            api_client: Arc::new(HermesApiClient::new(&api_base, api_key)),
            gateway_cwd: configured_gateway_cwd(),
        }
    }

    fn binding_to_thread(&self, binding: &HermesBinding) -> Thread {
        let now = epoch_ms();
        Thread {
            id: binding.thread_id.clone(),
            session_id: binding.hermes_session_id.clone(),
            forked_from_id: binding.forked_from_id.clone(),
            preview: binding.preview.clone().unwrap_or_default(),
            ephemeral: false,
            model_provider: "hermes-agent".to_string(),
            created_at: binding.created_at,
            updated_at: if binding.updated_at == 0 {
                now
            } else {
                binding.updated_at
            },
            status: ThreadStatus::Idle,
            path: None,
            cwd: self.gateway_cwd.clone(),
            cli_version: env!("CARGO_PKG_VERSION").to_string(),
            source: SessionSource::AppServer,
            thread_source: None,
            agent_nickname: Some("hermes".to_string()),
            agent_role: Some("assistant".to_string()),
            git_info: None,
            name: binding.name.clone(),
            turns: vec![],
        }
    }

    fn start_like_response(thread: Thread, model: Option<String>) -> ThreadResumeResponse {
        let cwd = thread.cwd.clone();
        let model = model.unwrap_or_else(|| "hermes-agent".to_string());
        ThreadResumeResponse {
            thread,
            model,
            model_provider: "hermes-agent".to_string(),
            service_tier: None,
            cwd,
            instruction_sources: vec![],
            approval_policy: AskForApproval::Never,
            approvals_reviewer: ApprovalsReviewer::User,
            sandbox: json!({"type": "dangerFullAccess"}),
            permission_profile: None,
            active_permission_profile: None,
            reasoning_effort: Some(ReasoningEffort::Medium),
        }
    }

    fn persist_index(&self) -> Result<(), JsonRpcError> {
        self.index
            .persist()
            .map_err(|e| rpc_error(-32603, format!("persist thread index: {e}")))
    }

    fn start_logged_turn(&self, thread_id: &str, turn_id: &str) {
        self.turns.start(thread_id, turn_id, epoch_ms());
    }

    fn push_logged_item(&self, thread_id: &str, turn_id: &str, item: ThreadItem) {
        self.turns.push_item(thread_id, turn_id, item);
    }

    #[cfg(test)]
    fn complete_logged_turn(&self, thread_id: &str, turn_id: &str, error: Option<String>) {
        self.turns.complete(thread_id, turn_id, error, epoch_ms());
    }

    fn logged_turns(&self, thread_id: &str) -> Vec<Turn> {
        self.turns.turns(thread_id)
    }

    fn conversation_history(
        &self,
        thread_id: &str,
        excluding_turn_id: &str,
    ) -> Vec<CreateRunMessage> {
        self.logged_turns(thread_id)
            .into_iter()
            .filter(|turn| turn.id != excluding_turn_id && turn.status == TurnStatus::Completed)
            .flat_map(|turn| turn.items)
            .filter_map(|item| match item {
                ThreadItem::UserMessage { content, .. } => {
                    let text = user_text(&content);
                    (!text.trim().is_empty()).then_some(CreateRunMessage {
                        role: "user".to_string(),
                        content: text,
                    })
                }
                ThreadItem::AgentMessage { text, .. } => {
                    (!text.trim().is_empty()).then_some(CreateRunMessage {
                        role: "assistant".to_string(),
                        content: text,
                    })
                }
                _ => None,
            })
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;

    #[test]
    fn conversation_history_contains_prior_turn_but_not_current_prompt() {
        let bridge = HermesBridge::new(HermesBridgeConfig::default());
        bridge.start_logged_turn("thread-1", "turn-1");
        bridge.push_logged_item(
            "thread-1",
            "turn-1",
            ThreadItem::UserMessage {
                id: "user-1".to_string(),
                content: vec![UserInput::Text {
                    text: "Remember cobalt.".to_string(),
                    text_elements: vec![],
                }],
            },
        );
        bridge.push_logged_item(
            "thread-1",
            "turn-1",
            ThreadItem::AgentMessage {
                id: "agent-1".to_string(),
                text: "I will remember cobalt.".to_string(),
                phase: None,
                memory_citation: None,
            },
        );
        bridge.complete_logged_turn("thread-1", "turn-1", None);

        bridge.start_logged_turn("thread-1", "turn-2");
        bridge.push_logged_item(
            "thread-1",
            "turn-2",
            ThreadItem::UserMessage {
                id: "user-2".to_string(),
                content: vec![UserInput::Text {
                    text: "What was the marker?".to_string(),
                    text_elements: vec![],
                }],
            },
        );

        assert_eq!(
            bridge.conversation_history("thread-1", "turn-2"),
            vec![
                CreateRunMessage {
                    role: "user".to_string(),
                    content: "Remember cobalt.".to_string(),
                },
                CreateRunMessage {
                    role: "assistant".to_string(),
                    content: "I will remember cobalt.".to_string(),
                },
            ]
        );
    }
}

#[async_trait]
impl Bridge for HermesBridge {
    async fn initialize(&self, ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        ctx.set_initialize_capabilities(&params);
        let home = directories::ProjectDirs::from("", "", "alleycat")
            .map(|d| d.data_dir().to_string_lossy().to_string())
            .unwrap_or_else(|| "/tmp/alleycat".to_string());
        to_value(InitializeResponse {
            user_agent: format!("hermes-bridge/{}", env!("CARGO_PKG_VERSION")),
            codex_home: home,
            platform_family: "linux".to_string(),
            platform_os: std::env::consts::OS.to_string(),
        })
    }

    async fn dispatch(
        &self,
        ctx: &Conn,
        method: &str,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        match method {
            "thread/start" => self.handle_thread_start(ctx, params).await,
            "thread/resume" => self.handle_thread_resume(ctx, params).await,
            "thread/fork" => self.handle_thread_fork(ctx, params).await,
            "thread/archive" => self.handle_thread_archive(ctx, params).await,
            "thread/unarchive" => self.handle_thread_unarchive(ctx, params).await,
            "thread/name/set" => self.handle_thread_name_set(ctx, params).await,
            "thread/compact/start" => self.handle_thread_compact_start(ctx, params).await,
            "thread/rollback" => self.handle_thread_rollback(ctx, params).await,
            "thread/list" => self.handle_thread_list(ctx, params).await,
            "thread/loaded/list" => self.handle_thread_loaded_list(ctx, params).await,
            "thread/read" => self.handle_thread_read(ctx, params).await,
            "thread/turns/list" => self.handle_thread_turns_list(ctx, params).await,
            "thread/backgroundTerminals/clean" => {
                self.handle_thread_background_terminals_clean(ctx, params)
                    .await
            }
            "turn/start" => self.handle_turn_start(ctx, params).await,
            "turn/steer" => self.handle_turn_steer(ctx, params).await,
            "turn/interrupt" => self.handle_turn_interrupt(ctx, params).await,
            "review/start" => self.handle_review_start(ctx, params).await,
            "model/list" => self.handle_model_list(ctx, params).await,
            "account/read" => self.handle_account_read(ctx, params).await,
            "account/rateLimits/read" => self.handle_account_rate_limits_read(ctx, params).await,
            "account/login/start" => self.handle_account_login_start(ctx, params).await,
            "account/login/cancel" => self.handle_account_login_cancel(ctx, params).await,
            "account/logout" => self.handle_account_logout(ctx, params).await,
            "config/read" => self.handle_config_read(ctx, params).await,
            "config/value/write" => self.handle_config_value_write(ctx, params).await,
            "config/batchWrite" => self.handle_config_batch_write(ctx, params).await,
            "configRequirements/read" => self.handle_config_requirements_read(ctx, params).await,
            "mcpServerStatus/list" => self.handle_mcp_server_status_list(ctx, params).await,
            "config/mcpServer/reload" => self.handle_config_mcp_server_reload(ctx, params).await,
            "mcpServer/oauth/login" => self.handle_mcp_server_oauth_login(ctx, params).await,
            "skills/list" => self.handle_skills_list(ctx, params).await,
            "skills/remote/list" => self.handle_skills_remote_list(ctx, params).await,
            "skills/remote/export" => self.handle_skills_remote_export(ctx, params).await,
            "skills/config/write" => self.handle_skills_config_write(ctx, params).await,
            "command/exec" => self.handle_command_exec(ctx, params).await,
            "command/exec/write" => self.handle_command_exec_write(ctx, params).await,
            "command/exec/terminate" => self.handle_command_exec_terminate(ctx, params).await,
            "command/exec/resize" => self.handle_command_exec_resize(ctx, params).await,
            "mock/experimentalMethod" => self.handle_mock_experimental_method(ctx, params).await,
            "experimentalFeature/list" => self.handle_experimental_feature_list(ctx, params).await,
            "collaborationMode/list" => self.handle_collaboration_mode_list(ctx, params).await,
            "feedback/upload" => self.handle_feedback_upload(ctx, params).await,
            _ => error_response(-32601, &format!("Method not found: {method}")),
        }
    }

    async fn notification(&self, _ctx: &Conn, _method: &str, _params: Value) {
        // No client-originated notifications currently require bridge-side state changes.
    }
}

impl HermesBridge {
    async fn handle_thread_start(&self, ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: ThreadStartParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let now = epoch_ms();
        let thread_id = format!("thread_{}", random_hex(12));
        let session_id = format!("ses_{}", random_hex(12));
        // Stock Hermes runs execute tools in the gateway's configured
        // terminal.cwd; `/v1/runs` does not negotiate a per-run cwd.
        let cwd = self.gateway_cwd.clone();
        let binding = HermesBinding {
            thread_id: thread_id.clone(),
            hermes_session_id: session_id,
            model: p.model.clone(),
            created_at: now,
            updated_at: now,
            preview: None,
            cwd: Some(cwd.clone()),
            name: None,
            forked_from_id: None,
            archived: false,
        };
        self.index.upsert(binding.clone());
        self.persist_index()?;
        let thread = self.binding_to_thread(&binding);
        let _ = ctx.notifier().send_notification(
            "thread/started",
            ThreadStartedNotification {
                thread: thread.clone(),
            },
        );
        let base = Self::start_like_response(thread, p.model.clone());
        to_value(ThreadStartResponse {
            thread: base.thread,
            model: base.model,
            model_provider: base.model_provider,
            service_tier: base.service_tier,
            cwd,
            instruction_sources: base.instruction_sources,
            approval_policy: p.approval_policy.unwrap_or(AskForApproval::Never),
            approvals_reviewer: p.approvals_reviewer.unwrap_or(ApprovalsReviewer::User),
            sandbox: p
                .sandbox
                .map(|mode| match mode {
                    SandboxMode::ReadOnly => json!({"type": "readOnly"}),
                    SandboxMode::WorkspaceWrite => json!({"type": "workspaceWrite"}),
                    SandboxMode::DangerFullAccess => json!({"type": "dangerFullAccess"}),
                })
                .unwrap_or_else(|| json!({"type": "dangerFullAccess"})),
            permission_profile: p.permission_profile,
            active_permission_profile: None,
            reasoning_effort: Some(ReasoningEffort::Medium),
        })
    }

    async fn handle_thread_resume(&self, ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: ThreadResumeParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let Some(mut binding) = self.index.get_by_thread(&p.thread_id) else {
            return error_response(-32602, "thread not found");
        };
        binding.cwd = Some(self.gateway_cwd.clone());
        binding.updated_at = epoch_ms();
        self.index.upsert(binding.clone());
        self.persist_index()?;
        let mut thread = self.binding_to_thread(&binding);
        if !p.exclude_turns {
            thread.turns = self.logged_turns(&p.thread_id);
        }
        let _ = ctx.notifier().send_notification(
            "thread/started",
            ThreadStartedNotification {
                thread: thread.clone(),
            },
        );
        to_value(Self::start_like_response(thread, p.model.or(binding.model)))
    }

    async fn handle_thread_fork(&self, ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: ThreadForkParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let Some(parent) = self.index.get_by_thread(&p.thread_id) else {
            return error_response(-32602, "thread not found");
        };
        let now = epoch_ms();
        let thread_id = format!("thread_{}", random_hex(12));
        let requested_session_id = format!("ses_{}", random_hex(12));
        let fork_title = parent.name.clone().map(|name| format!("{name} (fork)"));
        let hermes_session_id = match self
            .api_client
            .fork_session(
                &parent.hermes_session_id,
                &requested_session_id,
                fork_title.as_deref(),
            )
            .await
        {
            Ok(session_id) => session_id,
            // A thread can be forked before its first run has materialized a
            // Hermes SessionDB row. A fresh session plus the copied
            // authoritative bridge history still creates a real divergence;
            // never reuse the parent's mutable session id.
            Err(error) if error.status() == Some(reqwest::StatusCode::NOT_FOUND) => {
                requested_session_id
            }
            Err(error) => return Err(api_rpc_error("Hermes session fork failed", &error)),
        };
        let binding = HermesBinding {
            thread_id: thread_id.clone(),
            hermes_session_id,
            model: p.model.clone().or(parent.model.clone()),
            created_at: now,
            updated_at: now,
            preview: parent.preview.clone(),
            cwd: Some(self.gateway_cwd.clone()),
            name: fork_title,
            forked_from_id: Some(parent.thread_id.clone()),
            archived: false,
        };
        self.index.upsert(binding.clone());
        self.persist_index()?;
        self.turns.fork_thread(&parent.thread_id, &thread_id);
        let thread = self.binding_to_thread(&binding);
        let _ = ctx.notifier().send_notification(
            "thread/started",
            ThreadStartedNotification {
                thread: thread.clone(),
            },
        );
        to_value(ThreadForkResponse {
            ..Self::start_like_response(thread, binding.model)
        })
    }

    async fn handle_thread_archive(
        &self,
        ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let p: ThreadArchiveParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        if self
            .index
            .set_archived(&p.thread_id, true, epoch_ms())
            .is_none()
        {
            return error_response(-32602, "thread not found");
        }
        self.persist_index()?;
        let _ = ctx.notifier().send_notification(
            "thread/archived",
            ThreadIdOnly {
                thread_id: p.thread_id,
            },
        );
        to_value(ThreadArchiveResponse::default())
    }

    async fn handle_thread_unarchive(
        &self,
        ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let p: alleycat_codex_proto::thread::ThreadUnarchiveParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let Some(binding) = self.index.set_archived(&p.thread_id, false, epoch_ms()) else {
            return error_response(-32602, "thread not found");
        };
        self.persist_index()?;
        let _ = ctx.notifier().send_notification(
            "thread/unarchived",
            ThreadIdOnly {
                thread_id: p.thread_id.clone(),
            },
        );
        to_value(alleycat_codex_proto::thread::ThreadUnarchiveResponse {
            thread: self.binding_to_thread(&binding),
        })
    }

    async fn handle_thread_name_set(
        &self,
        ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let p: ThreadSetNameParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        if self
            .index
            .set_name(&p.thread_id, Some(p.name.clone()), epoch_ms())
            .is_none()
        {
            return error_response(-32602, "thread not found");
        }
        self.persist_index()?;
        let _ = ctx.notifier().send_notification(
            "thread/name/updated",
            ThreadNameUpdatedNotification {
                thread_id: p.thread_id,
                thread_name: Some(p.name),
            },
        );
        to_value(ThreadSetNameResponse::default())
    }

    async fn handle_thread_compact_start(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        error_response(
            -32601,
            "thread/compact/start is not supported by Hermes bridge",
        )
    }

    async fn handle_thread_rollback(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let _p: ThreadRollbackParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        error_response(-32601, "thread/rollback is not supported by Hermes bridge")
    }

    async fn handle_thread_list(&self, _ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: ThreadListParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let mut bindings = self.index.all();
        if let Some(archived) = p.archived {
            bindings.retain(|binding| binding.archived == archived);
        } else {
            bindings.retain(|binding| !binding.archived);
        }
        if let Some(term) = p.search_term.as_deref().filter(|s| !s.is_empty()) {
            let needle = term.to_lowercase();
            bindings.retain(|binding| {
                binding
                    .preview
                    .as_deref()
                    .unwrap_or_default()
                    .to_lowercase()
                    .contains(&needle)
                    || binding
                        .name
                        .as_deref()
                        .unwrap_or_default()
                        .to_lowercase()
                        .contains(&needle)
            });
        }
        let threads = bindings
            .iter()
            .map(|binding| self.binding_to_thread(binding))
            .collect();
        to_value(ThreadListResponse {
            data: threads,
            next_cursor: None,
            backwards_cursor: None,
        })
    }

    async fn handle_thread_loaded_list(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(ThreadLoadedListResponse {
            data: self.index.thread_ids(),
            next_cursor: None,
        })
    }

    async fn handle_thread_read(&self, _ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: ThreadReadParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        match self.index.get_by_thread(&p.thread_id) {
            Some(binding) => {
                let mut thread = self.binding_to_thread(&binding);
                if p.include_turns {
                    thread.turns = self.logged_turns(&p.thread_id);
                }
                to_value(ThreadReadResponse { thread })
            }
            None => error_response(-32602, "thread not found"),
        }
    }

    async fn handle_thread_turns_list(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let p: ThreadTurnsListParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        if self.index.get_by_thread(&p.thread_id).is_none() {
            return error_response(-32602, "thread not found");
        }
        to_value(ThreadTurnsListResponse {
            data: self.logged_turns(&p.thread_id),
            next_cursor: None,
            backwards_cursor: None,
        })
    }

    async fn handle_thread_background_terminals_clean(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(ThreadBackgroundTerminalsCleanResponse::default())
    }
}

impl HermesBridge {
    async fn handle_turn_start(&self, ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: TurnStartParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        let thread_id = p.thread_id.clone();
        let turn_id = format!("turn_{}", random_hex(12));
        let binding = self
            .index
            .get_by_thread(&thread_id)
            .ok_or_else(|| rpc_error(-32602, "thread not found"))?;
        if let Some(requested_cwd) = p.cwd.as_ref()
            && requested_cwd != &PathBuf::from(&self.gateway_cwd)
        {
            return error_response(
                -32602,
                &format!(
                    "Hermes tools execute in the gateway workspace `{}`; per-run cwd `{}` is not supported by stock Hermes. Update the Hermes terminal.cwd or use the server workspace returned by thread/start.",
                    self.gateway_cwd,
                    requested_cwd.display()
                ),
            );
        }
        let session_id = binding.hermes_session_id.clone();
        self.start_logged_turn(&thread_id, &turn_id);
        self.state.insert(
            thread_id.clone(),
            ActiveTurn {
                turn_id: turn_id.clone(),
                thread_id: thread_id.clone(),
                hermes_session_id: session_id.clone(),
                run_id: None,
            },
        );
        let turn = Turn {
            id: turn_id.clone(),
            items: vec![],
            items_view: "full".to_string(),
            status: TurnStatus::InProgress,
            error: None,
            started_at: Some(epoch_ms()),
            completed_at: None,
            duration_ms: None,
        };
        let _ = ctx.notifier().send_notification(
            "turn/started",
            TurnStartedNotification {
                thread_id: thread_id.clone(),
                turn,
            },
        );
        self.emit_user_message(ctx, &thread_id, &turn_id, &p.input)
            .await;
        let text = user_text(&p.input);
        let cwd = p.cwd.as_ref().map(|p| p.to_string_lossy().to_string());
        self.index.update_after_turn(
            &thread_id,
            None,
            p.model.clone(),
            preview_for(&text),
            cwd,
            epoch_ms(),
        );
        self.persist_index()?;
        match &self.config.mode {
            crate::config::HermesMode::Api { .. } => {
                self.dispatch_turn_api(ctx, &thread_id, &turn_id, &session_id, &p)
                    .await
            }
            crate::config::HermesMode::Auto { .. } => match self.api_client.capabilities().await {
                Ok(capabilities) if capabilities_support_runs(&capabilities) => {
                    self.dispatch_turn_api(ctx, &thread_id, &turn_id, &session_id, &p)
                        .await
                }
                Ok(_) => {
                    let message = "The authenticated Hermes gateway is missing required Runs API lifecycle capabilities. Upgrade Hermes Agent and retry setup.".to_string();
                    self.emit_turn_completed(
                        ctx,
                        &thread_id,
                        &turn_id,
                        None,
                        Some(message.clone()),
                    )
                    .await;
                    error_response(-32603, &message)
                }
                Err(error) => {
                    let rpc = api_rpc_error("Hermes authenticated capability check failed", &error);
                    self.emit_turn_completed(
                        ctx,
                        &thread_id,
                        &turn_id,
                        None,
                        Some(rpc.message.clone()),
                    )
                    .await;
                    Err(rpc)
                }
            },
            crate::config::HermesMode::Cli { .. } => {
                let message = "Hermes CLI one-shot mode does not expose a reliable session identifier and cannot provide stateful Learnfold threads. Enable the authenticated Hermes gateway with the one-command setup prompt.".to_string();
                self.emit_turn_completed(ctx, &thread_id, &turn_id, None, Some(message.clone()))
                    .await;
                error_response(-32603, &message)
            }
        }
    }

    async fn handle_turn_steer(&self, _ctx: &Conn, _params: Value) -> Result<Value, JsonRpcError> {
        Ok(json!({}))
    }

    async fn handle_turn_interrupt(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let p: TurnInterruptParams = serde_json::from_value(params)
            .map_err(|error| rpc_error(-32602, format!("Invalid params: {error}")))?;
        let active = self
            .state
            .get(&p.thread_id)
            .ok_or_else(|| rpc_error(-32602, "no active Hermes turn"))?;
        if active.turn_id != p.turn_id {
            return error_response(-32602, "turnId does not match the active Hermes turn");
        }
        let run_id = active
            .run_id
            .ok_or_else(|| rpc_error(-32602, "Hermes run is still launching"))?;
        self.api_client
            .stop_run(&run_id)
            .await
            .map_err(|error| api_rpc_error("Hermes stop failed", &error))?;
        // `/stop` acknowledges `stopping`, not terminal completion. Keep the
        // active mapping and confirm Hermes' authoritative terminal state.
        for _ in 0..30 {
            let status = self
                .api_client
                .run_status(&run_id)
                .await
                .map_err(|error| api_rpc_error("Hermes stop reconciliation failed", &error))?;
            if status.is_terminal() {
                return to_value(TurnInterruptResponse::default());
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
        error_response(
            -32603,
            "Hermes accepted the stop request but did not reach a terminal state within 7.5 seconds",
        )
    }

    async fn handle_review_start(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        error_response(
            -32601,
            "review/start is not supported by the Hermes backend",
        )
    }
}

impl HermesBridge {
    async fn handle_model_list(&self, _ctx: &Conn, _params: Value) -> Result<Value, JsonRpcError> {
        to_value(ModelListResponse {
            data: vec![alleycat_codex_proto::model::Model {
                id: "hermes-agent".to_string(),
                model: "hermes-agent".to_string(),
                upgrade: None,
                upgrade_info: None,
                availability_nux: None,
                display_name: "Hermes Agent".to_string(),
                description: "Hermes Agent via Alleycat bridge".to_string(),
                hidden: false,
                supported_reasoning_efforts: vec![
                    alleycat_codex_proto::model::ReasoningEffortOption {
                        reasoning_effort: ReasoningEffort::Medium,
                        description: "Default Hermes reasoning effort".to_string(),
                    },
                ],
                default_reasoning_effort: ReasoningEffort::Medium,
                input_modalities: vec![json!("text")],
                supports_personality: false,
                additional_speed_tiers: vec![],
                service_tiers: vec![],
                is_default: true,
            }],
            next_cursor: None,
        })
    }

    async fn handle_account_read(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(GetAccountResponse {
            account: Some(Account::ApiKey {}),
            requires_openai_auth: false,
        })
    }

    async fn handle_account_rate_limits_read(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(GetAccountRateLimitsResponse::default())
    }

    async fn handle_account_login_start(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(LoginAccountResponse::ApiKey {})
    }

    async fn handle_account_login_cancel(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(CancelLoginAccountResponse {
            status: CancelLoginAccountStatus::NotFound,
        })
    }

    async fn handle_account_logout(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(LogoutAccountResponse::default())
    }

    async fn handle_config_read(&self, _ctx: &Conn, _params: Value) -> Result<Value, JsonRpcError> {
        to_value(ConfigReadResponse {
            config: json!({"model_provider": "hermes-agent", "model": "hermes-agent"}),
            origins: Default::default(),
            layers: None,
        })
    }

    async fn handle_config_value_write(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let file_path = params
            .get("filePath")
            .and_then(Value::as_str)
            .unwrap_or("hermes-bridge")
            .to_string();
        to_value(ConfigWriteResponse {
            status: WriteStatus::Ok,
            version: epoch_ms().to_string(),
            file_path,
            overridden_metadata: None,
        })
    }

    async fn handle_config_batch_write(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        let file_path = params
            .get("filePath")
            .and_then(Value::as_str)
            .unwrap_or("hermes-bridge")
            .to_string();
        to_value(ConfigWriteResponse {
            status: WriteStatus::Ok,
            version: epoch_ms().to_string(),
            file_path,
            overridden_metadata: None,
        })
    }

    async fn handle_config_requirements_read(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(ConfigRequirementsReadResponse::default())
    }

    async fn handle_mcp_server_status_list(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(ListMcpServerStatusResponse::default())
    }

    async fn handle_config_mcp_server_reload(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(McpServerRefreshResponse::default())
    }

    async fn handle_mcp_server_oauth_login(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(McpServerOauthLoginResponse {
            authorization_url: String::new(),
        })
    }

    async fn handle_skills_list(&self, _ctx: &Conn, _params: Value) -> Result<Value, JsonRpcError> {
        to_value(SkillsListResponse { data: vec![] })
    }

    async fn handle_skills_remote_list(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(SkillsListResponse { data: vec![] })
    }

    async fn handle_skills_remote_export(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        Ok(json!({}))
    }

    async fn handle_skills_config_write(
        &self,
        _ctx: &Conn,
        params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(SkillsConfigWriteResponse {
            effective_enabled: params
                .get("enabled")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        })
    }

    async fn handle_command_exec(&self, _ctx: &Conn, params: Value) -> Result<Value, JsonRpcError> {
        let p: CommandExecParams = serde_json::from_value(params)
            .map_err(|e| rpc_error(-32602, format!("Invalid params: {e}")))?;
        if p.command.is_empty() {
            return error_response(-32602, "command/exec requires a non-empty command");
        }
        if p.tty || p.stream_stdin || p.stream_stdout_stderr || p.process_id.is_some() {
            return error_response(
                -32602,
                "command/exec streaming and TTY modes are not supported by the Hermes bridge; use buffered exec",
            );
        }

        let mut cmd = Command::new(&p.command[0]);
        cmd.args(&p.command[1..]);
        if let Some(cwd) = p.cwd {
            cmd.current_dir(cwd);
        }
        if let Some(env) = p.env {
            for (key, value) in env {
                match value {
                    Some(value) => {
                        cmd.env(key, value);
                    }
                    None => {
                        cmd.env_remove(key);
                    }
                }
            }
        }

        let timeout_ms = if p.disable_timeout {
            None
        } else {
            Some(p.timeout_ms.unwrap_or(30_000).clamp(1, 300_000) as u64)
        };
        let output_result = if let Some(timeout_ms) = timeout_ms {
            tokio::time::timeout(Duration::from_millis(timeout_ms), cmd.output())
                .await
                .map_err(|_| rpc_error(-32603, "command/exec timed out"))?
        } else {
            cmd.output().await
        };
        let output = output_result
            .map_err(|e| rpc_error(-32603, format!("command/exec failed to spawn: {e}")))?;
        let mut stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let mut stderr = String::from_utf8_lossy(&output.stderr).to_string();
        if !p.disable_output_cap {
            let cap = p.output_bytes_cap.unwrap_or(1_048_576);
            truncate_string(&mut stdout, cap);
            truncate_string(&mut stderr, cap);
        }
        to_value(CommandExecResponse {
            exit_code: output.status.code().unwrap_or(-1),
            stdout,
            stderr,
        })
    }

    async fn handle_command_exec_write(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(CommandExecWriteResponse::default())
    }

    async fn handle_command_exec_terminate(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(CommandExecTerminateResponse::default())
    }

    async fn handle_command_exec_resize(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(CommandExecResizeResponse::default())
    }

    async fn handle_mock_experimental_method(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        Ok(json!({}))
    }

    async fn handle_experimental_feature_list(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        Ok(json!({ "data": [], "nextCursor": null }))
    }

    async fn handle_collaboration_mode_list(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        Ok(json!({ "data": [] }))
    }

    async fn handle_feedback_upload(
        &self,
        _ctx: &Conn,
        _params: Value,
    ) -> Result<Value, JsonRpcError> {
        to_value(alleycat_codex_proto::account::FeedbackUploadResponse::default())
    }
}

impl HermesBridge {
    async fn dispatch_turn_api(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        session_id: &str,
        params: &TurnStartParams,
    ) -> Result<Value, JsonRpcError> {
        let text = user_text(&params.input);
        let request = CreateRunRequest {
            input: text,
            session_id: Some(session_id.to_string()),
            model: params.model.clone(),
            conversation_history: self.conversation_history(thread_id, turn_id),
        };
        let run = match self.api_client.create_run(request).await {
            Ok(run) => run,
            Err(error) => {
                let rpc = api_rpc_error("Hermes run creation failed", &error);
                self.emit_turn_completed(ctx, thread_id, turn_id, None, Some(rpc.message.clone()))
                    .await;
                return Err(rpc);
            }
        };
        if let Some(ref hermes_session_id) = run.session_id {
            self.index.update_after_turn(
                thread_id,
                Some(hermes_session_id.clone()),
                params.model.clone(),
                None,
                None,
                epoch_ms(),
            );
            self.persist_index()?;
        }
        self.state.insert(
            thread_id.to_string(),
            ActiveTurn {
                turn_id: turn_id.to_string(),
                thread_id: thread_id.to_string(),
                hermes_session_id: session_id.to_string(),
                run_id: Some(run.run_id.clone()),
            },
        );

        let agent_item_id = format!("item_{}", random_hex(8));
        self.emit_agent_started(ctx, thread_id, turn_id, &agent_item_id)
            .await;
        let response_turn = in_progress_turn(turn_id);
        let approval_policy = params
            .approval_policy
            .clone()
            .unwrap_or(AskForApproval::Never);
        let bridge = self.clone();
        let ctx = ctx.clone();
        let thread_id = thread_id.to_string();
        let turn_id = turn_id.to_string();
        tokio::spawn(async move {
            bridge
                .pump_api_events(
                    ctx,
                    thread_id,
                    turn_id,
                    agent_item_id,
                    run.run_id,
                    approval_policy,
                )
                .await;
        });
        to_value(TurnStartResponse {
            turn: response_turn,
        })
    }

    async fn pump_api_events(
        &self,
        ctx: Conn,
        thread_id: String,
        turn_id: String,
        agent_item_id: String,
        run_id: String,
        approval_policy: AskForApproval,
    ) {
        let mut full_text = String::new();
        let mut terminal: Option<PumpTerminal> = None;
        let resp = match self.api_client.events_stream(&run_id).await {
            Ok(resp) => resp,
            Err(error) => {
                let message = api_rpc_error("Hermes event subscription failed", &error).message;
                self.emit_agent_completed(&ctx, &thread_id, &turn_id, &agent_item_id, "")
                    .await;
                self.emit_turn_completed(&ctx, &thread_id, &turn_id, None, Some(message))
                    .await;
                return;
            }
        };
        let mut decoder = crate::sse::SseDecoder::default();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let bytes = match chunk {
                Ok(bytes) => bytes,
                Err(error) => {
                    terminal = Some(PumpTerminal::Failed(format!(
                        "Hermes SSE transport failed: {error}"
                    )));
                    break;
                }
            };
            let events = match decoder.push(&bytes) {
                Ok(events) => events,
                Err(message) => {
                    terminal = Some(PumpTerminal::Failed(message));
                    break;
                }
            };
            for event in events {
                if let Some(outcome) = self
                    .handle_api_event(
                        &ctx,
                        &thread_id,
                        &turn_id,
                        &agent_item_id,
                        &run_id,
                        &approval_policy,
                        &mut full_text,
                        event,
                    )
                    .await
                {
                    terminal = Some(outcome);
                    break;
                }
            }
            if terminal.is_some() {
                break;
            }
        }
        if terminal.is_none() {
            match decoder.finish() {
                Ok(events) => {
                    for event in events {
                        if let Some(outcome) = self
                            .handle_api_event(
                                &ctx,
                                &thread_id,
                                &turn_id,
                                &agent_item_id,
                                &run_id,
                                &approval_policy,
                                &mut full_text,
                                event,
                            )
                            .await
                        {
                            terminal = Some(outcome);
                            break;
                        }
                    }
                }
                Err(message) => terminal = Some(PumpTerminal::Failed(message)),
            }
        }
        if terminal.is_none() {
            terminal = Some(
                self.reconcile_run_terminal(
                    &ctx,
                    &thread_id,
                    &turn_id,
                    &agent_item_id,
                    &run_id,
                    &mut full_text,
                )
                .await,
            );
        }
        self.emit_agent_completed(&ctx, &thread_id, &turn_id, &agent_item_id, &full_text)
            .await;
        match terminal.expect("terminal outcome is set") {
            PumpTerminal::Completed => {
                self.emit_turn_completed(&ctx, &thread_id, &turn_id, Some(&full_text), None)
                    .await;
            }
            PumpTerminal::Failed(message) => {
                self.emit_turn_completed(&ctx, &thread_id, &turn_id, None, Some(message))
                    .await;
            }
            PumpTerminal::Interrupted(message) => {
                self.emit_turn_interrupted(&ctx, &thread_id, &turn_id, message)
                    .await;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_api_event(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        agent_item_id: &str,
        run_id: &str,
        approval_policy: &AskForApproval,
        full_text: &mut String,
        event: HermesEvent,
    ) -> Option<PumpTerminal> {
        if let Some(delta) = event.message_delta() {
            full_text.push_str(&delta);
            self.emit_agent_delta(ctx, thread_id, turn_id, agent_item_id, &delta)
                .await;
            return None;
        }
        if event.event == "approval.request" {
            let choice = if matches!(approval_policy, AskForApproval::Never) {
                Ok("once")
            } else {
                crate::approval::request_client_approval(
                    ctx.notifier(),
                    thread_id,
                    turn_id,
                    &event.data,
                )
                .await
            };
            let choice = match choice {
                Ok(choice) => choice,
                Err(error) => {
                    let _ = self.api_client.resolve_approval(run_id, "deny").await;
                    let _ = self.api_client.stop_run(run_id).await;
                    return Some(PumpTerminal::Failed(format!(
                        "Hermes approval could not be resolved safely: {error}"
                    )));
                }
            };
            let choice = crate::approval::constrain_to_offered_choice(&event.data, choice);
            if let Err(error) = self.api_client.resolve_approval(run_id, &choice).await {
                let _ = self.api_client.stop_run(run_id).await;
                return Some(PumpTerminal::Failed(
                    api_rpc_error("Hermes approval response failed", &error).message,
                ));
            }
            return None;
        }
        if event.is_terminal_success() {
            if full_text.is_empty()
                && let Some(output) = event.data.get("output").and_then(Value::as_str)
            {
                full_text.push_str(output);
                self.emit_agent_delta(ctx, thread_id, turn_id, agent_item_id, output)
                    .await;
            }
            return Some(PumpTerminal::Completed);
        }
        if event.is_cancelled() {
            return Some(PumpTerminal::Interrupted(
                event
                    .terminal_error()
                    .unwrap_or_else(|| "Hermes turn interrupted".to_string()),
            ));
        }
        event
            .terminal_error()
            .map(|error| PumpTerminal::Failed(format!("Hermes run failed: {error}")))
    }

    async fn reconcile_run_terminal(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        agent_item_id: &str,
        run_id: &str,
        full_text: &mut String,
    ) -> PumpTerminal {
        let mut last_status = "unknown".to_string();
        for _ in 0..10 {
            match self.api_client.run_status(run_id).await {
                Ok(status) => {
                    last_status = status.status.clone();
                    if status.is_terminal() {
                        if status.status == "completed" {
                            if full_text.is_empty()
                                && let Some(output) = status.output.as_deref()
                            {
                                full_text.push_str(output);
                                self.emit_agent_delta(
                                    ctx,
                                    thread_id,
                                    turn_id,
                                    agent_item_id,
                                    output,
                                )
                                .await;
                            }
                            return PumpTerminal::Completed;
                        }
                        if status.status == "cancelled" {
                            return PumpTerminal::Interrupted(
                                status
                                    .error_message()
                                    .unwrap_or_else(|| "Hermes turn interrupted".to_string()),
                            );
                        }
                        return PumpTerminal::Failed(
                            status
                                .error_message()
                                .unwrap_or_else(|| "Hermes run failed".to_string()),
                        );
                    }
                }
                Err(error) => {
                    return PumpTerminal::Failed(
                        api_rpc_error("Hermes terminal reconciliation failed", &error).message,
                    );
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        PumpTerminal::Failed(format!(
            "Hermes event stream ended without a terminal event; authoritative run status remained `{last_status}`"
        ))
    }

    async fn emit_user_message(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        input: &[UserInput],
    ) {
        let item_id = format!("item_{}", random_hex(8));
        let item = ThreadItem::UserMessage {
            id: item_id,
            content: input.to_vec(),
        };
        self.push_logged_item(thread_id, turn_id, item.clone());
        let _ = ctx.notifier().send_notification(
            "item/started",
            ItemStartedNotification {
                item: item.clone(),
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                parent_item_id: None,
            },
        );
        let _ = ctx.notifier().send_notification(
            "item/completed",
            ItemCompletedNotification {
                item,
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                parent_item_id: None,
            },
        );
    }

    async fn emit_agent_started(&self, ctx: &Conn, thread_id: &str, turn_id: &str, item_id: &str) {
        let item = ThreadItem::AgentMessage {
            id: item_id.to_string(),
            text: String::new(),
            phase: None,
            memory_citation: None,
        };
        let _ = ctx.notifier().send_notification(
            "item/started",
            ItemStartedNotification {
                item,
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                parent_item_id: None,
            },
        );
    }

    async fn emit_agent_delta(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        item_id: &str,
        delta: &str,
    ) {
        let _ = ctx.notifier().send_notification(
            "item/agentMessage/delta",
            AgentMessageDeltaNotification {
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                item_id: item_id.to_string(),
                delta: delta.to_string(),
                parent_item_id: None,
            },
        );
    }

    async fn emit_agent_completed(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        item_id: &str,
        text: &str,
    ) {
        let item = ThreadItem::AgentMessage {
            id: item_id.to_string(),
            text: text.to_string(),
            phase: None,
            memory_citation: None,
        };
        self.push_logged_item(thread_id, turn_id, item.clone());
        let _ = ctx.notifier().send_notification(
            "item/completed",
            ItemCompletedNotification {
                item,
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                parent_item_id: None,
            },
        );
    }

    async fn emit_turn_completed(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        _text: Option<&str>,
        error: Option<String>,
    ) {
        let status = if error.is_some() {
            TurnStatus::Failed
        } else {
            TurnStatus::Completed
        };
        self.emit_turn_finished(ctx, thread_id, turn_id, status, error)
            .await;
    }

    async fn emit_turn_interrupted(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        message: String,
    ) {
        self.emit_turn_finished(
            ctx,
            thread_id,
            turn_id,
            TurnStatus::Interrupted,
            Some(message),
        )
        .await;
    }

    async fn emit_turn_finished(
        &self,
        ctx: &Conn,
        thread_id: &str,
        turn_id: &str,
        status: TurnStatus,
        error: Option<String>,
    ) {
        let turn = Turn {
            id: turn_id.to_string(),
            items: vec![],
            items_view: "full".to_string(),
            status,
            error: error
                .clone()
                .map(|message| alleycat_codex_proto::common::TurnError {
                    message,
                    codex_error_info: None,
                    additional_details: None,
                }),
            started_at: Some(epoch_ms()),
            completed_at: Some(epoch_ms()),
            duration_ms: None,
        };
        self.turns
            .complete_with_status(thread_id, turn_id, status, error, epoch_ms());
        let _ = ctx.notifier().send_notification(
            "turn/completed",
            TurnCompletedNotification {
                thread_id: thread_id.to_string(),
                turn,
            },
        );
        self.state.remove(thread_id);
    }
}
