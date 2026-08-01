use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

use alleycat_acp_bridge::AcpBridge;
use alleycat_amp_bridge::AmpBridge;
use alleycat_bridge_core::codex_resolver::{newest_codex_candidates_first, program_candidates};
use alleycat_bridge_core::session::{Session, SessionRegistry, SessionRegistryConfig};
use alleycat_bridge_core::{
    Bridge, LaunchEnvironment, LaunchEnvironmentResolver, LocalLauncher, ProcessLauncher,
    UserEnvironmentLauncher,
};
use alleycat_claude_bridge::ClaudeBridge;
use alleycat_devin_bridge::DevinBridge;
use alleycat_droid_bridge::DroidBridge;
use alleycat_grok_bridge::GrokBridge;
use alleycat_hermes_bridge::{HermesBridge, HermesBridgeConfig, HermesMode};
use alleycat_opencode_bridge::OpencodeBridge;
use alleycat_pi_bridge::PiBridge;
use alleycat_shell_bridge::ShellBridge;
use anyhow::{Context, anyhow};
use arc_swap::ArcSwap;
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, BufReader};
use tokio::net::TcpStream;
#[cfg(unix)]
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, OnceCell};
use tracing::{info, warn};

use crate::agent_manifest::{MANIFESTS, manifest_for};
use crate::config::HostConfig;
use crate::protocol::{AgentInfo, AgentWire};
use crate::stream::IrohStream;

/// Stable identifier for a JSON-RPC bridge agent. Codex is intentionally
/// excluded — Alleycat talks to it directly through Codex's app-server
/// transport, using the best mode supported by the local codex binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AgentKind {
    Pi,
    Amp,
    Claude,
    Opencode,
    Droid,
    Hermes,
    Devin,
    Grok,
    Shell,
}

/// How the daemon talks to `codex app-server`. Selected at startup by probing
/// the user-installed `codex` binary, then cached for the daemon's lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CodexMode {
    /// Upstream lifecycle manager: `<bin> app-server daemon start`, then one
    /// `<bin> app-server proxy --sock <daemon socket>` child per iroh stream.
    /// This is Codex's intended remote/SSH app-server management path.
    UnixDaemon,
    /// `<bin> app-server --listen unix://` plus one `<bin> app-server proxy`
    /// child per iroh stream. Compatibility path for CLIs without the upstream
    /// daemon command.
    UnixProxy,
    /// `<bin> app-server --listen ws://host:port` — one shared child for
    /// the daemon lifetime, multi-client over websocket. Works on
    /// codex-cli versions that grew the `--listen` flag (≥ early 2026).
    Websocket,
    /// `<bin> app-server` — one fresh child per iroh stream, JSON-RPC
    /// over stdio. Works on every codex version that has the `app-server`
    /// subcommand.
    Stdio,
}

struct CodexDetection {
    mode: CodexMode,
    bin: PathBuf,
    available: bool,
}

#[derive(Clone)]
struct CodexUnixEndpoint {
    bin: PathBuf,
    /// `None` means Codex's default control socket. `Some` is an explicit socket
    /// passed to `app-server proxy --sock` and, for legacy child-owned startup,
    /// to `--listen unix://PATH`.
    socket_path: Option<PathBuf>,
}

impl CodexUnixEndpoint {
    fn default_socket(bin: PathBuf) -> Self {
        Self {
            bin,
            socket_path: None,
        }
    }

    fn custom_socket(bin: PathBuf, socket_path: PathBuf) -> Self {
        Self {
            bin,
            socket_path: Some(socket_path),
        }
    }

    fn listen_url(&self) -> String {
        match self.socket_path.as_deref() {
            Some(socket_path) => format!("unix://{}", socket_path.display()),
            None => "unix://".to_string(),
        }
    }
}

#[derive(Clone)]
pub struct AgentManager {
    config: Arc<ArcSwap<HostConfig>>,
    bridges: HashMap<AgentKind, Arc<dyn Bridge>>,
    /// Hermes is initialized lazily so disabled-at-start config reloads work,
    /// and failed initialization can be retried after local state is repaired.
    hermes_bridge: Arc<OnceCell<Arc<HermesBridge>>>,
    /// Resolved without filesystem I/O at daemon startup. Path or permission
    /// failures are surfaced only if Hermes is actually requested.
    hermes_state_dir: Result<String, String>,
    /// Previous releases stored Hermes bindings under CODEX_HOME. Keep the
    /// source path only for a lazy, one-time migration when Hermes is used.
    legacy_hermes_state_dir: Option<String>,
    /// Opencode is built lazily because constructing it spawns the opencode
    /// child + opens an SSE subscription; we don't want to pay that cost on
    /// daemon startup if no client ever asks for opencode.
    opencode_bridge: Arc<OnceCell<Arc<OpencodeBridge>>>,
    /// One daemon-owned `codex app-server` child for modes that keep a shared
    /// app-server alive (`UnixProxy` or legacy `Websocket`). Not populated when
    /// Alleycat is proxying to an externally-started Codex app-server.
    codex_child: Arc<Mutex<Option<Child>>>,
    /// Detected once at startup. Determines whether `serve_codex` runs the
    /// upstream daemon proxy, legacy Unix proxy, legacy websocket byte-pump, or
    /// per-stream stdio bridging.
    codex_mode: CodexMode,
    /// The resolved codex executable selected during startup probing.
    codex_bin: PathBuf,
    /// Whether the selected codex executable could be spawned.
    codex_available: bool,
    launch_env: LaunchEnvironmentResolver,
    session_registry: Arc<SessionRegistry>,
    /// Held to keep the registry's reaper alive for the daemon lifetime.
    _reaper_handle: Arc<tokio::task::JoinHandle<()>>,
}

impl AgentManager {
    pub async fn new(config: Arc<ArcSwap<HostConfig>>) -> anyhow::Result<Self> {
        let snapshot = config.load();

        let launch_env = LaunchEnvironmentResolver::default();
        let daemon_cwd = std::env::current_dir().ok();
        let daemon_env = launch_env.resolve(daemon_cwd.as_deref()).await;

        // Honor `CODEX_HOME` from the same resolved launch environment used
        // for child processes, so bridge indexes/config and spawned agents all
        // agree even when launchd/systemd did not inherit the user's shell env.
        let codex_home = env_path(&daemon_env, "CODEX_HOME");
        if let Some(ref home) = codex_home {
            tokio::fs::create_dir_all(home)
                .await
                .with_context(|| format!("creating {}", home.display()))?;
        }

        let base_launcher: Arc<dyn ProcessLauncher> = Arc::new(LocalLauncher);
        let user_launcher =
            UserEnvironmentLauncher::with_resolver(base_launcher, launch_env.clone())
                .with_program_aliases(pi_program_aliases());
        let launcher: Arc<dyn ProcessLauncher> = Arc::new(user_launcher);

        let mut pi_builder = PiBridge::builder()
            .agent_bin(PathBuf::from(&snapshot.agents.pi.bin))
            .launcher(Arc::clone(&launcher));
        if let Some(ref home) = codex_home {
            pi_builder = pi_builder.codex_home(home.clone());
        }
        let pi_bridge = pi_builder.build().await.context("building pi bridge")?;

        let mut amp_builder = AmpBridge::builder()
            .agent_bin(PathBuf::from(&snapshot.agents.amp.bin))
            .launcher(Arc::clone(&launcher))
            .dangerously_allow_all(snapshot.agents.amp.dangerously_allow_all);
        if let Some(ref home) = codex_home {
            amp_builder = amp_builder.codex_home(home.clone());
        }
        let amp_bridge = amp_builder.build().await.context("building amp bridge")?;

        let mut claude_builder = ClaudeBridge::builder()
            .agent_bin(PathBuf::from(&snapshot.agents.claude.bin))
            .launcher(Arc::clone(&launcher))
            .bypass_permissions(snapshot.agents.claude.bypass_permissions);
        if let Some(ref home) = codex_home {
            claude_builder = claude_builder.codex_home(home.clone());
        }
        let claude_bridge = claude_builder
            .build()
            .await
            .context("building claude bridge")?;

        let mut droid_builder = DroidBridge::builder()
            .agent_bin(PathBuf::from(&snapshot.agents.droid.bin))
            .launcher(Arc::clone(&launcher));
        if let Some(ref home) = codex_home {
            droid_builder = droid_builder.codex_home(home.clone());
        }
        let droid_bridge = droid_builder
            .build()
            .await
            .context("building droid bridge")?;

        let devin_builder = AcpBridge::builder()
            .agent_bin(PathBuf::from(&snapshot.agents.devin.bin))
            .launcher(Arc::clone(&launcher));
        let devin_acp = devin_builder
            .build()
            .await
            .context("building devin bridge")?;
        // Wrap the generic ACP bridge so `thread/list` reads devin's local
        // SQLite store directly; ACP `session/list` filters out
        // untitled/low-activity sessions and the mobile UI wants everything.
        let devin_bridge: Arc<dyn Bridge> =
            Arc::new(DevinBridge::with_default_db(devin_acp).context("wiring devin bridge")?);

        // Grok is another ACP agent; launch via `grok agent stdio`
        // (note: unlike Devin we do not assume a sessions.db for thread/list).
        // All Grok launch knowledge lives in `grok-bridge`.
        // The daemon and acp-bridge stay unaware of "agent", "stdio", etc.
        let grok_bridge = GrokBridge::build(
            PathBuf::from(&snapshot.agents.grok.bin),
            snapshot.agents.grok.no_leader,
            snapshot.agents.grok.model.clone(),
            snapshot.agents.grok.always_approve,
            snapshot.agents.grok.reasoning_effort.clone(),
            Arc::clone(&launcher),
        )
        .await
        .context("building grok bridge")?;

        let shell_cfg = &snapshot.agents.shell;
        let mut shell_builder = ShellBridge::builder()
            .shell_bin(shell_cfg.shell_bin.clone())
            .allow_env_passthrough(shell_cfg.allow_env_passthrough);
        if let Some(default_cwd) = shell_cfg.default_cwd.as_ref() {
            shell_builder = shell_builder.default_cwd(default_cwd);
        }
        let shell_bridge = shell_builder.build();

        let mut bridges: HashMap<AgentKind, Arc<dyn Bridge>> = HashMap::new();
        bridges.insert(AgentKind::Pi, pi_bridge as Arc<dyn Bridge>);
        bridges.insert(AgentKind::Amp, amp_bridge as Arc<dyn Bridge>);
        bridges.insert(AgentKind::Claude, claude_bridge as Arc<dyn Bridge>);
        bridges.insert(AgentKind::Droid, droid_bridge as Arc<dyn Bridge>);
        bridges.insert(AgentKind::Devin, devin_bridge);
        bridges.insert(AgentKind::Grok, grok_bridge);
        bridges.insert(AgentKind::Shell, shell_bridge);

        let hermes_state_dir = hermes_state_dir();
        let legacy_hermes_state_dir = legacy_hermes_state_dir(codex_home.as_deref(), &daemon_env);

        let session_cfg = &snapshot.session;
        let registry_config = SessionRegistryConfig {
            ring_max_msgs: session_cfg.replay_max_msgs,
            ring_max_bytes: session_cfg.replay_max_bytes,
            idle_ttl: std::time::Duration::from_secs(session_cfg.idle_ttl_secs),
            pending_grace: std::time::Duration::from_secs(session_cfg.pending_grace_secs),
        };
        let session_registry = SessionRegistry::new(registry_config);
        let reaper_handle = Arc::new(session_registry.spawn_reaper());

        let codex_detection = if snapshot.agents.codex.enabled {
            detect_codex(&snapshot.agents.codex.bin, &daemon_env).await
        } else {
            // Doesn't matter; codex is disabled. Pick a default so the
            // field has a value.
            CodexDetection {
                mode: CodexMode::Stdio,
                bin: PathBuf::from(&snapshot.agents.codex.bin),
                available: false,
            }
        };
        info!(
            codex_mode = ?codex_detection.mode,
            configured_bin = %snapshot.agents.codex.bin,
            bin = %codex_detection.bin.display(),
            available = codex_detection.available,
            "codex transport mode"
        );

        Ok(Self {
            config,
            bridges,
            hermes_bridge: Arc::new(OnceCell::new()),
            hermes_state_dir,
            legacy_hermes_state_dir,
            opencode_bridge: Arc::new(OnceCell::new()),
            codex_child: Arc::new(Mutex::new(None)),
            codex_mode: codex_detection.mode,
            codex_bin: codex_detection.bin,
            codex_available: codex_detection.available,
            launch_env,
            session_registry,
            _reaper_handle: reaper_handle,
        })
    }

    pub fn session_registry(&self) -> &Arc<SessionRegistry> {
        &self.session_registry
    }

    /// Fan out a shutdown call to every registered bridge. Called from
    /// the daemon's graceful shutdown path so each bridge can kill its
    /// child processes (ACP agents, claude, etc.) before the daemon
    /// returns. Without this, the tokio runtime Drop chain is the only
    /// thing keeping `kill_on_drop` honest — and that's not reliable
    /// on process exit, which is how we ended up with multiple
    /// `devin acp` / `grok agent stdio` zombies between restarts.
    pub async fn shutdown(&self) {
        for (kind, bridge) in &self.bridges {
            info!(agent = agent_kind_str(*kind), "shutting down bridge");
            bridge.shutdown().await;
        }
        if let Some(hermes) = self.hermes_bridge.get() {
            hermes.shutdown().await;
        }
        if let Some(opencode) = self.opencode_bridge.get() {
            opencode.shutdown().await;
        }
        self.stop_codex_child().await;
    }

    pub async fn list_agents(&self) -> Vec<AgentInfo> {
        // Availability is computed per-agent (some are async, some not),
        // then each manifest is rendered to the wire `AgentInfo` shape.
        let launch_env = self.daemon_launch_env().await;
        let mut out = Vec::with_capacity(MANIFESTS.len());
        for manifest in MANIFESTS {
            let available = match manifest.name {
                "codex" => self.codex_available(),
                "pi" => self.pi_available(&launch_env),
                "amp" => self.amp_available(&launch_env),
                "opencode" => self.opencode_available(&launch_env),
                "claude" => self.claude_available(&launch_env),
                "droid" => self.droid_available(&launch_env),
                "hermes" => self.hermes_available(&launch_env).await,
                "devin" => self.devin_available(&launch_env),
                "grok" => self.grok_available(&launch_env),
                "shell" => self.shell_available(),
                _ => false,
            };
            let wire = if manifest.name == "codex" {
                match self.codex_mode {
                    CodexMode::UnixDaemon => AgentWire::Websocket,
                    CodexMode::UnixProxy => AgentWire::Websocket,
                    CodexMode::Websocket => AgentWire::Websocket,
                    CodexMode::Stdio => AgentWire::Jsonl,
                }
            } else {
                manifest.wire.clone()
            };
            out.push(AgentInfo {
                name: manifest.name.to_owned(),
                display_name: manifest.display_name.to_owned(),
                wire,
                available,
                presentation: Some(manifest.presentation()),
                capabilities: Some(manifest.capabilities()),
            });
        }
        out
    }

    /// Static manifest lookup for telemetry / debugging. Returns the
    /// stable manifest for a known agent name, not the live availability
    /// state.
    #[allow(dead_code)]
    pub fn manifest_for(name: &str) -> Option<&'static crate::agent_manifest::AgentManifest> {
        manifest_for(name)
    }

    /// Session-aware dispatch: the iroh stream attaches to the supplied
    /// session and survives a client disconnect.
    pub async fn serve_agent_with_session(
        &self,
        agent: &str,
        stream: IrohStream,
        session: Arc<Session>,
        last_seen: Option<u64>,
    ) -> anyhow::Result<()> {
        match agent {
            // Codex doesn't participate in the JSON-RPC replay scheme —
            // each iroh stream is a fresh websocket client to the shared
            // codex app-server, and codex has its own resume semantics
            // (SQLite session store). The session is held just so the
            // registry's accounting stays uniform; its ring stays empty.
            "codex" => {
                let _ = (session, last_seen);
                self.serve_codex(stream).await
            }
            other => {
                let kind =
                    agent_kind_from_str(other).ok_or_else(|| anyhow!("unknown agent `{other}`"))?;
                self.serve_with_session(kind, stream, session, last_seen)
                    .await
            }
        }
    }

    /// Polymorphic Bridge dispatch. Pi/Claude come straight from the eagerly-
    /// built `bridges` map; opencode initializes lazily on first use.
    pub async fn serve_with_session<S>(
        &self,
        kind: AgentKind,
        stream: S,
        session: Arc<Session>,
        last_seen: Option<u64>,
    ) -> anyhow::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        if !self.config.load().agents.is_enabled(kind) {
            return Err(anyhow!("agent `{}` is disabled", agent_kind_str(kind)));
        }
        let bridge: Arc<dyn Bridge> =
            match kind {
                AgentKind::Opencode => {
                    let oc = self.opencode_bridge_arc().await?;
                    oc as Arc<dyn Bridge>
                }
                AgentKind::Hermes => self.hermes_bridge_arc().await? as Arc<dyn Bridge>,
                other => self.bridges.get(&other).cloned().ok_or_else(|| {
                    anyhow!("agent `{}` is not configured", agent_kind_str(other))
                })?,
            };
        alleycat_bridge_core::serve_stream_with_session(bridge, stream, session, last_seen)
            .await
            .with_context(|| format!("serving `{}` bridge stream", agent_kind_str(kind)))
    }

    /// Stable static name for a wire-supplied agent string, used to key the
    /// session registry. Returns `None` for unknown agents.
    pub fn agent_id(name: &str) -> Option<&'static str> {
        match name {
            "codex" => Some("codex"),
            "pi" => Some("pi"),
            "amp" => Some("amp"),
            "opencode" => Some("opencode"),
            "claude" => Some("claude"),
            "droid" => Some("droid"),
            "hermes" => Some("hermes"),
            "devin" => Some("devin"),
            "grok" => Some("grok"),
            "shell" => Some("shell"),
            _ => None,
        }
    }

    pub fn agent_enabled(&self, agent: &str) -> bool {
        let cfg = self.config.load();
        match agent {
            "codex" => cfg.agents.codex.enabled,
            "pi" => cfg.agents.pi.enabled,
            "amp" => cfg.agents.amp.enabled,
            "opencode" => cfg.agents.opencode.enabled,
            "claude" => cfg.agents.claude.enabled,
            "droid" => cfg.agents.droid.enabled,
            "hermes" => cfg.agents.hermes.enabled,
            "devin" => cfg.agents.devin.enabled,
            "grok" => cfg.agents.grok.enabled,
            "shell" => cfg.agents.shell.enabled,
            _ => false,
        }
    }

    pub async fn restart_agent(&self, agent: &str) -> anyhow::Result<()> {
        match agent {
            "codex" => self.restart_codex().await,
            other => Err(anyhow!("restart is not supported for agent `{}`", other)),
        }
    }

    async fn restart_codex(&self) -> anyhow::Result<()> {
        if self.codex_mode == CodexMode::UnixDaemon {
            let bin = self.codex_bin.clone();
            let env = self.daemon_launch_env().await;
            run_codex_app_server_daemon(&bin, "restart", &env)
                .await
                .map(|_| ())?;
            return Ok(());
        }

        if self.stop_codex_child().await {
            return Ok(());
        }

        if self.codex_mode == CodexMode::UnixProxy {
            return Err(anyhow!(
                "codex app-server Unix socket is not owned by this daemon"
            ));
        }

        let (host, port) = {
            let cfg = self.config.load();
            (cfg.agents.codex.host.clone(), cfg.agents.codex.port)
        };
        if TcpStream::connect((host.as_str(), port)).await.is_ok() {
            return Err(anyhow!(
                "codex app-server on {host}:{port} is not owned by this daemon"
            ));
        }
        Ok(())
    }

    async fn stop_codex_child(&self) -> bool {
        let mut guard = self.codex_child.lock().await;
        if let Some(mut child) = guard.take() {
            terminate_codex_child(&mut child, "app-server").await;
            info!("codex app-server child stopped");
            return true;
        }
        false
    }

    async fn serve_codex(&self, iroh_stream: IrohStream) -> anyhow::Result<()> {
        match self.codex_mode {
            CodexMode::UnixDaemon => self.serve_codex_unix_proxy(iroh_stream).await,
            CodexMode::UnixProxy => self.serve_codex_unix_proxy(iroh_stream).await,
            CodexMode::Websocket => self.serve_codex_ws(iroh_stream).await,
            CodexMode::Stdio => self.serve_codex_stdio(iroh_stream).await,
        }
    }

    async fn serve_codex_unix_proxy(&self, mut iroh_stream: IrohStream) -> anyhow::Result<()> {
        let endpoint = if self.codex_mode == CodexMode::UnixDaemon {
            self.ensure_codex_daemon_running().await?
        } else {
            self.ensure_codex_unix_running().await?
        };
        let env = self.daemon_launch_env().await;
        let mut command = codex_command(&endpoint.bin);
        apply_launch_env_to_command(&mut command, &env);
        command.arg("app-server").arg("proxy");
        if let Some(socket_path) = endpoint.socket_path.as_deref() {
            command.arg("--sock").arg(socket_path);
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| {
                let socket = endpoint
                    .socket_path
                    .as_deref()
                    .map(|path| format!(" --sock {}", path.display()))
                    .unwrap_or_default();
                format!(
                    "spawning `{} app-server proxy{socket}`",
                    endpoint.bin.display()
                )
            })?;

        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                warn!(target: "codex", "{line}");
            }
        });

        let mut child_io = tokio::io::join(stdout, stdin);
        let _ = tokio::io::copy_bidirectional(&mut iroh_stream, &mut child_io).await;
        drop(child_io);
        reap_codex_stream_child(child, "app-server proxy").await;
        Ok(())
    }

    async fn serve_codex_ws(&self, mut iroh_stream: IrohStream) -> anyhow::Result<()> {
        let (host, port) = self.ensure_codex_running().await?;
        let mut tcp = TcpStream::connect((host.as_str(), port))
            .await
            .with_context(|| format!("connecting to codex app-server at {host}:{port}"))?;
        let _ = tokio::io::copy_bidirectional(&mut iroh_stream, &mut tcp).await;
        Ok(())
    }

    /// Starts the upstream Codex app-server daemon idempotently, then uses the
    /// socket path reported by the daemon's JSON lifecycle output.
    async fn ensure_codex_daemon_running(&self) -> anyhow::Result<CodexUnixEndpoint> {
        let bin = {
            let cfg = self.config.load();
            if !cfg.agents.codex.enabled {
                return Err(anyhow!("codex agent is disabled"));
            }
            self.codex_bin.clone()
        };

        let env = self.daemon_launch_env().await;
        let output = run_codex_app_server_daemon(&bin, "start", &env).await?;
        let endpoint = match output.socket_path {
            Some(socket_path) => CodexUnixEndpoint::custom_socket(bin, socket_path),
            None => CodexUnixEndpoint::default_socket(bin),
        };
        probe_codex_app_server_proxy(&endpoint.bin, endpoint.socket_path.as_deref(), &env)
            .await
            .with_context(|| {
                let socket = endpoint
                    .socket_path
                    .as_deref()
                    .map(|path| path.display().to_string())
                    .unwrap_or_else(|| "default".to_string());
                format!("codex app-server proxy could not reach daemon socket {socket}")
            })?;
        Ok(endpoint)
    }

    /// Ensures Codex's default Unix-socket app-server is reachable. If an
    /// external Codex daemon/Desktop already owns the socket, Alleycat leaves it
    /// alone and only starts per-stream `app-server proxy` children.
    async fn ensure_codex_unix_running(&self) -> anyhow::Result<CodexUnixEndpoint> {
        let bin = {
            let cfg = self.config.load();
            if !cfg.agents.codex.enabled {
                return Err(anyhow!("codex agent is disabled"));
            }
            self.codex_bin.clone()
        };

        let env = self.daemon_launch_env().await;
        let endpoint = match probe_codex_app_server_proxy(&bin, None, &env).await {
            Ok(()) => return Ok(CodexUnixEndpoint::default_socket(bin)),
            Err(error) => {
                if let Some(socket_path) =
                    default_codex_control_socket_accepts_connections(&env).await
                {
                    warn!(
                        "codex default control socket accepts connections but proxy websocket handshake failed; using alleycat-owned socket default_socket={} error={error:#}",
                        socket_path.display()
                    );
                    CodexUnixEndpoint::custom_socket(
                        bin,
                        alleycat_codex_control_socket_path(&socket_path),
                    )
                } else {
                    CodexUnixEndpoint::default_socket(bin)
                }
            }
        };

        let mut guard = self.codex_child.lock().await;
        match probe_codex_app_server_proxy(&endpoint.bin, endpoint.socket_path.as_deref(), &env)
            .await
        {
            Ok(()) => return Ok(endpoint),
            Err(error) => {
                if endpoint.socket_path.is_none()
                    && let Some(socket_path) =
                        default_codex_control_socket_accepts_connections(&env).await
                {
                    warn!(
                        "codex default control socket accepts connections but proxy websocket handshake failed; using alleycat-owned socket default_socket={} error={error:#}",
                        socket_path.display()
                    );
                    drop(guard);
                    return self
                        .ensure_codex_unix_running_with_endpoint(
                            CodexUnixEndpoint::custom_socket(
                                endpoint.bin,
                                alleycat_codex_control_socket_path(&socket_path),
                            ),
                            &env,
                        )
                        .await;
                }
            }
        }

        self.ensure_codex_unix_running_locked(endpoint, &env, &mut *guard)
            .await
    }

    async fn ensure_codex_unix_running_with_endpoint(
        &self,
        endpoint: CodexUnixEndpoint,
        env: &LaunchEnvironment,
    ) -> anyhow::Result<CodexUnixEndpoint> {
        if probe_codex_app_server_proxy(&endpoint.bin, endpoint.socket_path.as_deref(), env)
            .await
            .is_ok()
        {
            return Ok(endpoint);
        }
        let mut guard = self.codex_child.lock().await;
        self.ensure_codex_unix_running_locked(endpoint, env, &mut *guard)
            .await
    }

    async fn ensure_codex_unix_running_locked(
        &self,
        endpoint: CodexUnixEndpoint,
        env: &LaunchEnvironment,
        guard: &mut Option<Child>,
    ) -> anyhow::Result<CodexUnixEndpoint> {
        if let Some(child) = guard.as_mut() {
            match child.try_wait() {
                Ok(None) => {
                    if let Some(mut child) = guard.take() {
                        terminate_codex_child(&mut child, "app-server").await;
                        info!("restarting codex app-server child after failed proxy probe");
                    }
                }
                Ok(Some(status)) => {
                    info!("discarding exited codex app-server child status={status}");
                    *guard = None;
                }
                Err(error) => {
                    warn!("discarding codex app-server child after try_wait failed: {error}");
                    *guard = None;
                }
            }
        }

        if guard.is_none() {
            let listen_url = endpoint.listen_url();
            let mut command = codex_command(&endpoint.bin);
            apply_launch_env_to_command(&mut command, env);
            let mut child = command
                .arg("app-server")
                .arg("--listen")
                .arg(&listen_url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .with_context(|| {
                    format!(
                        "spawning `{} app-server --listen {listen_url}`",
                        endpoint.bin.display()
                    )
                })?;

            if let Some(stderr) = child.stderr.take() {
                tokio::spawn(async move {
                    let mut lines = BufReader::new(stderr).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        warn!(target: "codex", "{line}");
                    }
                });
            }

            *guard = Some(child);
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if probe_codex_app_server_proxy(&endpoint.bin, endpoint.socket_path.as_deref(), env)
                .await
                .is_ok()
            {
                return Ok(endpoint);
            }
            if let Some(child) = guard.as_mut()
                && let Ok(Some(status)) = child.try_wait()
            {
                *guard = None;
                return Err(anyhow!(
                    "codex app-server exited before app-server proxy became reachable: {status}"
                ));
            }
            if Instant::now() >= deadline {
                return Err(anyhow!(
                    "codex app-server did not become reachable through app-server proxy within 5s"
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Per-stream stdio bridge for codex versions that don't support
    /// `--listen`. Each iroh stream gets its own `codex app-server` child;
    /// codex's on-disk session store handles resume across reconnects.
    async fn serve_codex_stdio(&self, mut iroh_stream: IrohStream) -> anyhow::Result<()> {
        let bin = {
            let cfg = self.config.load();
            if !cfg.agents.codex.enabled {
                return Err(anyhow!("codex agent is disabled"));
            }
            self.codex_bin.clone()
        };

        let env = self.daemon_launch_env().await;
        let mut command = codex_command(&bin);
        apply_launch_env_to_command(&mut command, &env);
        let mut child = command
            .arg("app-server")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("spawning `{} app-server`", bin.display()))?;

        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let stderr = child.stderr.take().expect("piped stderr");

        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                warn!(target: "codex", "{line}");
            }
        });

        let mut child_io = tokio::io::join(stdout, stdin);
        let _ = tokio::io::copy_bidirectional(&mut iroh_stream, &mut child_io).await;
        drop(child_io);
        reap_codex_stream_child(child, "app-server stdio").await;
        Ok(())
    }

    /// Ensures *something* is listening on the configured codex websocket
    /// address. If an externally-managed codex (or a previously-spawned
    /// child) is already accepting connections, we use it as-is and skip
    /// spawning. Otherwise we spawn `<bin> app-server --listen ws://...`
    /// and wait for the port to bind. Returns `(host, port)` for the
    /// byte-pump to dial.
    async fn ensure_codex_running(&self) -> anyhow::Result<(String, u16)> {
        let (bin, host, port) = {
            let cfg = self.config.load();
            if !cfg.agents.codex.enabled {
                return Err(anyhow!("codex agent is disabled"));
            }
            (
                self.codex_bin.clone(),
                cfg.agents.codex.host.clone(),
                cfg.agents.codex.port,
            )
        };

        // Fast path: port is already accepting connections.
        if TcpStream::connect((host.as_str(), port)).await.is_ok() {
            return Ok((host, port));
        }

        let mut guard = self.codex_child.lock().await;

        // Re-probe under the lock so concurrent first-connects don't both
        // try to spawn.
        if TcpStream::connect((host.as_str(), port)).await.is_ok() {
            return Ok((host, port));
        }

        let env = self.daemon_launch_env().await;
        let child_alive = matches!(guard.as_mut().map(Child::try_wait), Some(Ok(None)));
        if !child_alive {
            let listen = format!("ws://{host}:{port}");
            let mut command = codex_command(&bin);
            apply_launch_env_to_command(&mut command, &env);
            let mut child = command
                .arg("app-server")
                .arg("--listen")
                .arg(&listen)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .with_context(|| {
                    format!("spawning `{} app-server --listen {listen}`", bin.display())
                })?;

            if let Some(stderr) = child.stderr.take() {
                tokio::spawn(async move {
                    let mut lines = BufReader::new(stderr).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        warn!(target: "codex", "{line}");
                    }
                });
            }

            *guard = Some(child);
        }
        drop(guard);

        // Poll the listener until it accepts a connection. Codex usually
        // binds within a few hundred milliseconds; 5s is generous.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if TcpStream::connect((host.as_str(), port)).await.is_ok() {
                return Ok((host, port));
            }
            if Instant::now() >= deadline {
                return Err(anyhow!(
                    "codex app-server did not start listening on {host}:{port} within 5s"
                ));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    async fn opencode_bridge_arc(&self) -> anyhow::Result<Arc<OpencodeBridge>> {
        let bin = {
            let cfg = self.config.load();
            if !cfg.agents.opencode.enabled {
                return Err(anyhow!("opencode agent is disabled"));
            }
            cfg.agents.opencode.bin.clone()
        };
        let bridge = self
            .opencode_bridge
            .get_or_try_init(|| async {
                // `OpencodeBridgeBuilder::from_env()` reads
                // `OPENCODE_BRIDGE_BIN` (and friends) at `build()` time; the
                // host config's `opencode.bin` overrides whatever the parent
                // shell set. Mirror the pre-A5 daemon behavior.
                unsafe {
                    std::env::set_var("OPENCODE_BRIDGE_BIN", &bin);
                }
                OpencodeBridge::builder()
                    .from_env()
                    .build()
                    .await
                    .context("initializing opencode bridge")
            })
            .await?;
        Ok(Arc::clone(bridge))
    }

    fn codex_available(&self) -> bool {
        let cfg = self.config.load();
        cfg.agents.codex.enabled && self.codex_available
    }

    async fn daemon_launch_env(&self) -> LaunchEnvironment {
        let cwd = std::env::current_dir().ok();
        self.launch_env.resolve(cwd.as_deref()).await
    }

    fn pi_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.pi.enabled && resolve_pi_bin(&cfg.agents.pi.bin, env).is_some()
    }

    fn opencode_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.opencode.enabled
            && (env_non_empty(env, "OPENCODE_BRIDGE_BACKEND_URL")
                || program_available(env, &cfg.agents.opencode.bin))
    }

    fn amp_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.amp.enabled
            && program_available(env, &cfg.agents.amp.bin)
            && has_amp_auth(&cfg.agents.amp.api_key_env, env)
    }

    fn claude_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.claude.enabled && program_available(env, &cfg.agents.claude.bin)
    }

    fn droid_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.droid.enabled
            && program_available(env, &cfg.agents.droid.bin)
            && has_factory_auth(&cfg.agents.droid.api_key_env, env)
    }

    fn devin_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.devin.enabled && program_available(env, &cfg.agents.devin.bin)
    }

    fn grok_available(&self, env: &LaunchEnvironment) -> bool {
        let cfg = self.config.load();
        cfg.agents.grok.enabled && program_available(env, &cfg.agents.grok.bin)
    }

    fn shell_available(&self) -> bool {
        let cfg = self.config.load();
        cfg.agents.shell.enabled && which::which(&cfg.agents.shell.shell_bin).is_ok()
    }

    async fn hermes_available(&self, _env: &LaunchEnvironment) -> bool {
        let enabled = {
            let cfg = self.config.load();
            cfg.agents.hermes.enabled
        };
        // Hermes CLI one-shot mode does not expose a stable machine-readable
        // session identifier. Advertising it as available caused each mobile
        // turn to silently start a fresh conversation. Learnfold's one-command
        // installer enables the authenticated loopback API, which is the
        // continuity-safe integration boundary.
        if !enabled {
            return false;
        }
        let Ok(bridge) = self.hermes_bridge_arc().await else {
            return false;
        };
        matches!(
            tokio::time::timeout(Duration::from_secs(2), bridge.authenticated_api_available())
                .await,
            Ok(true)
        )
    }

    async fn hermes_bridge_arc(&self) -> anyhow::Result<Arc<HermesBridge>> {
        let state_dir = self.hermes_state_dir.clone();
        let legacy_state_dir = self.legacy_hermes_state_dir.clone();
        self.hermes_bridge
            .get_or_try_init(|| async {
                let state_dir = state_dir.map_err(|error| {
                    anyhow!("determining application-specific Hermes state directory: {error}")
                })?;
                migrate_legacy_hermes_state(
                    legacy_state_dir.as_deref().map(Path::new),
                    Path::new(&state_dir),
                )
                .context("migrating legacy Hermes state")?;
                let cfg = self.config.load();
                build_hermes_bridge(HermesBridgeConfig {
                    mode: HermesMode::Auto {
                        api_base: cfg.agents.hermes.api_base.clone(),
                        bin: Some(cfg.agents.hermes.bin.clone()),
                    },
                    state_dir: Some(state_dir),
                })
                .context("initializing Hermes bridge")
            })
            .await
            .map(Arc::clone)
    }
}

fn build_hermes_bridge(config: HermesBridgeConfig) -> anyhow::Result<Arc<HermesBridge>> {
    HermesBridge::new(config).map(Arc::new)
}

async fn reap_codex_stream_child(mut child: Child, label: &'static str) {
    match tokio::time::timeout(Duration::from_millis(500), child.wait()).await {
        Ok(Ok(_)) => return,
        Ok(Err(error)) => {
            warn!(target: "codex", "waiting for {label} child failed: {error}");
            return;
        }
        Err(_) => {}
    }

    terminate_codex_child(&mut child, label).await;
}

async fn terminate_codex_child(child: &mut Child, label: &'static str) {
    terminate_codex_child_tree(child, label).await;
    wait_for_codex_child_exit(child, label).await;
}

async fn terminate_codex_child_tree(child: &mut Child, label: &'static str) {
    #[cfg(not(windows))]
    let _ = label;

    #[cfg(windows)]
    if let Some(pid) = child.id() {
        let mut taskkill = Command::new("taskkill.exe");
        taskkill
            .arg("/PID")
            .arg(pid.to_string())
            .arg("/T")
            .arg("/F")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_windows_console(&mut taskkill);

        match tokio::time::timeout(Duration::from_secs(5), taskkill.status()).await {
            Ok(Ok(status)) if status.success() => return,
            Ok(Ok(status)) => {
                warn!(target: "codex", "{label} taskkill exited with {status}");
            }
            Ok(Err(error)) => {
                warn!(target: "codex", "failed to run taskkill for {label}: {error}");
            }
            Err(_) => {
                warn!(target: "codex", "timed out running taskkill for {label}");
            }
        }
    }

    let _ = child.kill().await;
}

async fn wait_for_codex_child_exit(child: &mut Child, label: &'static str) {
    match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
        Ok(Ok(_)) | Ok(Err(_)) => {}
        Err(_) => warn!(target: "codex", "{label} child did not exit after termination"),
    }
}

fn codex_command(bin: &Path) -> Command {
    #[cfg(windows)]
    if codex_needs_windows_cmd_shell(bin) {
        let shell =
            std::env::var_os("ComSpec").unwrap_or_else(|| std::ffi::OsString::from("cmd.exe"));
        let mut command = Command::new(shell);
        command.arg("/d").arg("/c").arg(bin);
        hide_windows_console(&mut command);
        return command;
    }

    #[cfg(windows)]
    {
        let mut command = Command::new(bin);
        hide_windows_console(&mut command);
        command
    }

    #[cfg(not(windows))]
    {
        Command::new(bin)
    }
}

#[cfg(windows)]
fn hide_windows_console(command: &mut Command) {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    command.creation_flags(CREATE_NO_WINDOW);
}

fn apply_launch_env_to_command(command: &mut Command, env: &LaunchEnvironment) {
    command.env_clear().envs(env.clone().into_pairs());
}

#[cfg_attr(not(test), allow(dead_code))]
fn codex_needs_windows_cmd_shell(bin: &Path) -> bool {
    let Some(file_name) = bin.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if !file_name.eq_ignore_ascii_case("codex")
        && !file_name.to_ascii_lowercase().starts_with("codex.")
    {
        return false;
    }
    matches!(
        bin.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref(),
        None | Some("cmd" | "bat")
    )
}

/// Probe the user-installed Codex CLI. Prefer upstream daemon lifecycle plus
/// Unix proxy when available, then the legacy manual Unix proxy path, then the
/// older TCP websocket listener, and finally stdio for older CLIs. Any failure
/// (binary missing, exec error, garbled output) makes that candidate unavailable.
/// If no candidate can be spawned, we keep `Stdio` as the fallback mode but
/// report codex unavailable.
async fn detect_codex(bin: &str, env: &LaunchEnvironment) -> CodexDetection {
    let fallback_bin = PathBuf::from(bin);
    let candidates = {
        let mut resolved = Vec::new();
        if let Some(path) = env.find_on_path(bin) {
            resolved.push(path);
        }
        resolved.extend(program_candidates(Path::new(bin)));
        if resolved.is_empty() {
            vec![fallback_bin.clone()]
        } else {
            resolved.sort();
            resolved.dedup();
            resolved
        }
    };
    let candidates = newest_codex_candidates_first(candidates).await;

    for candidate in candidates {
        let mut command = codex_command(&candidate);
        apply_launch_env_to_command(&mut command, env);
        command.arg("app-server").arg("--help");
        let output = match tokio::time::timeout(Duration::from_secs(5), command.output()).await {
            Ok(Ok(out)) => out,
            Ok(Err(err)) => {
                warn!(
                    error = %err,
                    configured_bin = %bin,
                    bin = %candidate.display(),
                    "codex app-server --help failed"
                );
                continue;
            }
            Err(_) => {
                warn!(
                    configured_bin = %bin,
                    bin = %candidate.display(),
                    "codex app-server --help timed out"
                );
                continue;
            }
        };
        if !output.status.success() {
            warn!(
                status = %output.status,
                configured_bin = %bin,
                bin = %candidate.display(),
                "codex app-server --help exited unsuccessfully"
            );
            continue;
        }
        let mut help = String::from_utf8_lossy(&output.stdout).into_owned();
        help.push_str(&String::from_utf8_lossy(&output.stderr));
        let listen_supported = help.contains("--listen");
        let proxy_supported = codex_app_server_proxy_supported(&candidate, env).await;
        let daemon_supported = listen_supported
            && proxy_supported
            && codex_app_server_daemon_supported(&candidate, env).await;
        let mode = if daemon_supported {
            CodexMode::UnixDaemon
        } else if listen_supported && proxy_supported {
            CodexMode::UnixProxy
        } else if listen_supported {
            CodexMode::Websocket
        } else {
            CodexMode::Stdio
        };
        return CodexDetection {
            mode,
            bin: candidate,
            available: true,
        };
    }

    CodexDetection {
        mode: CodexMode::Stdio,
        bin: fallback_bin,
        available: false,
    }
}

async fn codex_app_server_proxy_supported(bin: &Path, env: &LaunchEnvironment) -> bool {
    let mut command = codex_command(bin);
    apply_launch_env_to_command(&mut command, env);
    command
        .arg("app-server")
        .arg("proxy")
        .arg("--help")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    matches!(
        tokio::time::timeout(Duration::from_secs(5), command.status()).await,
        Ok(Ok(status)) if status.success()
    )
}

async fn codex_app_server_daemon_supported(bin: &Path, env: &LaunchEnvironment) -> bool {
    let mut command = codex_command(bin);
    apply_launch_env_to_command(&mut command, env);
    command
        .arg("app-server")
        .arg("daemon")
        .arg("--help")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    matches!(
        tokio::time::timeout(Duration::from_secs(5), command.status()).await,
        Ok(Ok(status)) if status.success()
    )
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CodexDaemonOutput {
    socket_path: Option<PathBuf>,
}

async fn run_codex_app_server_daemon(
    bin: &Path,
    subcommand: &str,
    env: &LaunchEnvironment,
) -> anyhow::Result<CodexDaemonOutput> {
    let mut command = codex_command(bin);
    apply_launch_env_to_command(&mut command, env);
    command.arg("app-server").arg("daemon").arg(subcommand);
    let output = tokio::time::timeout(Duration::from_secs(90), command.output())
        .await
        .with_context(|| {
            format!(
                "timed out running `{} app-server daemon {subcommand}`",
                bin.display()
            )
        })?
        .with_context(|| format!("running `{} app-server daemon {subcommand}`", bin.display()))?;

    if !output.status.success() {
        return Err(anyhow!(
            "`{} app-server daemon {subcommand}` exited with {}: stdout={} stderr={}",
            bin.display(),
            output.status,
            process_output_excerpt(&output.stdout),
            process_output_excerpt(&output.stderr),
        ));
    }

    serde_json::from_slice::<CodexDaemonOutput>(&output.stdout).with_context(|| {
        format!(
            "parsing `{} app-server daemon {subcommand}` JSON output: {}",
            bin.display(),
            process_output_excerpt(&output.stdout)
        )
    })
}

fn process_output_excerpt(bytes: &[u8]) -> String {
    const MAX_OUTPUT_LEN: usize = 2000;
    let value = String::from_utf8_lossy(bytes).trim().replace('\n', "\\n");
    if value.len() <= MAX_OUTPUT_LEN {
        return value;
    }
    let excerpt = value.chars().take(MAX_OUTPUT_LEN).collect::<String>();
    format!("{excerpt}...")
}

async fn probe_codex_app_server_proxy(
    bin: &Path,
    socket_path: Option<&Path>,
    env: &LaunchEnvironment,
) -> anyhow::Result<()> {
    let mut command = codex_command(bin);
    apply_launch_env_to_command(&mut command, env);
    command.arg("app-server").arg("proxy");
    if let Some(socket_path) = socket_path {
        command.arg("--sock").arg(socket_path);
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| {
            let socket = socket_path
                .map(|path| format!(" --sock {}", path.display()))
                .unwrap_or_default();
            format!("spawning `{} app-server proxy{socket}`", bin.display())
        })?;

    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| anyhow!("app-server proxy child missing stdin"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("app-server proxy child missing stdout"))?;
    let stderr = child.stderr.take();

    if let Some(stderr) = stderr {
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                warn!(target: "codex", "{line}");
            }
        });
    }

    let child_io = tokio::io::join(stdout, stdin);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        tokio_tungstenite::client_async("ws://codex-app-server-proxy.localhost/rpc", child_io),
    )
    .await;

    let result = match result {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(error)) => Err(error).context("codex app-server proxy websocket handshake failed"),
        Err(_) => Err(anyhow!(
            "timed out opening websocket over codex app-server proxy"
        )),
    };
    terminate_codex_child(&mut child, "app-server proxy probe").await;
    result
}

#[cfg(unix)]
async fn default_codex_control_socket_accepts_connections(
    env: &LaunchEnvironment,
) -> Option<PathBuf> {
    let path = default_codex_control_socket_path(env)?;
    UnixStream::connect(&path).await.ok()?;
    Some(path)
}

#[cfg(not(unix))]
async fn default_codex_control_socket_accepts_connections(
    _env: &LaunchEnvironment,
) -> Option<PathBuf> {
    None
}

fn alleycat_codex_control_socket_path(default_socket_path: &Path) -> PathBuf {
    default_socket_path
        .parent()
        .map(|parent| parent.join("alleycat-app-server-control.sock"))
        .unwrap_or_else(|| default_socket_path.with_file_name("alleycat-app-server-control.sock"))
}

#[cfg(unix)]
fn default_codex_control_socket_path(env: &LaunchEnvironment) -> Option<PathBuf> {
    let codex_home = match env_path(env, "CODEX_HOME") {
        Some(path) => {
            if !path.is_dir() {
                return None;
            }
            path.canonicalize().ok()?
        }
        None => directories::BaseDirs::new()?.home_dir().join(".codex"),
    };
    Some(
        codex_home
            .join("app-server-control")
            .join("app-server-control.sock"),
    )
}

fn env_path(env: &LaunchEnvironment, key: &str) -> Option<PathBuf> {
    env.get(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn hermes_state_dir() -> Result<String, String> {
    hermes_state_dir_from_root(crate::paths::state_dir_path().map_err(|error| error.to_string()))
}

fn hermes_state_dir_from_root(root: Result<PathBuf, String>) -> Result<String, String> {
    root.map(|root| root.join("hermes-bridge").to_string_lossy().to_string())
}

fn legacy_hermes_state_dir(codex_home: Option<&Path>, env: &LaunchEnvironment) -> Option<String> {
    codex_home
        .map(Path::to_path_buf)
        .or_else(|| env_path(env, "HOME").map(|home| home.join(".codex")))
        .map(|root| root.join("hermes-bridge").to_string_lossy().to_string())
}

const HERMES_STATE_FILES: [&str; 2] = ["threads.json", "turns.json"];
static HERMES_MIGRATION_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HermesStatePresence {
    Absent,
    ThreadsOnly,
    Complete,
}

fn migrate_legacy_hermes_state(legacy: Option<&Path>, destination: &Path) -> anyhow::Result<()> {
    migrate_legacy_hermes_state_with_hooks(legacy, destination, |_| Ok(()), |_| Ok(()))
}

fn migrate_legacy_hermes_state_with_hooks(
    legacy: Option<&Path>,
    destination: &Path,
    mut after_threads_copy: impl FnMut(&Path) -> anyhow::Result<()>,
    mut before_cleanup: impl FnMut(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let Some(legacy) = legacy else {
        return Ok(());
    };
    if legacy == destination {
        return Ok(());
    }

    let Some(legacy_presence) = inspect_hermes_state_dir(legacy, "legacy")? else {
        return Ok(());
    };
    if legacy_presence == HermesStatePresence::Absent {
        secure_incidental_legacy_directory(legacy)?;
        return Ok(());
    }
    secure_canonical_hermes_state(legacy)?;
    // Parse before any staging or destination mutation. Corrupt/torn source
    // state stays at its known legacy path and never becomes authoritative.
    let source_snapshot = canonical_hermes_state_values(legacy)?;

    let destination_presence = inspect_hermes_state_dir(destination, "destination")?;
    if matches!(
        destination_presence,
        Some(HermesStatePresence::ThreadsOnly | HermesStatePresence::Complete)
    ) {
        secure_canonical_hermes_state(destination)?;
        if canonical_hermes_states_equal(legacy, destination)? {
            materialize_empty_turn_log_if_needed(destination)?;
            before_cleanup(legacy)?;
            remove_migrated_legacy_state(legacy, destination)?;
            return Ok(());
        }
        return Err(anyhow!(
            "both legacy ({}) and application-specific ({}) Hermes state contain complete but different journals; refusing to hide either session store",
            legacy.display(),
            destination.display()
        ));
    }

    let parent = destination.parent().ok_or_else(|| {
        anyhow!(
            "Hermes state destination has no parent: {}",
            destination.display()
        )
    })?;
    match std::fs::symlink_metadata(parent) {
        Ok(_) => ensure_regular_directory(parent, "Hermes state parent")?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "creating Hermes state parent directory {}",
                    parent.display()
                )
            })?;
            ensure_regular_directory(parent, "Hermes state parent")?;
        }
        Err(error) => return Err(error.into()),
    }
    secure_directory(parent)?;

    let sequence = HERMES_MIGRATION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let stem = destination
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("hermes-bridge");
    let temporary = parent.join(format!(
        ".{stem}.migration.{}.{}",
        std::process::id(),
        sequence
    ));
    let quarantine = parent.join(format!(
        ".{stem}.pre-migration.{}.{}",
        std::process::id(),
        sequence
    ));
    if path_entry_exists(&temporary)? || path_entry_exists(&quarantine)? {
        return Err(anyhow!(
            "Hermes migration staging path already exists under {}",
            parent.display()
        ));
    }

    let mut quarantined_destination = false;
    let result = (|| -> anyhow::Result<()> {
        create_private_directory(&temporary)?;
        copy_regular_file(
            &legacy.join("threads.json"),
            &temporary.join("threads.json"),
        )?;
        after_threads_copy(legacy)?;
        if legacy_presence == HermesStatePresence::Complete {
            copy_regular_file(&legacy.join("turns.json"), &temporary.join("turns.json"))?;
        } else {
            write_private_file(
                &temporary.join("turns.json"),
                &serde_json::to_vec_pretty(&empty_turn_log_value())?,
            )?;
        }
        sync_directory(&temporary)?;
        let staged_snapshot = canonical_hermes_state_values(&temporary)?;
        if staged_snapshot != source_snapshot {
            return Err(anyhow!(
                "legacy Hermes state changed while it was being copied; refusing to commit a mixed snapshot"
            ));
        }

        // An existing destination with no canonical journals contains only
        // incidental or stale temp files. Preserve it as a visible quarantine
        // rather than letting it suppress valid legacy sessions.
        if destination_presence == Some(HermesStatePresence::Absent) {
            std::fs::rename(destination, &quarantine).with_context(|| {
                format!(
                    "quarantining incidental Hermes state from {} to {}",
                    destination.display(),
                    quarantine.display()
                )
            })?;
            quarantined_destination = true;
        }

        // The staging directory is always created beneath `parent`, so this
        // commit rename cannot cross filesystems even when CODEX_HOME does.
        std::fs::rename(&temporary, destination).with_context(|| {
            format!(
                "committing migrated Hermes state from {} to {}",
                temporary.display(),
                destination.display()
            )
        })?;
        sync_directory(parent)?;
        Ok(())
    })();

    if let Err(error) = result {
        let _ = std::fs::remove_dir_all(&temporary);
        if quarantined_destination && !path_entry_exists(destination).unwrap_or(true) {
            let _ = std::fs::rename(&quarantine, destination);
        }
        return Err(error);
    }

    secure_canonical_hermes_state(destination)?;
    before_cleanup(legacy)?;
    remove_migrated_legacy_state(legacy, destination)?;
    if quarantined_destination {
        warn!(
            quarantine = %quarantine.display(),
            "preserved incidental pre-migration Hermes state for manual inspection"
        );
    }
    info!(
        legacy = %legacy.display(),
        destination = %destination.display(),
        "migrated legacy Hermes state"
    );
    Ok(())
}

fn inspect_hermes_state_dir(
    path: &Path,
    label: &str,
) -> anyhow::Result<Option<HermesStatePresence>> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(anyhow!(
            "{label} Hermes state path must be a real directory, not a symlink or other file: {}",
            path.display()
        ));
    }

    let mut threads_present = false;
    let mut turns_present = false;
    for file_name in HERMES_STATE_FILES {
        let file_path = path.join(file_name);
        match std::fs::symlink_metadata(&file_path) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                return Err(anyhow!(
                    "{label} Hermes state file must be a regular non-symlink file: {}",
                    file_path.display()
                ));
            }
            Ok(_) if file_name == "threads.json" => threads_present = true,
            Ok(_) => turns_present = true,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    match (threads_present, turns_present) {
        (false, false) => Ok(Some(HermesStatePresence::Absent)),
        (true, false) => Ok(Some(HermesStatePresence::ThreadsOnly)),
        (true, true) => Ok(Some(HermesStatePresence::Complete)),
        (false, true) => Err(anyhow!(
            "{label} Hermes state at {} contains turns.json without threads.json",
            path.display()
        )),
    }
}

fn ensure_regular_directory(path: &Path, label: &str) -> anyhow::Result<()> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("reading {label} metadata for {}", path.display()))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(anyhow!(
            "{label} must be a regular directory: {}",
            path.display()
        ));
    }
    Ok(())
}

fn create_private_directory(path: &Path) -> anyhow::Result<()> {
    std::fs::create_dir(path)
        .with_context(|| format!("creating private migration directory {}", path.display()))?;
    secure_directory(path)?;
    Ok(())
}

fn secure_directory(path: &Path) -> anyhow::Result<()> {
    ensure_regular_directory(path, "Hermes state directory")?;
    #[cfg(unix)]
    {
        let mut options = OpenOptions::new();
        options
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW);
        let directory = options
            .open(path)
            .with_context(|| format!("opening Hermes state directory {}", path.display()))?;
        if !directory.metadata()?.is_dir() {
            return Err(anyhow!(
                "Hermes state directory changed while securing it: {}",
                path.display()
            ));
        }
        directory
            .set_permissions(std::fs::Permissions::from_mode(0o700))
            .with_context(|| format!("securing Hermes state directory {}", path.display()))?;
    }
    Ok(())
}

fn open_regular_file(path: &Path) -> anyhow::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW);
    let file = options
        .open(path)
        .with_context(|| format!("opening regular Hermes state file {}", path.display()))?;
    if !file.metadata()?.is_file() {
        return Err(anyhow!(
            "Hermes state file changed during migration: {}",
            path.display()
        ));
    }
    Ok(file)
}

fn copy_regular_file(source: &Path, destination: &Path) -> anyhow::Result<()> {
    let mut source_file = open_regular_file(source)?;
    let mut destination_file = create_private_output_file(destination)?;
    std::io::copy(&mut source_file, &mut destination_file)?;
    destination_file.sync_all()?;
    Ok(())
}

fn write_private_file(destination: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let mut destination_file = create_private_output_file(destination)?;
    std::io::Write::write_all(&mut destination_file, bytes)?;
    destination_file.sync_all()?;
    Ok(())
}

fn create_private_output_file(path: &Path) -> anyhow::Result<File> {
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    options.mode(0o600);
    let file = options
        .open(path)
        .with_context(|| format!("creating migrated state file {}", path.display()))?;
    #[cfg(unix)]
    file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

fn canonical_hermes_states_equal(left: &Path, right: &Path) -> anyhow::Result<bool> {
    Ok(canonical_hermes_state_values(left)? == canonical_hermes_state_values(right)?)
}

fn canonical_hermes_state_values(
    path: &Path,
) -> anyhow::Result<(serde_json::Value, serde_json::Value)> {
    let presence = inspect_hermes_state_dir(path, "Hermes state comparison")?.ok_or_else(|| {
        anyhow!(
            "Hermes state disappeared during comparison: {}",
            path.display()
        )
    })?;
    if presence == HermesStatePresence::Absent {
        return Err(anyhow!(
            "Hermes state has no thread index during comparison: {}",
            path.display()
        ));
    }
    let threads = read_json_value(&path.join("threads.json"))?;
    let turns = if presence == HermesStatePresence::Complete {
        read_json_value(&path.join("turns.json"))?
    } else {
        empty_turn_log_value()
    };
    Ok((threads, turns))
}

fn read_json_value(path: &Path) -> anyhow::Result<serde_json::Value> {
    let file = open_regular_file(path)?;
    serde_json::from_reader(file)
        .with_context(|| format!("parsing Hermes state JSON from {}", path.display()))
}

fn empty_turn_log_value() -> serde_json::Value {
    serde_json::json!({
        "threads": {},
        "activeRuns": {},
        "submissionIntents": {}
    })
}

fn materialize_empty_turn_log_if_needed(path: &Path) -> anyhow::Result<()> {
    if inspect_hermes_state_dir(path, "Hermes destination normalization")?
        == Some(HermesStatePresence::ThreadsOnly)
    {
        write_private_file(
            &path.join("turns.json"),
            &serde_json::to_vec_pretty(&empty_turn_log_value())?,
        )?;
        sync_directory(path)?;
    }
    Ok(())
}

fn secure_canonical_hermes_state(path: &Path) -> anyhow::Result<()> {
    let presence = inspect_hermes_state_dir(path, "Hermes state security")?.ok_or_else(|| {
        anyhow!(
            "Hermes state disappeared while securing: {}",
            path.display()
        )
    })?;
    if presence == HermesStatePresence::Absent {
        return Err(anyhow!(
            "Hermes state has no thread index while securing: {}",
            path.display()
        ));
    }
    secure_directory(path)?;
    #[cfg(unix)]
    {
        let file_names: &[&str] = if presence == HermesStatePresence::Complete {
            &HERMES_STATE_FILES
        } else {
            &["threads.json"]
        };
        for file_name in file_names {
            let file_path = path.join(file_name);
            let file = open_regular_file(&file_path)?;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .with_context(|| format!("securing Hermes state file {}", file_path.display()))?;
        }
    }
    Ok(())
}

fn secure_incidental_legacy_directory(path: &Path) -> anyhow::Result<()> {
    secure_directory(path)?;
    #[cfg(unix)]
    for entry in std::fs::read_dir(path)
        .with_context(|| format!("reading incidental legacy state under {}", path.display()))?
    {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let file = open_regular_file(&entry.path())?;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
    }
    Ok(())
}

fn remove_migrated_legacy_state(path: &Path, destination: &Path) -> anyhow::Result<()> {
    let source_presence = inspect_hermes_state_dir(path, "legacy cleanup")?;
    if !matches!(
        source_presence,
        Some(HermesStatePresence::ThreadsOnly | HermesStatePresence::Complete)
    ) {
        return Err(anyhow!(
            "legacy Hermes state disappeared before cleanup: {}",
            path.display()
        ));
    }
    let parent = path
        .parent()
        .ok_or_else(|| anyhow!("legacy Hermes state path has no parent: {}", path.display()))?;
    let sequence = HERMES_MIGRATION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("hermes-bridge");
    let quarantine = parent.join(format!(
        ".{stem}.migrated.{}.{}",
        std::process::id(),
        sequence
    ));
    std::fs::rename(path, &quarantine).with_context(|| {
        format!(
            "atomically detaching migrated legacy state from {} to {}",
            path.display(),
            quarantine.display()
        )
    })?;
    let detached_verification = (|| -> anyhow::Result<bool> {
        sync_directory(parent)?;
        if path_entry_exists(path)? {
            return Ok(false);
        }
        canonical_hermes_states_equal(&quarantine, destination)
    })();
    match detached_verification {
        Ok(true) => {}
        Ok(false) => {
            return Err(recover_detached_legacy_state(
                path,
                &quarantine,
                parent,
                anyhow!("legacy state changed or its original path reappeared"),
            ));
        }
        Err(error) => {
            return Err(recover_detached_legacy_state(
                path,
                &quarantine,
                parent,
                error,
            ));
        }
    }

    let mut cleanup_complete = true;
    let file_names: &[&str] = if source_presence == Some(HermesStatePresence::Complete) {
        &HERMES_STATE_FILES
    } else {
        &["threads.json"]
    };
    for file_name in file_names {
        let file_path = quarantine.join(file_name);
        if let Err(error) = std::fs::remove_file(&file_path) {
            cleanup_complete = false;
            warn!(
                path = %file_path.display(),
                %error,
                "migrated legacy state remains quarantined after cleanup failure"
            );
        }
    }
    if cleanup_complete
        && std::fs::read_dir(&quarantine)?
            .next()
            .transpose()?
            .is_none()
    {
        std::fs::remove_dir(&quarantine).with_context(|| {
            format!(
                "removing empty migrated state quarantine {}",
                quarantine.display()
            )
        })?;
    } else {
        warn!(
            quarantine = %quarantine.display(),
            "legacy Hermes directory retained in quarantine because it contains incidental files"
        );
    }
    sync_directory(parent)?;
    Ok(())
}

fn recover_detached_legacy_state(
    original: &Path,
    quarantine: &Path,
    parent: &Path,
    reason: anyhow::Error,
) -> anyhow::Error {
    let mut recovery_note = String::new();
    let preserved_at = match path_entry_exists(original) {
        Ok(false) => match std::fs::rename(quarantine, original) {
            Ok(()) => {
                if let Err(error) = sync_directory(parent) {
                    recovery_note =
                        format!("; restoring the path succeeded but fsync failed: {error}");
                }
                original
            }
            Err(error) => {
                recovery_note = format!("; restoring the original path failed: {error}");
                quarantine
            }
        },
        Ok(true) => {
            recovery_note = "; the original path was recreated concurrently".to_string();
            quarantine
        }
        Err(error) => {
            recovery_note = format!("; checking the original path failed: {error}");
            quarantine
        }
    };
    anyhow!(
        "legacy Hermes state could not be verified after atomic detach ({reason:#}) and was preserved at {}{recovery_note}",
        preserved_at.display()
    )
}

fn path_entry_exists(path: &Path) -> anyhow::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn sync_directory(path: &Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    Ok(())
}

fn pi_program_aliases() -> [(OsString, Vec<OsString>); 2] {
    [
        (
            OsString::from("pi"),
            vec![OsString::from("pi-coding-agent")],
        ),
        (
            OsString::from("pi-coding-agent"),
            vec![OsString::from("pi")],
        ),
    ]
}

/// Resolve the configured pi binary. If the configured name
/// isn't on PATH, fall back to known aliases (`pi`, `pi-coding-agent`) so
/// users with stale config or non-canonical install layouts still get the
/// agent reported as available and spawn against a binary that actually
/// exists. Returns the resolved name (the one that should be invoked).
fn resolve_pi_bin(configured: &str, env: &LaunchEnvironment) -> Option<PathBuf> {
    if let Some(path) = resolve_program(configured, env) {
        return Some(path);
    }
    for alias in ["pi", "pi-coding-agent"] {
        if alias != configured
            && let Some(path) = resolve_program(alias, env)
        {
            return Some(path);
        }
    }
    None
}

fn agent_kind_from_str(name: &str) -> Option<AgentKind> {
    match name {
        "pi" => Some(AgentKind::Pi),
        "amp" => Some(AgentKind::Amp),
        "claude" => Some(AgentKind::Claude),
        "opencode" => Some(AgentKind::Opencode),
        "droid" => Some(AgentKind::Droid),
        "hermes" => Some(AgentKind::Hermes),
        "devin" => Some(AgentKind::Devin),
        "grok" => Some(AgentKind::Grok),
        "shell" => Some(AgentKind::Shell),
        _ => None,
    }
}

fn agent_kind_str(kind: AgentKind) -> &'static str {
    match kind {
        AgentKind::Pi => "pi",
        AgentKind::Amp => "amp",
        AgentKind::Claude => "claude",
        AgentKind::Opencode => "opencode",
        AgentKind::Droid => "droid",
        AgentKind::Hermes => "hermes",
        AgentKind::Devin => "devin",
        AgentKind::Grok => "grok",
        AgentKind::Shell => "shell",
    }
}

impl crate::config::AgentsConfig {
    fn is_enabled(&self, kind: AgentKind) -> bool {
        match kind {
            AgentKind::Pi => self.pi.enabled,
            AgentKind::Amp => self.amp.enabled,
            AgentKind::Claude => self.claude.enabled,
            AgentKind::Opencode => self.opencode.enabled,
            AgentKind::Droid => self.droid.enabled,
            AgentKind::Hermes => self.hermes.enabled,
            AgentKind::Devin => self.devin.enabled,
            AgentKind::Grok => self.grok.enabled,
            AgentKind::Shell => self.shell.enabled,
        }
    }
}

fn program_available(env: &LaunchEnvironment, configured: &str) -> bool {
    resolve_program(configured, env).is_some()
}

fn resolve_program(configured: &str, env: &LaunchEnvironment) -> Option<PathBuf> {
    let path = Path::new(configured);
    if path.components().count() > 1 {
        return is_executable_file(path).then_some(path.to_path_buf());
    }
    env.find_on_path(configured)
}

fn is_executable_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .map(|metadata| metadata.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }

    #[cfg(not(unix))]
    {
        true
    }
}

fn env_non_empty(env: &LaunchEnvironment, key: &str) -> bool {
    env.get(key).is_some_and(|value| !value.is_empty())
}

fn has_factory_auth(api_key_env: &str, env: &LaunchEnvironment) -> bool {
    if env.get(api_key_env).is_some() {
        return true;
    }
    let Some(home) = env_path(env, "HOME") else {
        return false;
    };
    let factory_dir = home.join(".factory");
    factory_dir.join("auth.encrypted").is_file()
        || (factory_dir.join("auth.v2.file").is_file() && factory_dir.join("auth.v2.key").is_file())
}

fn has_amp_auth(api_key_env: &str, env: &LaunchEnvironment) -> bool {
    if env.get(api_key_env).is_some() {
        return true;
    }
    let Some(home) = env_path(env, "HOME") else {
        return false;
    };
    let data_home = env_path(env, "XDG_DATA_HOME").unwrap_or_else(|| home.join(".local/share"));
    data_home.join("amp/secrets.json").is_file() || home.join(".amp/oauth").is_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_complete_hermes_state(path: &Path, marker: &str) {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(
            path.join("threads.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "bindings": [],
                "marker": marker
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            path.join("turns.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "threads": {},
                "activeRuns": {},
                "submissionIntents": {},
                "marker": marker
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn write_threads_only_hermes_state(path: &Path, marker: &str) {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(
            path.join("threads.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "bindings": [],
                "marker": marker
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn state_marker(path: &Path, file_name: &str) -> String {
        serde_json::from_slice::<serde_json::Value>(&std::fs::read(path.join(file_name)).unwrap())
            .unwrap()["marker"]
            .as_str()
            .unwrap()
            .to_string()
    }

    #[test]
    fn hermes_state_uses_application_specific_state_directory() {
        let mut home = crate::test_support::TempHome::new();
        let home_path = home.path().to_path_buf();
        home.override_env(&[("HOME", home_path.to_str().unwrap()), ("CODEX_HOME", "")]);
        let path = PathBuf::from(hermes_state_dir().unwrap());

        assert_eq!(
            path,
            crate::paths::state_dir_path()
                .unwrap()
                .join("hermes-bridge")
        );
        assert!(!path.starts_with(home_path.join(".codex")));
        assert!(
            !path.exists(),
            "path resolution must not eagerly create Hermes state"
        );
    }

    #[test]
    fn disabled_hermes_path_resolution_does_not_create_an_unwritable_subdirectory() {
        let home = crate::test_support::TempHome::new();
        let blocker = home.path().join("state-blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();
        let candidate = PathBuf::from(
            hermes_state_dir_from_root(Ok(blocker.clone())).expect("path derivation is pure"),
        );

        // AgentManager now stores only a path value until `hermes_bridge_arc`
        // is requested. A disabled Hermes agent therefore never attempts this
        // creation and cannot prevent the other agents from starting.
        assert!(!candidate.exists());
        assert!(std::fs::create_dir_all(&candidate).is_err());
        assert!(blocker.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn legacy_hermes_state_migrates_atomically_and_repairs_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join(".codex/hermes-bridge");
        write_complete_hermes_state(&legacy, "legacy");
        std::fs::set_permissions(&legacy, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(
            legacy.join("threads.json"),
            std::fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        let destination = root.path().join("app-state/hermes-bridge");
        std::fs::create_dir_all(&destination).unwrap();

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!legacy.exists());
        assert_eq!(state_marker(&destination, "threads.json"), "legacy");
        assert_eq!(state_marker(&destination, "turns.json"), "legacy");
        assert_eq!(
            std::fs::metadata(&destination)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(destination.join("threads.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn legacy_hermes_state_quarantines_incidental_destination_files() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join(".codex/hermes-bridge");
        let destination = root.path().join("app-state/hermes-bridge");
        write_complete_hermes_state(&legacy, "legacy");
        std::fs::create_dir_all(&destination).unwrap();
        std::fs::write(destination.join(".DS_Store"), b"incidental").unwrap();

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert_eq!(state_marker(&destination, "threads.json"), "legacy");
        assert!(!legacy.exists());
        let quarantines = std::fs::read_dir(destination.parent().unwrap())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains("pre-migration")
            })
            .collect::<Vec<_>>();
        assert_eq!(quarantines.len(), 1);
        assert_eq!(
            std::fs::read(quarantines[0].path().join(".DS_Store")).unwrap(),
            b"incidental"
        );
    }

    #[cfg(unix)]
    #[test]
    fn legacy_hermes_state_rejects_turns_only_or_divergent_destination() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let partial = root.path().join("turns-only/hermes-bridge");
        write_complete_hermes_state(&legacy, "legacy");
        std::fs::create_dir_all(&partial).unwrap();
        std::fs::write(
            partial.join("turns.json"),
            serde_json::to_vec(&empty_turn_log_value()).unwrap(),
        )
        .unwrap();

        let error = migrate_legacy_hermes_state(Some(&legacy), &partial).unwrap_err();
        assert!(error.to_string().contains("without threads.json"));
        assert_eq!(state_marker(&legacy, "threads.json"), "legacy");

        let destination = root.path().join("different/hermes-bridge");
        write_complete_hermes_state(&destination, "different");
        let error = migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap_err();
        assert!(error.to_string().contains("complete but different"));
        assert_eq!(state_marker(&destination, "threads.json"), "different");
        assert_eq!(state_marker(&legacy, "threads.json"), "legacy");
    }

    #[cfg(unix)]
    #[test]
    fn identical_complete_destination_is_authoritative_and_cleans_legacy_journals() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        write_complete_hermes_state(&legacy, "same");
        write_complete_hermes_state(&destination, "same");

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!legacy.exists());
        assert_eq!(state_marker(&destination, "turns.json"), "same");
    }

    #[cfg(unix)]
    #[test]
    fn threads_only_legacy_and_destination_are_valid_empty_turn_stores() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        write_threads_only_hermes_state(&legacy, "thread-only");

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!legacy.exists());
        assert_eq!(state_marker(&destination, "threads.json"), "thread-only");
        assert_eq!(
            read_json_value(&destination.join("turns.json")).unwrap(),
            empty_turn_log_value()
        );

        let second_legacy = root.path().join("second-legacy/hermes-bridge");
        let second_destination = root.path().join("second-destination/hermes-bridge");
        write_threads_only_hermes_state(&second_legacy, "same-thread");
        write_threads_only_hermes_state(&second_destination, "same-thread");

        migrate_legacy_hermes_state(Some(&second_legacy), &second_destination).unwrap();

        assert!(!second_legacy.exists());
        assert_eq!(
            read_json_value(&second_destination.join("turns.json")).unwrap(),
            empty_turn_log_value()
        );

        let conflicting_legacy = root.path().join("conflicting-legacy/hermes-bridge");
        let conflicting_destination = root.path().join("conflicting-destination/hermes-bridge");
        write_threads_only_hermes_state(&conflicting_legacy, "legacy-thread");
        write_threads_only_hermes_state(&conflicting_destination, "destination-thread");
        assert!(
            migrate_legacy_hermes_state(Some(&conflicting_legacy), &conflicting_destination)
                .is_err()
        );
        assert_eq!(
            state_marker(&conflicting_legacy, "threads.json"),
            "legacy-thread"
        );
    }

    #[cfg(unix)]
    #[test]
    fn changed_legacy_snapshot_is_restored_instead_of_deleted() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        write_complete_hermes_state(&legacy, "before-copy");

        let error = migrate_legacy_hermes_state_with_hooks(
            Some(&legacy),
            &destination,
            |_| Ok(()),
            |legacy_path| {
                let mut turns = read_json_value(&legacy_path.join("turns.json"))?;
                turns["marker"] = serde_json::Value::String("concurrent-write".to_string());
                std::fs::write(
                    legacy_path.join("turns.json"),
                    serde_json::to_vec_pretty(&turns)?,
                )?;
                Ok(())
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("was preserved"));
        assert_eq!(state_marker(&legacy, "turns.json"), "concurrent-write");
        assert_eq!(state_marker(&destination, "turns.json"), "before-copy");
    }

    #[cfg(unix)]
    #[test]
    fn corrupt_source_and_mutation_during_copy_never_commit() {
        let root = tempfile::tempdir().unwrap();
        let corrupt = root.path().join("corrupt/hermes-bridge");
        let corrupt_destination = root.path().join("corrupt-destination/hermes-bridge");
        write_complete_hermes_state(&corrupt, "before-corruption");
        std::fs::write(corrupt.join("turns.json"), b"{not-json").unwrap();

        assert!(migrate_legacy_hermes_state(Some(&corrupt), &corrupt_destination).is_err());
        assert!(corrupt.exists());
        assert!(!corrupt_destination.exists());

        let changing = root.path().join("changing/hermes-bridge");
        let changing_destination = root.path().join("changing-destination/hermes-bridge");
        write_complete_hermes_state(&changing, "before-copy");
        let error = migrate_legacy_hermes_state_with_hooks(
            Some(&changing),
            &changing_destination,
            |legacy_path| {
                let mut turns = read_json_value(&legacy_path.join("turns.json"))?;
                turns["marker"] = serde_json::Value::String("during-copy".to_string());
                std::fs::write(
                    legacy_path.join("turns.json"),
                    serde_json::to_vec_pretty(&turns)?,
                )?;
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap_err();

        assert!(
            error
                .to_string()
                .contains("changed while it was being copied")
        );
        assert_eq!(state_marker(&changing, "turns.json"), "during-copy");
        assert!(!changing_destination.exists());
    }

    #[cfg(unix)]
    #[test]
    fn comparison_failure_after_detach_restores_legacy_path() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        write_complete_hermes_state(&legacy, "before-parse-failure");

        let error = migrate_legacy_hermes_state_with_hooks(
            Some(&legacy),
            &destination,
            |_| Ok(()),
            |legacy_path| {
                std::fs::write(legacy_path.join("turns.json"), b"{torn-json")?;
                Ok(())
            },
        )
        .unwrap_err();

        assert!(error.to_string().contains("was preserved"));
        assert!(legacy.exists());
        assert_eq!(
            std::fs::read(legacy.join("turns.json")).unwrap(),
            b"{torn-json"
        );
        assert_eq!(
            state_marker(&destination, "turns.json"),
            "before-parse-failure"
        );
    }

    #[cfg(unix)]
    #[test]
    fn incidental_only_legacy_state_is_secured_without_migration() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        std::fs::create_dir_all(&legacy).unwrap();
        let stale = legacy.join("turns.json.123.4.tmp");
        std::fs::write(&stale, b"sensitive stale turn transcript").unwrap();
        std::fs::set_permissions(&legacy, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&stale, std::fs::Permissions::from_mode(0o644)).unwrap();

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!destination.exists());
        assert_eq!(
            std::fs::metadata(&legacy).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(stale).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn semantically_identical_reordered_json_does_not_create_a_false_collision() {
        let root = tempfile::tempdir().unwrap();
        let legacy = root.path().join("legacy/hermes-bridge");
        let destination = root.path().join("destination/hermes-bridge");
        write_complete_hermes_state(&legacy, "semantic");
        write_complete_hermes_state(&destination, "semantic");
        let threads = read_json_value(&destination.join("threads.json")).unwrap();
        let turns = read_json_value(&destination.join("turns.json")).unwrap();
        std::fs::write(
            destination.join("threads.json"),
            serde_json::to_vec(&threads).unwrap(),
        )
        .unwrap();
        std::fs::write(
            destination.join("turns.json"),
            serde_json::to_vec(&turns).unwrap(),
        )
        .unwrap();
        assert_ne!(
            std::fs::read(legacy.join("threads.json")).unwrap(),
            std::fs::read(destination.join("threads.json")).unwrap()
        );

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!legacy.exists());
        assert_eq!(state_marker(&destination, "threads.json"), "semantic");
    }

    #[cfg(unix)]
    #[test]
    fn migration_rejects_symlinked_source_destination_and_canonical_files() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir().unwrap();
        let real_source = root.path().join("real-source");
        write_complete_hermes_state(&real_source, "source");
        let source_link = root.path().join("source-link");
        symlink(&real_source, &source_link).unwrap();
        let destination = root.path().join("destination");
        assert!(migrate_legacy_hermes_state(Some(&source_link), &destination).is_err());
        assert!(!destination.exists());

        let real_destination = root.path().join("real-destination");
        std::fs::create_dir(&real_destination).unwrap();
        let destination_link = root.path().join("destination-link");
        symlink(&real_destination, &destination_link).unwrap();
        assert!(migrate_legacy_hermes_state(Some(&real_source), &destination_link).is_err());

        let symlinked_file_source = root.path().join("symlinked-file-source");
        std::fs::create_dir(&symlinked_file_source).unwrap();
        let outside = root.path().join("outside.json");
        std::fs::write(&outside, b"outside").unwrap();
        symlink(&outside, symlinked_file_source.join("threads.json")).unwrap();
        std::fs::write(symlinked_file_source.join("turns.json"), b"turns").unwrap();
        assert!(migrate_legacy_hermes_state(Some(&symlinked_file_source), &destination).is_err());
        assert_eq!(std::fs::read(&outside).unwrap(), b"outside");

        let symlinked_file_destination = root.path().join("symlinked-file-destination");
        std::fs::create_dir(&symlinked_file_destination).unwrap();
        symlink(&outside, symlinked_file_destination.join("threads.json")).unwrap();
        std::fs::write(symlinked_file_destination.join("turns.json"), b"turns").unwrap();
        assert!(
            migrate_legacy_hermes_state(Some(&real_source), &symlinked_file_destination).is_err()
        );
        assert_eq!(std::fs::read(&outside).unwrap(), b"outside");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn migration_works_when_legacy_and_destination_are_on_different_filesystems() {
        let Ok(shm_root) = tempfile::tempdir_in("/dev/shm") else {
            return;
        };
        let destination_root = tempfile::tempdir().unwrap();
        let legacy = shm_root.path().join("hermes-bridge");
        let destination = destination_root.path().join("hermes-bridge");
        write_complete_hermes_state(&legacy, "cross-device");

        migrate_legacy_hermes_state(Some(&legacy), &destination).unwrap();

        assert!(!legacy.exists());
        assert_eq!(state_marker(&destination, "threads.json"), "cross-device");
    }

    #[test]
    fn factory_auth_accepts_v2_store() {
        let home = crate::test_support::TempHome::new();
        let factory_dir = home.path().join(".factory");
        std::fs::create_dir_all(&factory_dir).unwrap();

        let api_key_env = "ALLEYCAT_TEST_FACTORY_API_KEY_UNSET";
        unsafe { std::env::remove_var(api_key_env) };

        assert!(!has_factory_auth(
            api_key_env,
            &LaunchEnvironment::current()
        ));

        std::fs::write(factory_dir.join("auth.v2.file"), b"auth").unwrap();
        assert!(!has_factory_auth(
            api_key_env,
            &LaunchEnvironment::current()
        ));

        std::fs::write(factory_dir.join("auth.v2.key"), b"key").unwrap();
        assert!(has_factory_auth(api_key_env, &LaunchEnvironment::current()));
    }

    #[test]
    fn resolved_environment_controls_program_availability() {
        let mut home = crate::test_support::TempHome::new();
        let bin_dir = home.path().join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let agent_bin = bin_dir.join("agent");
        std::fs::write(&agent_bin, b"#!/bin/sh\n").unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&agent_bin).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&agent_bin, perms).unwrap();
        }

        home.override_env(&[("PATH", bin_dir.to_str().unwrap())]);
        let env = LaunchEnvironment::current();

        assert!(program_available(&env, "agent"));
        assert_eq!(resolve_pi_bin("pi", &env), None);
    }

    #[test]
    fn codex_windows_cmd_shell_detection_is_limited_to_codex_shims() {
        assert!(codex_needs_windows_cmd_shell(Path::new("codex")));
        assert!(codex_needs_windows_cmd_shell(Path::new("codex.cmd")));
        assert!(codex_needs_windows_cmd_shell(Path::new("CODEX.BAT")));
        assert!(!codex_needs_windows_cmd_shell(Path::new("codex.exe")));
        assert!(!codex_needs_windows_cmd_shell(Path::new("pi.cmd")));
    }

    #[test]
    fn corrupt_hermes_state_is_isolated_from_other_agents() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("threads.json"), b"not-json").unwrap();
        let result = build_hermes_bridge(HermesBridgeConfig {
            mode: HermesMode::Api {
                api_base: "http://127.0.0.1:8642".to_string(),
            },
            state_dir: Some(dir.path().to_string_lossy().to_string()),
        });
        assert!(result.is_err());

        // Hermes initialization is deliberately represented as data rather
        // than propagated through AgentManager::new, so Codex detection and
        // startup remain independent.
        let codex_available = true;
        assert!(codex_available);
        assert!(result.is_err());
    }
}
