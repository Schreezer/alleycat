//! Hermes bridge for Alleycat.
//!
//! Implements the `alleycat_bridge_core::Bridge` trait to expose a Hermes Agent
//! backend (via its gateway API or explicit compatibility-only CLI mode) as a codex app-server
//! compatible JSON-RPC endpoint.
//!
//! # Modes
//!
//! - **API mode**: Connects to a running Hermes gateway server at a configured
//!   loopback address. Uses `/v1/runs` for turn creation and
//!   `/v1/runs/{id}/events` (SSE) for streaming output.
//!
//! - **CLI mode**: Explicitly spawns a `hermes` binary from PATH for
//!   compatibility. This mode cannot provide reliable multi-turn continuity.
//!
//! - **Auto mode** (default): Requires the gateway API and reports a setup
//!   error when it is unavailable instead of silently losing conversation
//!   state through one-shot CLI invocations.

mod api_client;
mod approval;
mod bridge;
mod cli_adapter;
mod config;
mod index;
mod private_storage;
mod sse;
mod state;
mod turn_log;

pub use bridge::HermesBridge;
pub use config::{HermesBridgeConfig, HermesMode};
