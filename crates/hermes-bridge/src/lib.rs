//! Hermes bridge for Alleycat.
//!
//! Implements the `alleycat_bridge_core::Bridge` trait to expose a Hermes Agent
//! backend (via its gateway API or CLI fallback) as a codex app-server
//! compatible JSON-RPC endpoint.
//!
//! # Modes
//!
//! - **API mode**: Connects to a running Hermes gateway server at a configured
//!   loopback address. Uses `/v1/runs` for turn creation and
//!   `/v1/runs/{id}/events` (SSE) for streaming output.
//!
//! - **CLI mode**: Legacy configurations are parsed, but stateful turns are
//!   rejected with setup guidance because one-shot output cannot prove
//!   multi-turn continuity.
//!
//! - **Auto mode** (default): Requires the gateway API and reports a setup
//!   error when it is unavailable instead of silently losing conversation
//!   state through one-shot CLI invocations.

mod api_client;
mod approval;
mod bridge;
mod config;
mod index;
mod sse;
mod state;
mod turn_log;

pub use api_client::authenticated_api_available;
pub use bridge::HermesBridge;
pub use config::{HermesBridgeConfig, HermesMode};
