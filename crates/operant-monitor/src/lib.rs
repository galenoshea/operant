//! # `operant-monitor`
//!
//! Complete observability, logging, reporting, and live terminal monitoring for [`operant`].
//!
//! Keeps core `operant` pure RL (kernels, `Env`, `Policy`, `Ppo`, `HostPolicy`, and raw
//! [`operant::metrics::PpoStats`]) while putting **all** telemetry sinks and dashboards in one
//! cohesive crate:
//! - [`RunSink`] and [`MultiSink`] — pluggable fan-out logging interface (use
//!   [`operant::metrics::PpoStats::flat_scalars`] to forward to W&B, TensorBoard, or MLflow).
//! - [`ConsoleReporter`] — formatted terminal tables, PPO health, action bars, and Unicode sparklines.
//! - [`JsonlWriter`] — live-flushed RFC 8259 JSON Lines logger (zero external dependencies).
//! - `tui` (enabled by default via the `tui` feature; disable with `default-features = false`
//!   for zero external dependencies) — live multi-tab `ratatui` dashboard with Braille line plots,
//!   sortable multi-axis tag tables, per-tag comparison charts, and graceful `q` stop/save.

pub mod evaluation;
pub mod session;
pub mod sinks;
#[cfg(feature = "tui")]
pub mod tui;

pub use crate::session::RunContext;
#[cfg(feature = "cuda")]
pub use crate::session::{EnvBuildContext, RunMetadata, Session, SessionOutcome};
pub use crate::sinks::{ConsoleReporter, JsonlWriter, MultiSink, RunSink};
#[cfg(feature = "tui")]
pub use crate::tui::{
    Dashboard, KeyAction, RunPhase, Series, Tab, TuiConfig, TuiContext, TuiSink, run,
};
