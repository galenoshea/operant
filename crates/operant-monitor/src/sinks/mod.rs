//! Composable telemetry sinks: console reporter and JSONL stream.

mod console;
#[cfg(feature = "cuda")]
mod file_logs;
mod jsonl;

use operant::Result;
use operant::metrics::PpoStats;

pub use console::ConsoleReporter;
#[cfg(feature = "cuda")]
pub(crate) use file_logs::FileLogs;
pub use jsonl::JsonlWriter;

/// Pluggable sink receiving training snapshots from `Ppo::read_stats()`.
pub trait RunSink {
    /// Records one [`PpoStats`] snapshot.
    fn log(&mut self, stats: &PpoStats) -> Result<()>;

    /// Flushes or finalizes output when training completes.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Fans out each [`PpoStats`] snapshot to multiple [`RunSink`]s in order.
#[derive(Default)]
pub struct MultiSink {
    sinks: Vec<Box<dyn RunSink>>,
}

impl MultiSink {
    /// Creates an empty [`MultiSink`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builder-style helper to append a sink.
    #[must_use]
    pub fn with(mut self, sink: impl RunSink + 'static) -> Self {
        self.push(sink);
        self
    }

    /// Appends a sink to this fan-out group.
    pub fn push(&mut self, sink: impl RunSink + 'static) {
        self.sinks.push(Box::new(sink));
    }
}

impl RunSink for MultiSink {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        for sink in &mut self.sinks {
            sink.log(stats)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        for sink in &mut self.sinks {
            sink.finish()?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// ConsoleReporter
// ---------------------------------------------------------------------------
