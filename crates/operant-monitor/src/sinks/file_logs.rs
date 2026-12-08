//! Bounded background writing for session log files.

use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::{Builder, JoinHandle};

use operant::metrics::PpoStats;
use operant::{Error, Result};

use super::{JsonlWriter, RunSink};

pub(crate) struct FileLogs {
    sender: Option<SyncSender<PpoStats>>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl FileLogs {
    pub(crate) fn start(mut jsonl: JsonlWriter) -> Result<Self> {
        let (sender, receiver) = sync_channel(8);
        let worker = Builder::new().name("operant-logs".into()).spawn(move || {
            for stats in receiver {
                jsonl.log(&stats)?;
            }
            jsonl.finish()
        })?;
        Ok(Self {
            sender: Some(sender),
            worker: Some(worker),
        })
    }
}

impl RunSink for FileLogs {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        if let Some(sender) = &self.sender
            && sender.send(stats.clone()).is_err()
        {
            return self.finish();
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        drop(self.sender.take());
        if let Some(worker) = self.worker.take() {
            return worker
                .join()
                .map_err(|_| Error::Io(std::io::Error::other("training log writer panicked")))?;
        }
        Ok(())
    }
}

impl Drop for FileLogs {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
