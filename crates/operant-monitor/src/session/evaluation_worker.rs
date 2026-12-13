//! A background evaluator with one active snapshot and one replaceable pending snapshot.

use std::num::NonZeroUsize;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};

use operant::{Error, Result};

use crate::evaluation::{EvaluationReport, PolicySnapshot};

type Evaluator = dyn FnMut(&PolicySnapshot) -> Result<EvaluationReport> + Send;

pub(super) struct EvaluationSetup {
    pub(super) cadence: NonZeroUsize,
    pub(super) run: Box<Evaluator>,
}

pub(super) struct Evaluated {
    pub(super) snapshot: PolicySnapshot,
    pub(super) report: EvaluationReport,
}

pub(super) struct EvaluationWorker {
    send: Option<SyncSender<PolicySnapshot>>,
    receive: Receiver<Result<Evaluated>>,
    thread: Option<JoinHandle<()>>,
    pending: Option<PolicySnapshot>,
    running: bool,
    pub(super) last_iteration: Option<usize>,
    pub(super) skipped: usize,
}

impl EvaluationWorker {
    pub(super) fn start(setup: EvaluationSetup) -> Result<Self> {
        let EvaluationSetup { mut run, .. } = setup;
        let (send, jobs) = mpsc::sync_channel::<PolicySnapshot>(1);
        let (finished, receive) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("operant-evaluation".into())
            .spawn(move || {
                while let Ok(snapshot) = jobs.recv() {
                    let result = run(&snapshot).and_then(|report| {
                        if report.iteration != snapshot.iteration {
                            return Err(Error::Config(format!(
                                "evaluation returned iteration {} for snapshot {}",
                                report.iteration, snapshot.iteration
                            )));
                        }
                        if report.episodes.is_empty()
                            || report
                                .episodes
                                .iter()
                                .any(|(_, episode)| !episode.has_finite_scores())
                        {
                            return Err(Error::Config(format!(
                                "evaluation returned empty or nonfinite scores for snapshot {}",
                                snapshot.iteration
                            )));
                        }
                        Ok(Evaluated { snapshot, report })
                    });
                    let failed = result.is_err();
                    if finished.send(result).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(Self {
            send: Some(send),
            receive,
            thread: Some(thread),
            pending: None,
            running: false,
            last_iteration: None,
            skipped: 0,
        })
    }

    pub(super) fn offer(&mut self, snapshot: PolicySnapshot) {
        self.last_iteration = Some(snapshot.iteration);
        self.skipped += usize::from(self.pending.replace(snapshot).is_some());
    }

    pub(super) fn dispatch(&mut self) -> Result<()> {
        if !self.running
            && let Some(snapshot) = self.pending.take()
        {
            self.send
                .as_ref()
                .ok_or_else(worker_stopped)?
                .send(snapshot)
                .map_err(|_| worker_stopped())?;
            self.running = true;
        }
        Ok(())
    }

    pub(super) fn poll(&mut self) -> Result<Option<Evaluated>> {
        if !self.running {
            return Ok(None);
        }
        match self.receive.try_recv() {
            Ok(result) => {
                self.running = false;
                result.map(Some)
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(worker_stopped()),
        }
    }

    pub(super) fn drain_next(&mut self) -> Result<Option<Evaluated>> {
        self.dispatch()?;
        if !self.running {
            return Ok(None);
        }
        let result = self.receive.recv().map_err(|_| worker_stopped())?;
        self.running = false;
        result.map(Some)
    }
}

impl Drop for EvaluationWorker {
    fn drop(&mut self) {
        drop(self.send.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn worker_stopped() -> Error {
    Error::Config("evaluation worker stopped before returning a result".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluator_errors_cross_the_worker_boundary() {
        let mut worker = EvaluationWorker::start(EvaluationSetup {
            cadence: NonZeroUsize::MIN,
            run: Box::new(|_| Err(Error::Config("backend failed".into()))),
        })
        .unwrap();
        worker.offer(PolicySnapshot {
            iteration: 1,
            labels: [].into(),
            weights: [].into(),
        });
        assert!(
            matches!(worker.drain_next(), Err(Error::Config(message)) if message == "backend failed")
        );
    }
}
