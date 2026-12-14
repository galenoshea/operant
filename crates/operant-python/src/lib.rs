//! Batch-oriented Python bindings. Python is optional even for workspace builds.
#![cfg(feature = "python")]

use std::path::PathBuf;
use std::sync::Arc;

use operant::policy::{HostPolicy, PolicySet, PolicyWeights};
use operant::{Error, Result};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "cuda")]
mod trainer;

fn error(e: Error) -> PyErr {
    match e {
        Error::Config(msg) => PyValueError::new_err(msg),
        Error::Io(err) => err.into(),
        #[allow(unreachable_patterns)]
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Independent recurrent state per batch row with a single shared CPU checkpoint.
#[pyclass(name = "Policy", module = "operant")]
struct CpuPolicy {
    weights: Arc<PolicyWeights>,
    rows: Vec<HostPolicy>,
}

impl CpuPolicy {
    fn new(weights: PolicyWeights) -> Self {
        Self {
            weights: Arc::new(weights),
            rows: Vec::new(),
        }
    }

    fn predict(&mut self, obs: Vec<Vec<f32>>, resets: Option<Vec<bool>>) -> Result<Actions> {
        let n = obs.len();
        if n == 0 || resets.as_ref().is_some_and(|flags| flags.len() != n) {
            return Err(Error::Config(
                "expected a non-empty batch and one reset flag per row".into(),
            ));
        }
        // Validate the entire batch before advancing any agent's recurrent state.
        for row in &obs {
            self.weights.validate_observation(row)?;
        }
        if n != self.rows.len() {
            if !self.rows.is_empty()
                && self.weights.kind == operant::policy::ModelKind::MinGru
                && !resets
                    .as_ref()
                    .is_some_and(|flags| flags.iter().all(|r| *r))
            {
                return Err(Error::Config(
                    "reset all recurrent rows when changing batch size".into(),
                ));
            }
            self.rows
                .resize_with(n, || HostPolicy::from_shared(self.weights.clone()));
        }
        let pairs = self.rows.iter_mut().zip(obs);
        let dims = self.weights.continuous_dims;
        let branches = self.weights.action_branches.len();
        if dims != 0 {
            let mut out = vec![vec![0.0; dims]; n];
            for ((actor, row), actions) in pairs.zip(&mut out) {
                actor.act_continuous_into(&row, actions)?;
            }
            Ok(Actions::Continuous(out))
        } else if branches > 0 {
            let mut out = vec![vec![0; branches]; n];
            for ((actor, row), actions) in pairs.zip(&mut out) {
                actor.act_multi_discrete_into(&row, actions)?;
            }
            Ok(Actions::Branches(out))
        } else {
            Ok(Actions::Discrete(
                pairs
                    .enumerate()
                    .map(|(i, (actor, row))| {
                        actor.act_greedy(&row, resets.as_ref().is_some_and(|flags| flags[i]))
                    })
                    .collect(),
            ))
        }
    }
}

#[derive(IntoPyObject)]
enum Actions {
    Discrete(Vec<u32>),
    Continuous(Vec<Vec<f32>>),
    Branches(Vec<Vec<u32>>),
}

#[pymethods]
impl CpuPolicy {
    /// Load a policy file or select a named member of a multi-policy bundle.
    #[staticmethod]
    #[pyo3(signature = (path, *, label=None))]
    fn load(py: Python<'_>, path: PathBuf, label: Option<String>) -> PyResult<Self> {
        py.detach(move || {
            if let Some(name) = label {
                let (mut members, _) = PolicySet::load_labeled(&path, &[&name], &[])?;
                members
                    .pop()
                    .ok_or_else(|| Error::Config("empty policy bundle".into()))
            } else {
                PolicyWeights::load(&path)
            }
        })
        .map(Self::new)
        .map_err(error)
    }

    /// Write the portable Rust checkpoint format without recurrent history.
    fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| self.weights.save(&path)).map_err(error)
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        self.weights.obs_dim
    }

    /// Return greedy actions. Keep batch row order stable between calls.
    #[pyo3(signature = (observations, *, resets=None))]
    fn act_batch(
        &mut self,
        py: Python<'_>,
        observations: Vec<Vec<f32>>,
        resets: Option<Vec<bool>>,
    ) -> PyResult<Actions> {
        py.detach(|| self.predict(observations, resets))
            .map_err(error)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("cuda_enabled", cfg!(feature = "cuda"))?;
    m.add_class::<CpuPolicy>()?;
    #[cfg(feature = "cuda")]
    m.add_class::<trainer::Trainer>()?;
    Ok(())
}
