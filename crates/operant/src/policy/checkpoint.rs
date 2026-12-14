//! Binary checkpoint serialization (`v1`–`v6`), [`PolicyWeights`], and [`PolicySet`].

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{ActionBranches, Error, Result};

pub(super) const ROW: usize = 16;

/// Default recurrent hidden width.
pub(super) const HIDDEN: usize = 32;
#[cfg(test)]
const ENC_LEN: usize = 16 * HIDDEN;
#[cfg(test)]
const GRU_LEN: usize = 2 * HIDDEN * 128;
#[cfg(test)]
const DEC_LEN: usize = HIDDEN * 16;
const MAX_POLICY_BYTES: usize = 1024 * 1024;
const MAGIC: &[u8; 8] = b"OPRNTPOL";
const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;
const VERSION_V4: u32 = 4;
const VERSION_V5: u32 = 5;
const VERSION_V6: u32 = 6;
const HEADER_LEN_V1: usize = 16;
const HEADER_LEN_V2: usize = 20;
const HEADER_LEN_V3: usize = 32;
const HEADER_LEN_V4: usize = 36;
const HEADER_LEN_V5: usize = 48;
const HEADER_LEN_V6: usize = 52;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Publishes a complete file using a same-directory rename after syncing the file contents.
fn atomic_write(path: &Path, write: impl FnOnce(&mut fs::File) -> Result<()>) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let pid = std::process::id();
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("policy");
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(mut file) => {
                let res = write(&mut file).and_then(|()| Ok(file.sync_all()?));
                drop(file);
                if let Err(err) = res {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
                if let Err(err) = fs::rename(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err.into());
                }
                #[cfg(target_os = "linux")]
                fs::File::open(parent)?.sync_all()?;
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate unique temp file for checkpoint",
    )
    .into())
}

/// Architecture tag stored inside [`PolicyWeights`] and `v3` or later binary checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum ModelKind {
    /// 2-layer recurrent MinGRU (`obs -> H -> MinGru x2 -> 16`).
    #[default]
    MinGru = 0,
    /// 2-layer feedforward SiLU MLP (`obs -> H -> H -> 16`).
    Mlp = 1,
}

impl ModelKind {
    const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::MinGru),
            1 => Some(Self::Mlp),
            _ => None,
        }
    }
}

/// Trained policy weights ([`ModelKind::MinGru`] or [`ModelKind::Mlp`]) in the trainer's padded layouts.
///
/// Supports `hidden ∈ {32, 64, 128}` and `obs_stride ∈ {16, 32, 64, 128}`.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyWeights {
    /// Model architecture (`MinGru` or `Mlp`).
    pub kind: ModelKind,
    /// Hidden width (`32`, `64`, or `128`).
    pub hidden: usize,
    /// Exact observation dimension (`1..=obs_stride`; defaults to `obs_stride` for legacy `v1`/`v2` files).
    pub obs_dim: usize,
    /// Power-of-two padded observation stride (`16`, `32`, `64`, or `128`).
    pub obs_stride: usize,
    /// Exact discrete action count (`2..=15`; `0` for legacy `v1`/`v2` files where caller supplies it).
    pub n_actions: usize,
    /// Branch layout for multi-discrete policies, in decoder logit order.
    pub action_branches: ActionBranches,
    /// Number of bounded continuous action components, or zero for discrete checkpoints.
    pub continuous_dims: usize,
    /// Input projection `[obs_stride, hidden]` (`MinGru` encoder / `Mlp` layer-1 `w1`).
    pub enc: Vec<f32>,
    /// Middle weights: `MinGru` `[2, hidden, 4 * hidden]` or `Mlp` layer-2 `w2` `[hidden, hidden]`.
    pub gru: Vec<f32>,
    /// Output head `[hidden, 16]`. For discrete policies, logits precede the value column.
    /// For continuous policies, means start at 0, log-scale parameters start at 8, and value is at 15.
    pub dec: Vec<f32>,
    /// Optional training-only centralized MLP critic. Actor inference uses the fields above.
    pub critic: Option<Box<PolicyWeights>>,
}

impl PolicyWeights {
    /// Checks the exact unpadded input width and rejects non-finite observations.
    /// Legacy v1/v2 files only store the padded width, so accept shorter inputs there.
    pub fn validate_observation(&self, obs: &[f32]) -> crate::Result<()> {
        let legacy = self.n_actions == 0 && self.continuous_dims == 0;
        if obs.is_empty() || obs.len() > self.obs_dim || (!legacy && obs.len() != self.obs_dim) {
            return Err(crate::Error::Config(format!(
                "expected {}{} observation values, got {}",
                if legacy { "1.." } else { "" },
                self.obs_dim,
                obs.len()
            )));
        }
        if let Some(index) = obs.iter().position(|x| !x.is_finite()) {
            return Err(crate::Error::Config(format!(
                "observation[{index}] must be finite"
            )));
        }
        Ok(())
    }

    /// Validates default-width `MinGru` (`hidden = 32`, `obs_stride = 16`) tensor sizes.
    pub fn new(enc: Vec<f32>, gru: Vec<f32>, dec: Vec<f32>) -> Result<Self> {
        Self::with_dims(HIDDEN, ROW, enc, gru, dec)
    }

    /// Validates `MinGru` tensor sizes for explicit `(hidden, obs_stride)`.
    pub fn with_dims(
        hidden: usize,
        obs_stride: usize,
        enc: Vec<f32>,
        gru: Vec<f32>,
        dec: Vec<f32>,
    ) -> Result<Self> {
        Self::build_checked(
            ModelKind::MinGru,
            hidden,
            obs_stride,
            obs_stride,
            0,
            0,
            enc,
            gru,
            dec,
        )
    }

    /// Validates self-describing `MinGru` weights with exact `(obs_dim, n_actions)`.
    pub fn new_mingru(
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        n_actions: usize,
        enc: Vec<f32>,
        gru: Vec<f32>,
        dec: Vec<f32>,
    ) -> Result<Self> {
        Self::build_checked(
            ModelKind::MinGru,
            hidden,
            obs_dim,
            obs_stride,
            n_actions,
            0,
            enc,
            gru,
            dec,
        )
    }

    /// Validates self-describing `Mlp` weights (`w1 [obs_stride, hidden]`, `w2 [hidden, hidden]`, `w3 [hidden, 16]`).
    pub fn new_mlp(
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        n_actions: usize,
        w1: Vec<f32>,
        w2: Vec<f32>,
        w3: Vec<f32>,
    ) -> Result<Self> {
        Self::build_checked(
            ModelKind::Mlp,
            hidden,
            obs_dim,
            obs_stride,
            n_actions,
            0,
            w1,
            w2,
            w3,
        )
    }

    #[cfg(feature = "cuda")]
    pub(super) fn new_continuous_mlp(
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        continuous_dims: usize,
        w1: Vec<f32>,
        w2: Vec<f32>,
        w3: Vec<f32>,
    ) -> Result<Self> {
        Self::build_checked(
            ModelKind::Mlp,
            hidden,
            obs_dim,
            obs_stride,
            0,
            continuous_dims,
            w1,
            w2,
            w3,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_checked(
        kind: ModelKind,
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        n_actions: usize,
        continuous_dims: usize,
        enc: Vec<f32>,
        gru: Vec<f32>,
        dec: Vec<f32>,
    ) -> Result<Self> {
        let [enc_len, mid_len, dec_len] = Self::layout_lengths(kind, hidden, obs_stride)?;
        if obs_dim == 0 || obs_dim > obs_stride {
            return Err(Error::Config(format!(
                "obs_dim ({obs_dim}) must be in 1..={obs_stride}"
            )));
        }
        Self::validate_action_metadata(kind, n_actions, continuous_dims)?;
        if enc.len() != enc_len || gru.len() != mid_len || dec.len() != dec_len {
            return Err(Error::Config(format!(
                "policy weight sizes {}/{}/{} != {enc_len}/{mid_len}/{dec_len}",
                enc.len(),
                gru.len(),
                dec.len()
            )));
        }
        Ok(Self {
            kind,
            hidden,
            obs_dim,
            obs_stride,
            n_actions,
            continuous_dims,
            action_branches: ActionBranches::default(),
            enc,
            gru,
            dec,
            critic: None,
        })
    }

    pub(super) fn validate_action_metadata(
        kind: ModelKind,
        n_actions: usize,
        continuous_dims: usize,
    ) -> Result<()> {
        if continuous_dims != 0
            && (kind != ModelKind::Mlp
                || n_actions != 0
                || continuous_dims > super::MAX_CONTINUOUS_DIMS)
        {
            return Err(Error::Config(
                "invalid continuous MLP checkpoint metadata".into(),
            ));
        }
        if n_actions != 0 && !(2..=ROW - 1).contains(&n_actions) {
            return Err(Error::Config(format!(
                "n_actions ({n_actions}) must be 0 or in 2..={}",
                ROW - 1
            )));
        }
        Ok(())
    }

    /// Validates that these weights can warm-start a `(kind, hidden, obs_dim, obs_stride, n_actions)` policy.
    ///
    /// Self-describing `v3` weights (`n_actions > 0`) must match exact `(obs_dim, n_actions)` in addition
    /// to `(kind, hidden, obs_stride)`. Legacy `v1`/`v2` weights (`n_actions == 0`) do not record exact
    /// unpadded dimensions and are validated against `(kind, hidden, obs_stride)` only.
    pub fn validate_compatible(
        &self,
        kind: ModelKind,
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        n_actions: usize,
    ) -> Result<()> {
        self.validate_actions(
            kind,
            hidden,
            obs_dim,
            obs_stride,
            n_actions,
            0,
            ActionBranches::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn validate_actions(
        &self,
        kind: ModelKind,
        hidden: usize,
        obs_dim: usize,
        obs_stride: usize,
        n_actions: usize,
        continuous_dims: usize,
        branches: ActionBranches,
    ) -> Result<()> {
        if self.action_branches != branches {
            return Err(Error::Config(
                "warm-start checkpoint action branches do not match the environment".into(),
            ));
        }
        if self.continuous_dims != continuous_dims
            || (continuous_dims != 0 && self.obs_dim != obs_dim)
        {
            return Err(Error::Config(
                "warm-start checkpoint does not match continuous action or observation dimensions"
                    .into(),
            ));
        }
        if self.kind != kind || self.hidden != hidden || self.obs_stride != obs_stride {
            return Err(Error::Config(format!(
                "warm-start PolicyWeights ({:?}, hidden={}, obs_stride={}) do not match {:?}(hidden={hidden}, obs_stride={obs_stride})",
                self.kind, self.hidden, self.obs_stride, kind
            )));
        }
        if self.n_actions != 0 && (self.obs_dim != obs_dim || self.n_actions != n_actions) {
            return Err(Error::Config(format!(
                "warm-start PolicyWeights (obs_dim={}, n_actions={}) do not match environment (obs_dim={obs_dim}, n_actions={n_actions})",
                self.obs_dim, self.n_actions
            )));
        }
        Ok(())
    }

    fn layout_lengths(kind: ModelKind, hidden: usize, stride: usize) -> Result<[usize; 3]> {
        if !matches!(hidden, 32 | 64 | 128) || !matches!(stride, 16 | 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "unsupported checkpoint dims (hidden {hidden}, obs_stride {stride})"
            )));
        }
        let middle = match kind {
            ModelKind::MinGru => 8 * hidden * hidden,
            ModelKind::Mlp => hidden * hidden,
        };
        Ok([stride * hidden, middle, hidden * ROW])
    }

    pub(super) fn validate_branches(
        kind: ModelKind,
        logits: usize,
        continuous_dims: usize,
        branches: ActionBranches,
    ) -> Result<()> {
        if !branches.is_empty()
            && (kind != ModelKind::Mlp || continuous_dims != 0 || logits != branches.logit_count())
        {
            return Err(Error::Config(
                "invalid multi-discrete MLP checkpoint metadata".into(),
            ));
        }
        Ok(())
    }

    fn validated_lengths(&self) -> Result<[usize; 3]> {
        let lengths = Self::layout_lengths(self.kind, self.hidden, self.obs_stride)?;
        Self::validate_action_metadata(self.kind, self.n_actions, self.continuous_dims)?;
        Self::validate_branches(
            self.kind,
            self.n_actions,
            self.continuous_dims,
            self.action_branches,
        )?;
        if self.obs_dim == 0
            || self.obs_dim > self.obs_stride
            || [self.enc.len(), self.gru.len(), self.dec.len()] != lengths
        {
            return Err(Error::Config("invalid policy weight sizes".into()));
        }
        Ok(lengths)
    }

    /// Writes a binary checkpoint atomically via a temp file.
    ///
    /// Continuous actions, multi-discrete actions, and centralized critics use v6.
    /// Scalar discrete actors without a centralized critic retain their legacy formats.
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        atomic_write(path, |file| Ok(file.write_all(&bytes)?))
    }

    fn encode(&self) -> Result<Vec<u8>> {
        let actor_len: usize = self.validated_lengths()?.into_iter().sum();
        let critic = self.critic.as_deref();
        let critic_len: usize = if let Some(c) = critic {
            if self.kind != ModelKind::Mlp
                || c.kind != ModelKind::Mlp
                || c.n_actions != 2
                || c.continuous_dims != 0
                || !c.action_branches.is_empty()
                || c.critic.is_some()
            {
                return Err(Error::Config(
                    "invalid centralized critic checkpoint".into(),
                ));
            }
            c.validated_lengths()?.into_iter().sum()
        } else {
            0
        };
        let extended =
            self.continuous_dims != 0 || !self.action_branches.is_empty() || critic.is_some();
        let use_v3 =
            self.kind != ModelKind::MinGru || self.n_actions > 0 || self.obs_dim != self.obs_stride;
        let is_v1 = !use_v3 && self.hidden == HIDDEN && self.obs_stride == ROW;
        let (version, header_len) = if extended {
            (VERSION_V6, HEADER_LEN_V6)
        } else if use_v3 {
            (VERSION_V3, HEADER_LEN_V3)
        } else if is_v1 {
            (VERSION_V1, HEADER_LEN_V1)
        } else {
            (VERSION_V2, HEADER_LEN_V2)
        };
        let mut buf = Vec::with_capacity(header_len + size_of::<f32>() * (actor_len + critic_len));
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&version.to_le_bytes());
        if version >= VERSION_V3 {
            buf.extend_from_slice(&(self.kind as u32).to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_dim as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_stride as u32).to_le_bytes());
            buf.extend_from_slice(&(self.n_actions as u32).to_le_bytes());
            if extended {
                buf.extend_from_slice(&(self.continuous_dims as u32).to_le_bytes());
                let dimensions = critic.map_or([0; 3], |c| [c.hidden, c.obs_dim, c.obs_stride]);
                for dim in dimensions {
                    buf.extend_from_slice(&(dim as u32).to_le_bytes());
                }
                buf.extend_from_slice(&self.action_branches.packed().to_le_bytes());
            }
        } else {
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
            if version == VERSION_V2 {
                buf.extend_from_slice(&(self.obs_stride as u32).to_le_bytes());
            }
        }
        for v in self.enc.iter().chain(&self.gru).chain(&self.dec) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(c) = critic {
            for v in c.enc.iter().chain(&c.gru).chain(&c.dec) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(buf)
    }

    /// Loads and validates a `v1` through `v6` checkpoint written by [`Self::save`].
    pub fn load(path: &Path) -> Result<Self> {
        let mut file = BufReader::new(fs::File::open(path)?);
        if file.fill_buf()?.starts_with(SET_MAGIC) {
            return Err(Error::Config(format!(
                "{} is a policy set. Select a label with PolicySet::load_labeled",
                path.display()
            )));
        }
        Self::read_from(file)
    }

    fn read_from(reader: impl Read) -> Result<Self> {
        let mut bytes = Vec::new();
        reader
            .take(MAX_POLICY_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        Self::decode(&bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MAX_POLICY_BYTES {
            return Err(Error::Config("checkpoint exceeds the size limit".into()));
        }
        if bytes.len() < HEADER_LEN_V1 {
            return Err(Error::Config("checkpoint truncated".into()));
        }
        if &bytes[..8] != MAGIC {
            return Err(Error::Config(
                "invalid Operant policy checkpoint magic".into(),
            ));
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = u32_at(8);
        let (kind, hidden, obs_dim, obs_stride, n_actions, continuous_dims, body) = match version {
            VERSION_V1 => {
                let hidden = u32_at(12) as usize;
                if hidden != HIDDEN {
                    return Err(Error::Config(format!(
                        "unsupported v1 checkpoint hidden width {hidden}"
                    )));
                }
                (
                    ModelKind::MinGru,
                    hidden,
                    ROW,
                    ROW,
                    0,
                    0,
                    &bytes[HEADER_LEN_V1..],
                )
            }
            VERSION_V2 => {
                if bytes.len() < HEADER_LEN_V2 {
                    return Err(Error::Config("v2 checkpoint truncated".into()));
                }
                let hidden = u32_at(12) as usize;
                let obs_stride = u32_at(16) as usize;
                (
                    ModelKind::MinGru,
                    hidden,
                    obs_stride,
                    obs_stride,
                    0,
                    0,
                    &bytes[HEADER_LEN_V2..],
                )
            }
            VERSION_V3 | VERSION_V4 | VERSION_V5 | VERSION_V6 => {
                let header_len = match version {
                    VERSION_V6 => HEADER_LEN_V6,
                    VERSION_V5 => HEADER_LEN_V5,
                    VERSION_V4 => HEADER_LEN_V4,
                    _ => HEADER_LEN_V3,
                };
                if bytes.len() < header_len {
                    return Err(Error::Config(format!("v{version} checkpoint truncated")));
                }
                let continuous_dims = if version >= VERSION_V4 {
                    u32_at(32) as usize
                } else {
                    0
                };
                if version == VERSION_V4 && continuous_dims == 0 {
                    return Err(Error::Config(
                        "v4 checkpoint has no continuous action dimensions".into(),
                    ));
                }
                let kind = ModelKind::from_u32(u32_at(12)).ok_or_else(|| {
                    Error::Config(format!("unknown checkpoint model kind {}", u32_at(12)))
                })?;
                let hidden = u32_at(16) as usize;
                let obs_dim = u32_at(20) as usize;
                let obs_stride = u32_at(24) as usize;
                let n_actions = u32_at(28) as usize;
                (
                    kind,
                    hidden,
                    obs_dim,
                    obs_stride,
                    n_actions,
                    continuous_dims,
                    &bytes[header_len..],
                )
            }
            other => {
                return Err(Error::Config(format!(
                    "unsupported checkpoint version {other}"
                )));
            }
        };
        let actor_lengths = Self::layout_lengths(kind, hidden, obs_stride)?;
        let branches = if version == VERSION_V6 && u32_at(48) != 0 {
            ActionBranches::from_packed(u32_at(48))?
        } else {
            ActionBranches::default()
        };
        Self::validate_branches(kind, n_actions, continuous_dims, branches)?;
        let critic_meta = if version == VERSION_V5
            || (version == VERSION_V6 && [u32_at(36), u32_at(40), u32_at(44)] != [0; 3])
        {
            if kind != ModelKind::Mlp {
                return Err(Error::Config(
                    "centralized critic checkpoint requires Mlp".into(),
                ));
            }
            let dims = (
                u32_at(36) as usize,
                u32_at(40) as usize,
                u32_at(44) as usize,
            );
            Some((dims, Self::layout_lengths(ModelKind::Mlp, dims.0, dims.2)?))
        } else {
            None
        };
        let expected = actor_lengths.into_iter().sum::<usize>()
            + critic_meta.map_or(0, |(_, lengths)| lengths.into_iter().sum());
        let (floats, rest) = body.as_chunks::<4>();
        if !rest.is_empty() || floats.len() != expected {
            return Err(Error::Config("checkpoint has the wrong size".into()));
        }
        let mut all = floats.iter().map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| all.by_ref().take(n).collect::<Vec<_>>();
        let mut actor = Self::build_checked(
            kind,
            hidden,
            obs_dim,
            obs_stride,
            n_actions,
            continuous_dims,
            take(actor_lengths[0]),
            take(actor_lengths[1]),
            take(actor_lengths[2]),
        )?;
        actor.action_branches = branches;
        if let Some(((hidden, obs_dim, obs_stride), lengths)) = critic_meta {
            actor.critic = Some(Box::new(Self::build_checked(
                ModelKind::Mlp,
                hidden,
                obs_dim,
                obs_stride,
                2,
                0,
                take(lengths[0]),
                take(lengths[1]),
                take(lengths[2]),
            )?));
        }
        Ok(actor)
    }
}

// Set format v1, little endian: magic, u32 version, u32 member count, followed by
// (u32 label bytes, u32 policy bytes, UTF-8 label, complete policy checkpoint) per member.
const SET_MAGIC: &[u8; 8] = b"OPRNTSET";
const SET_VERSION: u32 = 1;
const MAX_MEMBERS: usize = 256;
const MAX_LABEL_BYTES: usize = 255;

/// Saves named policy sets in a single file and reads complete legacy sibling sets.
#[derive(Clone, Copy, Debug)]
pub struct PolicySet;

impl PolicySet {
    /// Derives a sibling path from a trusted filename suffix such as `best`.
    #[must_use]
    pub fn suffixed_path(base: &Path, suffix: &str) -> PathBuf {
        let stem = base
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("policy");
        let ext = base.extension().and_then(|s| s.to_str());
        let file_name = match ext {
            Some(e) if !e.is_empty() => format!("{stem}_{suffix}.{e}"),
            _ => format!("{stem}_{suffix}"),
        };
        base.with_file_name(file_name)
    }

    fn label_key(label: &str) -> Result<String> {
        if label.is_empty()
            || label.len() > MAX_LABEL_BYTES
            || label.ends_with(['.', ' '])
            || label
                .chars()
                .any(|c| c.is_control() || "/\\:<>\"|?*".contains(c))
        {
            return Err(Error::Config(format!("invalid checkpoint label {label:?}")));
        }
        Ok(label.to_lowercase())
    }

    /// Saves one policy file or atomically replaces one named set at `base`.
    ///
    /// Missing labels use `policy_{i}`. The returned path is repeated for each policy.
    /// The file contents are synced before replacement. Linux also syncs the parent directory.
    pub fn save_labeled(
        base: &Path,
        policies: &[PolicyWeights],
        labels: &[&str],
    ) -> Result<Vec<PathBuf>> {
        if policies.is_empty() || policies.len() > MAX_MEMBERS || labels.len() > policies.len() {
            return Err(Error::Config(format!(
                "expected 1..={MAX_MEMBERS} policies and at most one label per policy"
            )));
        }
        let mut seen = HashSet::with_capacity(policies.len());
        let mut names = Vec::with_capacity(policies.len());
        for i in 0..policies.len() {
            let label = labels
                .get(i)
                .map_or_else(|| format!("policy_{i}"), |s| (*s).into());
            if !seen.insert(Self::label_key(&label)?) {
                return Err(Error::Config(format!(
                    "duplicate checkpoint label {label:?}"
                )));
            }
            names.push(label);
        }
        if let [policy] = policies {
            policy.save(base)?;
        } else {
            // Encode before opening the temporary file so invalid weights leave no artifacts.
            let members = policies
                .iter()
                .map(PolicyWeights::encode)
                .collect::<Result<Vec<_>>>()?;
            atomic_write(base, |file| {
                file.write_all(SET_MAGIC)?;
                file.write_all(&SET_VERSION.to_le_bytes())?;
                file.write_all(&(members.len() as u32).to_le_bytes())?;
                for (label, bytes) in names.iter().zip(members) {
                    file.write_all(&(label.len() as u32).to_le_bytes())?;
                    file.write_all(&(bytes.len() as u32).to_le_bytes())?;
                    file.write_all(label.as_bytes())?;
                    file.write_all(&bytes)?;
                }
                Ok(())
            })?;
        }
        Ok(vec![base.to_path_buf(); policies.len()])
    }

    /// Loads named policies in caller order. Explicit aliases can resolve renamed members.
    ///
    /// A set file takes precedence over legacy siblings. Legacy multi-policy loads require
    /// a sibling file for each requested member. A standalone policy can serve one request.
    pub fn load_labeled(
        base: &Path,
        labels: &[&str],
        fallbacks: &[(&str, &str)],
    ) -> Result<(Vec<PolicyWeights>, Vec<PathBuf>)> {
        let mut base_file = match fs::File::open(base) {
            Ok(file) => Some(BufReader::new(file)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(err.into()),
        };
        let mut candidates = Vec::with_capacity(labels.len());
        for &label in labels {
            Self::label_key(label)?;
            let mut names = vec![label];
            for &(_, alias) in fallbacks
                .iter()
                .filter(|(key, _)| key.eq_ignore_ascii_case(label))
            {
                Self::label_key(alias)?;
                names.push(alias);
            }
            candidates.push(names);
        }
        if let Some(file) = &mut base_file
            && file.fill_buf()?.starts_with(SET_MAGIC)
        {
            let members = Self::read_bundle(file)?;
            let mut weights = Vec::with_capacity(labels.len());
            for names in candidates {
                let member = names
                    .iter()
                    .find_map(|name| members.get(&name.to_lowercase()));
                weights.push(
                    member
                        .cloned()
                        .ok_or_else(|| Self::missing(base, names[0]))?,
                );
            }
            return Ok((weights, vec![base.to_path_buf(); labels.len()]));
        }

        let mut weights = Vec::with_capacity(labels.len());
        let mut paths = Vec::with_capacity(labels.len());
        for names in candidates {
            let mut found = None;
            for name in &names {
                let path = Self::suffixed_path(base, &name.to_ascii_lowercase());
                match fs::File::open(&path) {
                    Ok(file) => {
                        found = Some((PolicyWeights::read_from(file)?, path));
                        break;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => return Err(err.into()),
                }
            }
            let (policy, path) = match found {
                Some(member) => member,
                None if labels.len() == 1 => {
                    let file = base_file
                        .take()
                        .ok_or_else(|| Self::missing(base, names[0]))?;
                    (PolicyWeights::read_from(file)?, base.to_path_buf())
                }
                None => return Err(Self::missing(base, names[0])),
            };
            weights.push(policy);
            paths.push(path);
        }
        Ok((weights, paths))
    }

    fn missing(base: &Path, label: &str) -> Error {
        Error::Config(format!(
            "checkpoint member {label:?} not found for {}",
            base.display()
        ))
    }

    fn read_bundle(mut file: impl Read) -> Result<HashMap<String, PolicyWeights>> {
        fn read_u32(file: &mut impl Read) -> Result<u32> {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        }

        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        let version = read_u32(&mut file)?;
        if &magic != SET_MAGIC || version != SET_VERSION {
            return Err(Error::Config(format!(
                "unsupported policy set version {version}"
            )));
        }
        let count = read_u32(&mut file)? as usize;
        if !(2..=MAX_MEMBERS).contains(&count) {
            return Err(Error::Config(format!(
                "invalid policy set member count {count}"
            )));
        }
        let mut members = HashMap::with_capacity(count);
        let mut label = [0; MAX_LABEL_BYTES];
        let mut bytes = Vec::new();
        for _ in 0..count {
            let name_len = read_u32(&mut file)? as usize;
            let policy_len = read_u32(&mut file)? as usize;
            if !(1..=MAX_LABEL_BYTES).contains(&name_len)
                || !(HEADER_LEN_V1..=MAX_POLICY_BYTES).contains(&policy_len)
            {
                return Err(Error::Config("invalid policy set member lengths".into()));
            }
            let label = &mut label[..name_len];
            file.read_exact(label)?;
            let name = std::str::from_utf8(label)
                .map_err(|err| Error::Config(format!("invalid policy set label: {err}")))?;
            let key = Self::label_key(name)?;
            if members.contains_key(&key) {
                return Err(Error::Config(format!(
                    "duplicate checkpoint label {name:?}"
                )));
            }
            bytes.resize(policy_len, 0);
            file.read_exact(&mut bytes)?;
            members.insert(key, PolicyWeights::decode(&bytes)?);
        }
        if file.read(&mut [0])? != 0 {
            return Err(Error::Config("trailing bytes in policy set".into()));
        }
        Ok(members)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::HostPolicy;
    use super::*;

    #[test]
    fn policy_set_rejects_invalid_destinations_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("pack.policy");
        let weights =
            PolicyWeights::new(vec![0.0; ENC_LEN], vec![0.0; GRU_LEN], vec![0.0; DEC_LEN]).unwrap();
        let policies = [weights.clone(), weights];
        for labels in [
            ["team/left", "right"],
            ["LEFT", "left"],
            ["policy_1", "bad\\name"],
        ] {
            assert!(matches!(
                PolicySet::save_labeled(&base, &policies, &labels),
                Err(Error::Config(_))
            ));
        }
        assert!(PolicySet::save_labeled(&base, &policies, &["policy_1"]).is_err());
        assert!(PolicySet::load_labeled(&base, &["one"], &[("one", "team/left")]).is_err());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn bundle_replacement_preserves_the_previous_set_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pack.policy");
        let names = ["LEFT", "EAST"];
        let weights = |value| {
            PolicyWeights::new(vec![value; ENC_LEN], vec![0.0; GRU_LEN], vec![0.0; DEC_LEN])
                .unwrap()
        };
        let original = [weights(1.0), weights(2.0)];
        assert_eq!(
            PolicySet::save_labeled(&path, &original, &names).unwrap(),
            [path.clone(), path.clone()]
        );
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);

        let mut invalid = weights(4.0);
        invalid.enc.clear();
        assert!(PolicySet::save_labeled(&path, &[weights(3.0), invalid], &names).is_err());
        let previous = fs::read(&path).unwrap();
        let fail = atomic_write(&path, |file| {
            file.write_all(&previous[..previous.len() / 2])?;
            assert_eq!(PolicySet::load_labeled(&path, &names, &[])?.0, original);
            Err(std::io::Error::other("injected checkpoint write failure").into())
        });
        assert!(fail.is_err());
        assert_eq!(fs::read(&path).unwrap(), previous);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);

        let stale = PolicySet::suffixed_path(&path, "left");
        weights(99.0).save(&stale).unwrap();
        assert_eq!(
            PolicySet::load_labeled(&path, &["east", "left"], &[])
                .unwrap()
                .0,
            [original[1].clone(), original[0].clone()]
        );
        assert!(PolicySet::load_labeled(&path, &["missing"], &[]).is_err());
        assert!(
            PolicyWeights::load(&path)
                .unwrap_err()
                .to_string()
                .contains("Select a label")
        );

        let mut old_reader = fs::File::open(&path).unwrap();
        let next = [weights(3.0), weights(4.0)];
        PolicySet::save_labeled(&path, &next, &names).unwrap();
        assert_eq!(PolicySet::load_labeled(&path, &names, &[]).unwrap().0, next);
        assert_eq!(
            PolicySet::read_bundle(&mut old_reader).unwrap()["left"],
            original[0]
        );

        let mut oversized = previous.clone();
        oversized[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut duplicate = previous.clone();
        let right = 24 + names[0].len() + original[0].encode().unwrap().len() + 8;
        duplicate[right..right + names[1].len()].copy_from_slice(b"left");
        let mut trailing = previous.clone();
        trailing.push(0);
        for corrupt in [
            &oversized[..],
            &duplicate,
            &trailing,
            &previous[..previous.len() - 1],
        ] {
            assert!(PolicySet::read_bundle(corrupt).is_err());
        }
    }

    #[test]
    fn legacy_members_require_a_complete_set() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pack.policy");
        let weights =
            PolicyWeights::new(vec![1.0; ENC_LEN], vec![0.0; GRU_LEN], vec![0.0; DEC_LEN]).unwrap();
        weights.save(&path).unwrap();
        let left = PolicySet::suffixed_path(&path, "old_left");
        let right = PolicySet::suffixed_path(&path, "right");
        weights.save(&left).unwrap();
        let names = ["LEFT", "RIGHT"];
        let aliases = [("left", "old_left")];
        assert!(PolicySet::load_labeled(&path, &names, &aliases).is_err());
        weights.save(&right).unwrap();
        assert_eq!(
            PolicySet::load_labeled(&path, &names, &aliases).unwrap(),
            (vec![weights.clone(), weights], vec![left, right])
        );
    }

    #[test]
    fn checkpoint_roundtrip_and_validation() {
        let w = PolicyWeights::new(
            (0..ENC_LEN).map(|i| i as f32 * 0.5).collect(),
            (0..GRU_LEN).map(|i| -(i as f32)).collect(),
            vec![0.25; DEC_LEN],
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.policy");
        let other_file = dir.path().join("p.tmp");
        fs::write(&other_file, b"keep this file").unwrap();
        w.save(&path).unwrap();
        assert_eq!(PolicyWeights::load(&path).unwrap(), w);
        assert_eq!(fs::read(&other_file).unwrap(), b"keep this file");
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"extra")
            .unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        w.save(&path).unwrap();
        assert_eq!(PolicyWeights::load(&path).unwrap(), w);

        // v2 checkpoint with hidden = 64, obs_stride = 64.
        let w64 = PolicyWeights::with_dims(
            64,
            64,
            vec![0.01; 64 * 64],
            vec![-0.02; 2 * 64 * 256],
            vec![0.03; 64 * 16],
        )
        .unwrap();
        let path64 = dir.path().join("p64.policy");
        w64.save(&path64).unwrap();
        let loaded64 = PolicyWeights::load(&path64).unwrap();
        assert_eq!(loaded64, w64);
        let mut pol64 = HostPolicy::new(loaded64);
        let mut logits64 = [0.0_f32; 9];
        let val = pol64.forward_into(&[0.5; 48], &mut logits64, true);
        assert!(logits64.iter().all(|v| v.is_finite()) && val.is_finite());
        assert!(pol64.act_greedy_n(&[0.5; 48], 9, true) < 9);

        // PolicySet labeled save + legacy fallback load round-trip.
        let set_base = dir.path().join("pack.policy");
        let saved_paths =
            PolicySet::save_labeled(&set_base, &[w.clone(), w.clone()], &["DEFENDER", "DIVER"])
                .unwrap();
        assert_eq!(saved_paths.len(), 2);
        let (reloaded, _) = PolicySet::load_labeled(
            &set_base,
            &["DEFENDER", "ENFORCER"],
            &[("enforcer", "diver")],
        )
        .unwrap();
        assert_eq!(reloaded, vec![w.clone(), w.clone()]);

        // v3 self-describing MinGru & Mlp checkpoints + zero-alloc forward_into + Arc sharing.
        let w_v3 = PolicyWeights::new_mingru(
            64,
            48,
            64,
            9,
            vec![0.01; 64 * 64],
            vec![-0.02; 2 * 64 * 256],
            vec![0.03; 64 * 16],
        )
        .unwrap();
        let path_v3 = dir.path().join("p_v3.policy");
        w_v3.save(&path_v3).unwrap();
        let loaded_v3 = Arc::new(PolicyWeights::load(&path_v3).unwrap());
        assert_eq!(*loaded_v3, w_v3);
        let mut s1 = HostPolicy::from_shared(Arc::clone(&loaded_v3));
        let mut s2 = HostPolicy::from_shared(loaded_v3);
        let mut buf1 = [0.0_f32; 9];
        let mut buf2 = [0.0_f32; 9];
        let v1 = s1.forward_into(&[0.5; 48], &mut buf1, true);
        let v2 = s2.forward_into(&[0.5; 48], &mut buf2, true);
        assert_eq!(buf1, buf2);
        assert_eq!(v1, v2);

        let w_mlp = PolicyWeights::new_mlp(
            32,
            4,
            16,
            2,
            vec![0.05; 16 * 32],
            vec![-0.04; 32 * 32],
            vec![0.02; 32 * 16],
        )
        .unwrap();
        let path_mlp = dir.path().join("mlp.policy");
        w_mlp.save(&path_mlp).unwrap();
        let loaded_mlp = PolicyWeights::load(&path_mlp).unwrap();
        assert_eq!(loaded_mlp, w_mlp);
        let mut mlp_host = HostPolicy::new(loaded_mlp);
        let mut mlogits = [0.0_f32; 2];
        let mval = mlp_host.forward_into(&[0.1, -0.2, 0.3, -0.4], &mut mlogits, true);
        assert!(mlogits.iter().all(|v| v.is_finite()) && mval.is_finite());

        let continuous = PolicyWeights::build_checked(
            ModelKind::Mlp,
            32,
            4,
            16,
            0,
            3,
            vec![0.05; 16 * 32],
            vec![0.04; 32 * 32],
            vec![0.02; 32 * 16],
        )
        .unwrap();
        let path_continuous = dir.path().join("continuous.policy");
        continuous.save(&path_continuous).unwrap();
        let mut legacy = fs::read(&path_continuous).unwrap();
        assert_eq!(legacy[8..12], VERSION_V6.to_le_bytes());
        legacy[8..12].copy_from_slice(&VERSION_V4.to_le_bytes());
        legacy.drain(HEADER_LEN_V4..HEADER_LEN_V6);
        fs::write(&path, legacy).unwrap();
        assert_eq!(PolicyWeights::load(&path).unwrap(), continuous);
        let loaded = PolicyWeights::load(&path_continuous).unwrap();
        assert_eq!(loaded, continuous);
        assert!(
            loaded
                .validate_compatible(ModelKind::Mlp, 32, 4, 16, 3)
                .is_err()
        );
        assert!(
            loaded
                .validate_actions(ModelKind::Mlp, 32, 4, 16, 0, 2, ActionBranches::default())
                .is_err()
        );
        let mut host = HostPolicy::new(loaded);
        let mut actions = [0.0; 3];
        assert!(host.try_act_greedy(&[0.5; 4], true).is_err());
        let value = host.act_continuous_into(&[0.5; 4], &mut actions).unwrap();
        let mut means = [0.0; 3];
        assert_eq!(value, host.forward_into(&[0.5; 4], &mut means, true));
        assert_eq!(actions, means.map(f32::tanh));

        let critic = PolicyWeights::new_mlp(
            32,
            12,
            16,
            2,
            vec![0.03; 16 * 32],
            vec![0.04; 32 * 32],
            vec![0.05; 32 * 16],
        )
        .unwrap();
        for mut actor in [w_mlp.clone(), continuous] {
            actor.critic = Some(Box::new(critic.clone()));
            actor.save(&path).unwrap();
            assert_eq!(PolicyWeights::load(&path).unwrap(), actor);
            let mut truncated = fs::read(&path).unwrap();
            assert_eq!(truncated[8..12], VERSION_V6.to_le_bytes());
            truncated.pop();
            fs::write(&path, truncated).unwrap();
            assert!(PolicyWeights::load(&path).is_err());
            actor.save(&path).unwrap();
            let mut legacy = fs::read(&path).unwrap();
            legacy[8..12].copy_from_slice(&VERSION_V5.to_le_bytes());
            legacy.drain(HEADER_LEN_V5..HEADER_LEN_V6);
            fs::write(&path, legacy).unwrap();
            assert_eq!(PolicyWeights::load(&path).unwrap(), actor);
        }

        let branches = ActionBranches::new(&[3, 2]).unwrap();
        let mut multi = PolicyWeights::new_mlp(
            32,
            4,
            16,
            5,
            vec![0.05; 16 * 32],
            vec![0.04; 32 * 32],
            vec![0.02; 32 * 16],
        )
        .unwrap();
        multi.action_branches = branches;
        for attached in [None, Some(Box::new(critic.clone()))] {
            multi.critic = attached;
            multi.save(&path).unwrap();
            let loaded = PolicyWeights::load(&path).unwrap();
            assert_eq!(loaded, multi);
            let mut host = HostPolicy::new(loaded);
            let mut actions = [0; 2];
            assert!(host.try_act_greedy(&[0.5; 4], false).is_err());
            let value = host
                .act_multi_discrete_into(&[0.5; 4], &mut actions)
                .unwrap();
            assert!(value.is_finite());
            assert_eq!(actions, [2, 1]);
        }
        assert!(
            multi
                .validate_actions(
                    ModelKind::Mlp,
                    32,
                    4,
                    16,
                    5,
                    0,
                    ActionBranches::new(&[2, 3]).unwrap()
                )
                .is_err()
        );

        fs::write(&path, b"OPRNTPOL\x01\0\0\0 \0\0\0short").unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        fs::write(&path, b"not a checkpoint at all").unwrap();
        assert!(PolicyWeights::load(&path).is_err());
        assert!(PolicyWeights::new(vec![], vec![], vec![]).is_err());

        // Warm-start compatibility: v3 validates exact obs_dim & n_actions; legacy v2 checks stride only.
        w_v3.validate_compatible(ModelKind::MinGru, 64, 48, 64, 9)
            .unwrap();
        assert!(
            w_v3.validate_compatible(ModelKind::MinGru, 64, 40, 64, 9)
                .is_err()
        );
        assert!(
            w_v3.validate_compatible(ModelKind::MinGru, 64, 48, 64, 4)
                .is_err()
        );
        assert!(
            w_v3.validate_compatible(ModelKind::Mlp, 64, 48, 64, 9)
                .is_err()
        );
        w64.validate_compatible(ModelKind::MinGru, 64, 48, 64, 9)
            .unwrap();
        assert!(
            w64.validate_compatible(ModelKind::MinGru, 64, 48, 32, 9)
                .is_err()
        );
        w_mlp
            .validate_compatible(ModelKind::Mlp, 32, 4, 16, 2)
            .unwrap();
        assert!(
            w_mlp
                .validate_compatible(ModelKind::Mlp, 32, 8, 16, 2)
                .is_err()
        );
    }
}
