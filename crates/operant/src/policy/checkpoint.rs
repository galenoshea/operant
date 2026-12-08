//! Binary checkpoint serialization (`v1`/`v2`/`v3`), [`PolicyWeights`], and [`PolicySet`].

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, Result};

pub(super) const ROW: usize = 16;

/// Default recurrent hidden width.
pub(super) const HIDDEN: usize = 32;
#[cfg(test)]
const ENC_LEN: usize = 16 * HIDDEN;
#[cfg(test)]
const GRU_LEN: usize = 2 * HIDDEN * 128;
#[cfg(test)]
const DEC_LEN: usize = HIDDEN * 16;
const MAGIC: &[u8; 8] = b"OPRNTPOL";
const VERSION_V1: u32 = 1;
const VERSION_V2: u32 = 2;
const VERSION_V3: u32 = 3;
const HEADER_LEN_V1: usize = 16;
const HEADER_LEN_V2: usize = 20;
const HEADER_LEN_V3: usize = 32;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` atomically to `path` via a unique sibling temp file + `fs::rename` (pure `std`).
fn atomic_write_bytes(path: &Path, parent: &Path, bytes: &[u8]) -> std::io::Result<()> {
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
                let res = file.write_all(bytes).and_then(|()| file.flush());
                drop(file);
                if let Err(err) = res {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
                if let Err(err) = fs::rename(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(err);
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate unique temp file for checkpoint",
    ))
}

/// Architecture tag stored inside [`PolicyWeights`] and `v3` binary checkpoints.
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
    /// Input projection `[obs_stride, hidden]` (`MinGru` encoder / `Mlp` layer-1 `w1`).
    pub enc: Vec<f32>,
    /// Middle weights: `MinGru` `[2, hidden, 4 * hidden]` or `Mlp` layer-2 `w2` `[hidden, hidden]`.
    pub gru: Vec<f32>,
    /// Output head `[hidden, 16]`: columns `0..n_actions` action logits, column `n_actions` value.
    pub dec: Vec<f32>,
}

impl PolicyWeights {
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
        enc: Vec<f32>,
        gru: Vec<f32>,
        dec: Vec<f32>,
    ) -> Result<Self> {
        if !matches!(hidden, 32 | 64 | 128) || !matches!(obs_stride, 16 | 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "unsupported PolicyWeights dims (hidden = {hidden}, obs_stride = {obs_stride})"
            )));
        }
        if obs_dim == 0 || obs_dim > obs_stride {
            return Err(Error::Config(format!(
                "obs_dim ({obs_dim}) must be in 1..={obs_stride}"
            )));
        }
        if n_actions != 0 && !(2..=ROW - 1).contains(&n_actions) {
            return Err(Error::Config(format!(
                "n_actions ({n_actions}) must be 0 or in 2..={}",
                ROW - 1
            )));
        }
        let enc_len = obs_stride * hidden;
        let mid_len = match kind {
            ModelKind::MinGru => 2 * hidden * (4 * hidden),
            ModelKind::Mlp => hidden * hidden,
        };
        let dec_len = hidden * ROW;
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
            enc,
            gru,
            dec,
        })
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

    /// Writes a binary checkpoint atomically via a temp file.
    ///
    /// Writes `v3` (`MAGIC | 3u32 | kind | hidden | obs_dim | obs_stride | n_actions | floats`) when
    /// `kind == Mlp` or exact metadata (`n_actions > 0` / `obs_dim != obs_stride`) is present, and
    /// `v1`/`v2` for legacy `MinGru` weights constructed via [`Self::new`] / [`Self::with_dims`].
    pub fn save(&self, path: &Path) -> Result<()> {
        let enc_len = self.obs_stride * self.hidden;
        let mid_len = match self.kind {
            ModelKind::MinGru => 2 * self.hidden * (4 * self.hidden),
            ModelKind::Mlp => self.hidden * self.hidden,
        };
        let dec_len = self.hidden * ROW;
        if !matches!(self.hidden, 32 | 64 | 128)
            || !matches!(self.obs_stride, 16 | 32 | 64 | 128)
            || self.obs_dim == 0
            || self.obs_dim > self.obs_stride
            || (self.enc.len(), self.gru.len(), self.dec.len()) != (enc_len, mid_len, dec_len)
        {
            return Err(Error::Config("invalid policy weight sizes".into()));
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let use_v3 =
            self.kind != ModelKind::MinGru || self.n_actions > 0 || self.obs_dim != self.obs_stride;
        let is_v1 = !use_v3 && self.hidden == HIDDEN && self.obs_stride == ROW;
        let header_len = if use_v3 {
            HEADER_LEN_V3
        } else if is_v1 {
            HEADER_LEN_V1
        } else {
            HEADER_LEN_V2
        };
        let mut buf =
            Vec::with_capacity(header_len + size_of::<f32>() * (enc_len + mid_len + dec_len));
        buf.extend_from_slice(MAGIC);
        if use_v3 {
            buf.extend_from_slice(&VERSION_V3.to_le_bytes());
            buf.extend_from_slice(&(self.kind as u32).to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_dim as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_stride as u32).to_le_bytes());
            buf.extend_from_slice(&(self.n_actions as u32).to_le_bytes());
        } else if is_v1 {
            buf.extend_from_slice(&VERSION_V1.to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        } else {
            buf.extend_from_slice(&VERSION_V2.to_le_bytes());
            buf.extend_from_slice(&(self.hidden as u32).to_le_bytes());
            buf.extend_from_slice(&(self.obs_stride as u32).to_le_bytes());
        }
        for v in self.enc.iter().chain(&self.gru).chain(&self.dec) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        atomic_write_bytes(path, parent, &buf)?;
        Ok(())
    }

    /// Loads and validates a `v1`, `v2`, or `v3` checkpoint written by [`Self::save`].
    pub fn load(path: &Path) -> Result<Self> {
        // Max checkpoint size (hidden = 128, obs_stride = 128): ~600 KiB.
        const MAX_BYTES: u64 = 1024 * 1024;
        let mut bytes = Vec::new();
        fs::File::open(path)
            .and_then(|file| file.take(MAX_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        if bytes.len() < HEADER_LEN_V1 {
            return Err(Error::Config("checkpoint truncated".into()));
        }
        if &bytes[..8] != MAGIC {
            return Err(Error::Config(format!(
                "{} is not an Operant policy checkpoint",
                path.display()
            )));
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let version = u32_at(8);
        let (kind, hidden, obs_dim, obs_stride, n_actions, body) = match version {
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
                    &bytes[HEADER_LEN_V2..],
                )
            }
            VERSION_V3 => {
                if bytes.len() < HEADER_LEN_V3 {
                    return Err(Error::Config("v3 checkpoint truncated".into()));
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
                    &bytes[HEADER_LEN_V3..],
                )
            }
            other => {
                return Err(Error::Config(format!(
                    "unsupported checkpoint version {other}"
                )));
            }
        };
        if !matches!(hidden, 32 | 64 | 128) || !matches!(obs_stride, 16 | 32 | 64 | 128) {
            return Err(Error::Config(format!(
                "unsupported checkpoint dims (hidden {hidden}, obs_stride {obs_stride})"
            )));
        }
        let enc_len = obs_stride * hidden;
        let mid_len = match kind {
            ModelKind::MinGru => 2 * hidden * (4 * hidden),
            ModelKind::Mlp => hidden * hidden,
        };
        let dec_len = hidden * ROW;
        let (floats, rest) = body.as_chunks::<4>();
        if !rest.is_empty() || floats.len() != enc_len + mid_len + dec_len {
            return Err(Error::Config("checkpoint has the wrong size".into()));
        }
        let mut all = floats.iter().map(|b| f32::from_le_bytes(*b));
        let mut take = |n: usize| all.by_ref().take(n).collect::<Vec<_>>();
        let (enc, gru, dec) = (take(enc_len), take(mid_len), take(dec_len));
        Self::build_checked(kind, hidden, obs_dim, obs_stride, n_actions, enc, gru, dec)
    }
}

/// Helper for saving and loading single- or multi-policy checkpoint sets (`num_policies >= 1`).
///
/// For a single policy, writes directly to `base`. For multiple policies with labels `L`, writes
/// `<stem>_{label}.<ext>` for every policy (lowercased) and also writes policy 0 to `base` for
/// backwards-compatible single-file loading.
#[derive(Clone, Copy, Debug)]
pub struct PolicySet;

impl PolicySet {
    /// Derives a suffixed sibling path (e.g. `checkpoints/rlcing.policy` + `"best"` -> `checkpoints/rlcing_best.policy`).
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

    /// Saves `policies` to `base` (and sibling `<stem>_{label}.<ext>` files when `policies.len() > 1`).
    ///
    /// If `labels` is shorter than `policies`, remaining policies use `policy_{i}`.
    pub fn save_labeled(
        base: &Path,
        policies: &[PolicyWeights],
        labels: &[&str],
    ) -> Result<Vec<PathBuf>> {
        if policies.is_empty() {
            return Err(Error::Config(
                "PolicySet::save_labeled requires at least one policy".into(),
            ));
        }
        policies[0].save(base)?;
        if policies.len() == 1 {
            return Ok(vec![base.to_path_buf()]);
        }
        let mut saved = Vec::with_capacity(policies.len());
        for (i, w) in policies.iter().enumerate() {
            let suffix = labels
                .get(i)
                .map(|l| l.to_ascii_lowercase())
                .unwrap_or_else(|| format!("policy_{i}"));
            let role_path = Self::suffixed_path(base, &suffix);
            w.save(&role_path)?;
            saved.push(role_path);
        }
        Ok(saved)
    }

    /// Loads `labels.len()` policies from sibling `<stem>_{label}.<ext>` files (trying optional
    /// `(label, legacy_alias)` fallbacks and finally `base`), returning `(weights, resolved_paths)`.
    pub fn load_labeled(
        base: &Path,
        labels: &[&str],
        fallbacks: &[(&str, &str)],
    ) -> Result<(Vec<PolicyWeights>, Vec<PathBuf>)> {
        let mut weights = Vec::with_capacity(labels.len());
        let mut paths = Vec::with_capacity(labels.len());
        for &raw_label in labels {
            let label = raw_label.to_ascii_lowercase();
            let primary = Self::suffixed_path(base, &label);
            let chosen = if primary.exists() {
                primary
            } else if let Some(alt) = fallbacks
                .iter()
                .filter(|(k, _)| k.eq_ignore_ascii_case(&label))
                .map(|(_, alias)| Self::suffixed_path(base, &alias.to_ascii_lowercase()))
                .find(|p| p.exists())
            {
                alt
            } else if base.exists() {
                base.to_path_buf()
            } else {
                return Err(Error::Config(format!(
                    "checkpoint not found for '{raw_label}' (tried {} and {})",
                    primary.display(),
                    base.display()
                )));
            };
            weights.push(PolicyWeights::load(&chosen)?);
            paths.push(chosen);
        }
        Ok((weights, paths))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::HostPolicy;
    use super::*;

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
