//! Host-side stats readback (pinned host staging + single async sync) and per-slot
//! [`crate::metrics::SlotTag`] / custom metric aggregation.

use std::sync::Arc;
use std::time::Instant;

use cuda_core::PinnedHostBuffer;
use cutile::prelude::DeviceOp;

use super::Ppo;
use crate::env::{Env, ROW};
use crate::metrics::{
    EpisodeStats, MetricAgg, MetricSpec, MetricValue, PpoStats, TagAxisStats, TagGroupStats,
};
use crate::policy::Policy;
use crate::{CudaStream, Error, GpuTensor, Result};

/// Preallocated page-locked host staging buffers for zero-allocation, single-sync [`Ppo::read_stats`].
pub(super) struct StatsReadback {
    loss: PinnedHostBuffer<f32>,
    actions: PinnedHostBuffer<f32>,
    ep_m: PinnedHostBuffer<f64>,
    pst: PinnedHostBuffer<f32>,
    metrics: PinnedHostBuffer<f32>,
}

impl StatsReadback {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        trainable_count: usize,
        agents: usize,
        use_per_slot: bool,
        metric_stride: usize,
        discrete: bool,
    ) -> Result<Self> {
        let ctx = stream.context();
        Ok(Self {
            loss: PinnedHostBuffer::zeroed(ctx, trainable_count * ROW)?,
            actions: PinnedHostBuffer::zeroed(ctx, if discrete { agents } else { 0 })?,
            ep_m: PinnedHostBuffer::zeroed(ctx, if use_per_slot { 0 } else { 4 })?,
            pst: PinnedHostBuffer::zeroed(ctx, if use_per_slot { agents * 8 } else { 0 })?,
            metrics: PinnedHostBuffer::zeroed(
                ctx,
                if use_per_slot {
                    agents * metric_stride
                } else {
                    0
                },
            )?,
        })
    }
}

/// Enqueues an async device-to-host DMA copy from contiguous `src` into `dst[offset..offset + src.size()]`.
///
/// # Safety
/// The caller must synchronize `stream` before reading, mutating, or dropping `dst`.
unsafe fn enqueue_dtoh_pinned<T: cuda_core::DType + cuda_core::DeviceCopy>(
    dst: &mut PinnedHostBuffer<T>,
    offset: usize,
    src: &GpuTensor<T>,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    let n = src.size();
    if offset.checked_add(n).is_none_or(|end| end > dst.len()) {
        return Err(Error::Config(format!(
            "pinned readback buffer overflow: offset {offset} + {n} > len {}",
            dst.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    stream.context().bind_to_thread()?;
    let num_bytes = n * core::mem::size_of::<T>();
    // SAFETY: `offset + n <= dst.len()`, `dst` is page-locked memory in `stream`'s context, `src`
    // is a contiguous device tensor of `num_bytes` bytes, `stream` belongs to the bound context,
    // and the caller synchronizes `stream` before reading or dropping `dst`.
    unsafe {
        cuda_core::memory::memcpy_dtoh_async(
            dst.as_mut_ptr().add(offset),
            src.device_pointer().cu_deviceptr(),
            num_bytes,
            stream.cu_stream(),
        )?;
    }
    Ok(())
}

impl<E: Env, M: Policy> Ppo<E, M> {
    /// Cosine learning rate matching the on-device `lr_sched` kernel at the latest iteration.
    #[must_use]
    pub(super) fn current_lr(&self) -> f32 {
        let base = self.cfg.lr;
        let min_lr = base * self.cfg.min_lr_ratio;
        let i = self.iter_count.saturating_sub(1) as f32;
        let u = (i / self.total_epochs).min(1.0);
        min_lr + 0.5 * (base - min_lr) * (1.0 + (core::f32::consts::PI * u).cos())
    }

    /// Reads completed-episode stats, PPO diagnostics, live action distribution, custom environment
    /// metrics, and multi-axis [`crate::metrics::SlotTag`] breakdowns since the previous call.
    ///
    /// Enqueues `stats_graph` and all device-to-host copies into preallocated page-locked buffers
    /// asynchronously, then synchronizes `self.stream` once.
    pub fn read_stats(&mut self) -> Result<PpoStats> {
        let fast_path = self.slot_tags.is_empty()
            && self.metric_specs.is_empty()
            && self.policy_names.len() == 1;

        let enqueued: Result<()> = (|| {
            // SAFETY: `self.stats_graph` points into buffers owned by `self`, and we synchronize
            // `self.stream` immediately below before reading or dropping any pinned buffer.
            unsafe {
                self.stats_graph.launch().async_on(&self.stream)?;
                for (i, loss_m) in self.loss_m_list.iter().enumerate() {
                    enqueue_dtoh_pinned(&mut self.readback.loss, i * ROW, loss_m, &self.stream)?;
                }
                if self.iter_count > 0 && self.n_actions != 0 {
                    enqueue_dtoh_pinned(&mut self.readback.actions, 0, &self.io.act, &self.stream)?;
                }
                if fast_path {
                    enqueue_dtoh_pinned(&mut self.readback.ep_m, 0, &self.ep_m, &self.stream)?;
                } else {
                    let mut off = 0usize;
                    for pst in &self.pst_list {
                        enqueue_dtoh_pinned(&mut self.readback.pst, off, pst, &self.stream)?;
                        off += pst.size();
                    }
                    if let Some(ma) = &self.metric_accum {
                        enqueue_dtoh_pinned(
                            &mut self.readback.metrics,
                            0,
                            &ma.m_tot,
                            &self.stream,
                        )?;
                    }
                }
            }
            Ok(())
        })();
        // Always drain `self.stream` even if an intermediate enqueue failed so no in-flight DMA
        // can ever outlive `self.readback`'s pinned memory.
        let synced = self.stream.synchronize();
        enqueued?;
        synced?;

        let now = Instant::now();
        let dt = now.duration_since(self.last_read_time).as_secs_f64();
        let d_iters = self.iter_count.saturating_sub(self.last_read_iter);
        let sps = if dt > 0.0 && d_iters > 0 {
            (d_iters as u64 * self.steps_per_iteration()) as f64 / dt
        } else {
            0.0
        };
        self.last_read_iter = self.iter_count;
        self.last_read_time = now;

        let mut l = [0.0f32; ROW];
        if !self.loss_m_list.is_empty() {
            let inv_k = 1.0 / (self.loss_m_list.len() as f32);
            for (index, chunk) in self
                .readback
                .loss
                .as_slice()
                .as_chunks::<ROW>()
                .0
                .iter()
                .enumerate()
            {
                check_diagnostics(chunk, index, self.iter_count)?;
                for (dst, &src) in l.iter_mut().zip(chunk) {
                    *dst += src * inv_k;
                }
            }
        }
        let mean_ret = f64::from(l[5]);
        let mean_ret2 = f64::from(l[6]);
        let mean_err2 = f64::from(l[7]);
        let mean_err = f64::from(l[8]);
        let var_ret = (mean_ret2 - mean_ret * mean_ret).max(0.0);
        let var_err = (mean_err2 - mean_err * mean_err).max(0.0);
        let explained_var = if var_ret > 1e-8 {
            (1.0 - var_err / var_ret) as f32
        } else {
            0.0
        };

        let action_dist = if self.iter_count > 0 && self.n_actions != 0 {
            let mut counts = vec![0u64; self.n_actions];
            for &a_val in self.readback.actions.as_slice() {
                let idx = a_val.round() as isize;
                if let Ok(u) = usize::try_from(idx)
                    && u < self.n_actions
                {
                    counts[u] += 1;
                }
            }
            let inv_a = 1.0 / (self.cfg.agents as f32);
            counts.into_iter().map(|c| c as f32 * inv_a).collect()
        } else {
            Vec::new()
        };

        let (episodes, metrics, tags) = if fast_path {
            let ep = self.readback.ep_m.as_slice();
            let [dl, dc, dr] = [0, 1, 2].map(|i| ep[i] - self.prev[i]);
            self.prev = [ep[0], ep[1], ep[2]];
            let episodes = (dc > 0.0).then_some(EpisodeStats {
                count: dc.round().max(0.0) as u64,
                mean_len: (dl / dc) as f32,
                mean_return: (dr / dc) as f32,
            });
            (episodes, Vec::new(), Vec::new())
        } else {
            self.aggregate_per_slot_stats()
        };

        Ok(PpoStats {
            iter: self.iter_count,
            total_steps: self.iter_count as u64 * self.steps_per_iteration(),
            sps,
            lr: self.current_lr(),
            episodes,
            policy_loss: l[0],
            value_loss: l[1],
            entropy: l[2],
            approx_kl: l[3],
            clip_frac: l[4],
            explained_var,
            action_names: self.action_names.clone(),
            action_dist,
            metrics,
            tags,
        })
    }

    /// Aggregates per-slot episode totals and custom GPU metrics globally and across all `slot_tags`
    /// from the already-synchronized pinned staging buffers.
    fn aggregate_per_slot_stats(
        &mut self,
    ) -> (Option<EpisodeStats>, Vec<MetricValue>, Vec<TagAxisStats>) {
        let a = self.cfg.agents;
        let k = self.metric_specs.len();
        let pst_h = self.readback.pst.as_slice();
        let m_tot_h = self.readback.metrics.as_slice();
        let m_stride = self.metric_accum.as_ref().map_or(0, |ma| ma.stride);

        let mut g_ep = [0.0f64; 3];
        let mut g_m = vec![0.0f64; k];
        let mut axis_ep: Vec<Vec<[f64; 3]>> = self
            .slot_tags
            .iter()
            .map(|t| vec![[0.0; 3]; t.labels.len()])
            .collect();
        let mut axis_m: Vec<Vec<f64>> = self
            .slot_tags
            .iter()
            .map(|t| vec![0.0; t.labels.len() * k])
            .collect();

        for slot in 0..a {
            let base = slot * 8;
            let tot = [
                f64::from(pst_h[base + 4]),
                f64::from(pst_h[base + 5]),
                f64::from(pst_h[base + 6]),
            ];
            let prev = self.prev_slot_ep[slot];
            let dl = tot[0] - prev[0];
            let dc = tot[1] - prev[1];
            let dr = tot[2] - prev[2];
            self.prev_slot_ep[slot] = tot;

            g_ep[0] += dl;
            g_ep[1] += dc;
            g_ep[2] += dr;

            for (ax_i, tag) in self.slot_tags.iter().enumerate() {
                let gid = usize::from(tag.slot_ids[slot]);
                axis_ep[ax_i][gid][0] += dl;
                axis_ep[ax_i][gid][1] += dc;
                axis_ep[ax_i][gid][2] += dr;
            }

            if k > 0 {
                let m_base = slot * m_stride;
                let p_base = slot * k;
                for m_i in 0..k {
                    let cur_m = f64::from(m_tot_h[m_base + m_i]);
                    let dm = cur_m - self.prev_slot_m[p_base + m_i];
                    self.prev_slot_m[p_base + m_i] = cur_m;
                    g_m[m_i] += dm;
                    for (ax_i, tag) in self.slot_tags.iter().enumerate() {
                        let gid = usize::from(tag.slot_ids[slot]);
                        axis_m[ax_i][gid * k + m_i] += dm;
                    }
                }
            }
        }

        let (episodes, metrics) = finalize_group(g_ep, &g_m, &self.metric_specs);
        let tags = self
            .slot_tags
            .iter()
            .enumerate()
            .map(|(ax_i, tag)| {
                let groups = tag
                    .labels
                    .iter()
                    .enumerate()
                    .map(|(gid, label)| {
                        let m_slice = if k > 0 {
                            &axis_m[ax_i][gid * k..(gid + 1) * k]
                        } else {
                            &[]
                        };
                        let (ep, mv) =
                            finalize_group(axis_ep[ax_i][gid], m_slice, &self.metric_specs);
                        TagGroupStats {
                            label: label.clone(),
                            episodes: ep,
                            metrics: mv,
                        }
                    })
                    .collect();
                TagAxisStats {
                    axis: tag.axis.clone(),
                    groups,
                }
            })
            .collect();

        (episodes, metrics, tags)
    }
}

/// Converts raw `[delta_len, delta_count, delta_ret]` and custom metric deltas into typed summaries.
fn finalize_group(
    ep: [f64; 3],
    m_sums: &[f64],
    specs: &[MetricSpec],
) -> (Option<EpisodeStats>, Vec<MetricValue>) {
    let [dl, dc, dr] = ep;
    if dc <= 0.0 {
        return (None, Vec::new());
    }
    let episodes = Some(EpisodeStats {
        count: dc.round().max(0.0) as u64,
        mean_len: (dl / dc) as f32,
        mean_return: (dr / dc) as f32,
    });
    let metrics = specs
        .iter()
        .zip(m_sums)
        .map(|(spec, &ms)| {
            let value = match spec.agg {
                MetricAgg::Sum => (ms / dc) as f32,
                MetricAgg::Mean => {
                    if dl > 0.0 {
                        (ms / dl) as f32
                    } else {
                        0.0
                    }
                }
            };
            MetricValue {
                name: spec.name.to_string(),
                agg: spec.agg,
                value,
            }
        })
        .collect();
    (episodes, metrics)
}

// Inspect the already synchronized host sample. No extra readback or device synchronization.
fn check_diagnostics(row: &[f32; ROW], policy: usize, iteration: usize) -> Result<()> {
    const FIELDS: [&str; 9] = [
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_frac",
        "mean_return",
        "mean_squared_return",
        "mean_squared_error",
        "mean_error",
    ];
    for (field, value) in FIELDS.iter().zip(row) {
        if !value.is_finite() {
            return Err(Error::Config(format!(
                "non-finite {field} for trainable policy {policy} at iteration {iteration}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagnostics_identify_the_failing_policy_before_aggregation() {
        let mut row = [0.0; ROW];
        check_diagnostics(&row, 0, 0).unwrap();
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            row[3] = bad;
            let error = check_diagnostics(&row, 2, 12).unwrap_err().to_string();
            assert!(error.contains("approx_kl") && error.contains("policy 2 at iteration 12"));
        }
    }
}
