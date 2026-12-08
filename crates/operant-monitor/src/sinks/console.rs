//! Headless ANSI console table & sparkline reporter.

use std::fmt::Write as _;
use std::io::{self, Write};

use operant::Result;
use operant::metrics::PpoStats;

use super::RunSink;

const SPARK_CHARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Formatted terminal reporter with aligned tables, PPO health summary, action distribution,
/// custom environment metrics, multi-axis tag breakdowns, and Unicode return sparklines.
pub struct ConsoleReporter<W: Write = io::Stdout> {
    out: W,
    title: Option<String>,
    return_history: Vec<f32>,
    spark_width: usize,
    max_tag_metrics: usize,
}

impl ConsoleReporter<io::Stdout> {
    /// Creates a reporter writing to standard output.
    #[must_use]
    pub fn stdout() -> Self {
        Self::to_writer(io::stdout())
    }
}

impl<W: Write> ConsoleReporter<W> {
    /// Creates a reporter writing to any `std::io::Write` destination.
    #[must_use]
    pub fn to_writer(out: W) -> Self {
        Self {
            out,
            title: None,
            return_history: Vec::new(),
            spark_width: 24,
            max_tag_metrics: 6,
        }
    }

    /// Sets an optional run title printed on the header line.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets the number of recent return points shown in the Unicode sparkline (default `24`).
    #[must_use]
    pub fn with_spark_width(mut self, width: usize) -> Self {
        self.spark_width = width.max(4);
        self
    }

    /// Sets the maximum number of custom metric columns printed in each tag table (default `6`).
    #[must_use]
    pub fn with_max_tag_metrics(mut self, count: usize) -> Self {
        self.max_tag_metrics = count;
        self
    }

    /// Consumes the reporter and returns the underlying writer.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.out
    }
}

impl<W: Write> RunSink for ConsoleReporter<W> {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        if let Some(ep) = stats.episodes
            && ep.mean_return.is_finite()
        {
            self.return_history.push(ep.mean_return);
        }

        let mut buf = String::with_capacity(512);
        let title_prefix = match &self.title {
            Some(t) if !t.is_empty() => format!("{t} | "),
            _ => String::new(),
        };
        let _ = writeln!(
            buf,
            "── {title_prefix}iter {:>5} | {:>8} steps | {:>9} SPS | lr {:>8.2e} ──",
            stats.iter,
            fmt_count(stats.total_steps as f64),
            fmt_count(stats.sps),
            stats.lr,
        );

        if let Some(ep) = stats.episodes {
            let spark = render_sparkline(&self.return_history, self.spark_width);
            let _ = writeln!(
                buf,
                "  ep       ret {:>+9.3}  {spark} | len {:>7.1} (n={})",
                ep.mean_return, ep.mean_len, ep.count
            );
        } else {
            let _ = writeln!(buf, "  ep       (no completed episodes in window)");
        }

        let _ = writeln!(
            buf,
            "  ppo      pg {:>+8.4} | vf {:>7.4} | ent {:>6.3} | kl {:>7.4} | clip {:>5.1}% | ev {:>+6.3}",
            stats.policy_loss,
            stats.value_loss,
            stats.entropy,
            stats.approx_kl,
            stats.clip_frac * 100.0,
            stats.explained_var,
        );

        if !stats.action_dist.is_empty() {
            let _ = write!(buf, "  actions  ");
            for (idx, &frac) in stats.action_dist.iter().enumerate() {
                if idx > 0 {
                    let _ = write!(buf, " | ");
                }
                let _ = write!(buf, "{} {:>4.1}%", stats.action_label(idx), frac * 100.0);
            }
            let _ = writeln!(buf);
        }

        if !stats.metrics.is_empty() {
            let _ = write!(buf, "  metrics  ");
            for (idx, m) in stats.metrics.iter().enumerate() {
                if idx > 0 && idx.is_multiple_of(4) {
                    let _ = write!(buf, "\n           ");
                } else if idx > 0 {
                    let _ = write!(buf, " | ");
                }
                let _ = write!(buf, "{}={:>8.3}", m.name, m.value);
            }
            let _ = writeln!(buf);
        }

        for axis in &stats.tags {
            let metric_cols = stats.metrics.len().min(self.max_tag_metrics);
            let label_w = axis
                .groups
                .iter()
                .map(|g| g.label.len())
                .chain(core::iter::once(axis.axis.len()))
                .max()
                .unwrap_or(4)
                .max(4);
            let _ = write!(
                buf,
                "  {:<label_w$}  {:>9}  {:>7}  {:>6}",
                axis.axis, "ep_ret", "ep_len", "n"
            );
            for m in stats.metrics.iter().take(metric_cols) {
                let col_w = m.name.len().max(9);
                let _ = write!(buf, "  {:>col_w$}", m.name);
            }
            let _ = writeln!(buf);

            for g in &axis.groups {
                if let Some(ep) = g.episodes {
                    let _ = write!(
                        buf,
                        "  {:<label_w$}  {:>+9.3}  {:>7.1}  {:>6}",
                        g.label, ep.mean_return, ep.mean_len, ep.count
                    );
                    for (idx, m_spec) in stats.metrics.iter().take(metric_cols).enumerate() {
                        let col_w = m_spec.name.len().max(9);
                        if let Some(mv) = g.metrics.get(idx) {
                            let _ = write!(buf, "  {:>col_w$.3}", mv.value);
                        } else {
                            let _ = write!(buf, "  {:>col_w$}", "-");
                        }
                    }
                    let _ = writeln!(buf);
                } else {
                    let _ = writeln!(
                        buf,
                        "  {:<label_w$}  {:>9}  {:>7}  {:>6}",
                        g.label, "-", "-", 0
                    );
                }
            }
        }

        self.out.write_all(buf.as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.out.flush()?;
        Ok(())
    }
}

/// Formats large counts/rates as `123`, `12.4K`, `3.82M`, or `1.20B`.
fn fmt_count(v: f64) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    let abs = v.abs();
    if abs >= 1_000_000_000.0 {
        format!("{:.2}B", v / 1_000_000_000.0)
    } else if abs >= 1_000_000.0 {
        format!("{:.2}M", v / 1_000_000.0)
    } else if abs >= 10_000.0 {
        format!("{:.1}K", v / 1_000.0)
    } else {
        format!("{v:.0}")
    }
}

/// Renders the trailing `width` finite samples as a compact Unicode block sparkline.
fn render_sparkline(values: &[f32], width: usize) -> String {
    if values.is_empty() || width == 0 {
        return String::new();
    }
    let slice = if values.len() > width {
        &values[values.len() - width..]
    } else {
        values
    };
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &v in slice {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let span = hi - lo;
    let mut out = String::with_capacity(slice.len() * 3);
    for &v in slice {
        let idx = if !v.is_finite() || span <= 1e-12 {
            3
        } else {
            (((v - lo) / span).clamp(0.0, 1.0) * 7.0).round() as usize
        };
        out.push(SPARK_CHARS[idx.min(7)]);
    }
    out
}
