//! Streaming JSON Lines (`metrics.jsonl`) writer.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use operant::Result;
use operant::metrics::PpoStats;

use super::RunSink;

/// Live-flushing newline-delimited JSON (`.jsonl`) logger with zero external dependencies.
///
/// Every call to [`RunSink::log`] writes one self-contained JSON object and flushes immediately,
/// making it safe to tail live from external tools or forward into W&B / TensorBoard / DuckDB.
pub struct JsonlWriter<W: Write = BufWriter<File>> {
    out: W,
    run_id: Option<String>,
}

impl JsonlWriter<BufWriter<File>> {
    /// Creates (or truncates) a `.jsonl` log file, creating parent directories if needed.
    pub fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        Ok(Self {
            out: BufWriter::new(file),
            run_id: None,
        })
    }
}

impl<W: Write> JsonlWriter<W> {
    /// Wraps any `std::io::Write` destination as a JSONL sink.
    #[must_use]
    pub fn from_writer(out: W) -> Self {
        Self { out, run_id: None }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn with_run_id(mut self, run_id: String) -> Self {
        self.run_id = Some(run_id);
        self
    }

    /// Consumes the writer and returns the underlying destination.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.out
    }
}

impl<W: Write> RunSink for JsonlWriter<W> {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        let mut line = String::with_capacity(512);
        write_stats_json(&mut line, stats, self.run_id.as_deref());
        line.push('\n');
        self.out.write_all(line.as_bytes())?;
        self.out.flush()?;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.out.flush()?;
        Ok(())
    }
}

/// Appends a JSON-escaped string (including surrounding quotes) to `out`.
fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Appends a JSON number, substituting `null` for `NaN` or infinities to guarantee valid JSON.
fn write_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn write_json_f32(out: &mut String, v: f32) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

/// Serializes one [`PpoStats`] snapshot as a single-line RFC 8259 JSON object.
fn write_stats_json(out: &mut String, stats: &PpoStats, run_id: Option<&str>) {
    out.push('{');
    if let Some(run_id) = run_id {
        out.push_str("\"run_id\":");
        write_json_str(out, run_id);
        out.push(',');
    }
    let _ = write!(
        out,
        "\"iter\":{},\"total_steps\":{},\"sps\":",
        stats.iter, stats.total_steps
    );
    write_json_f64(out, stats.sps);
    out.push_str(",\"lr\":");
    write_json_f32(out, stats.lr);

    out.push_str(",\"ppo\":{\"policy_loss\":");
    write_json_f32(out, stats.policy_loss);
    out.push_str(",\"value_loss\":");
    write_json_f32(out, stats.value_loss);
    out.push_str(",\"entropy\":");
    write_json_f32(out, stats.entropy);
    out.push_str(",\"approx_kl\":");
    write_json_f32(out, stats.approx_kl);
    out.push_str(",\"clip_frac\":");
    write_json_f32(out, stats.clip_frac);
    out.push_str(",\"explained_var\":");
    write_json_f32(out, stats.explained_var);
    out.push('}');

    out.push_str(",\"ep\":");
    if let Some(ep) = stats.episodes {
        let _ = write!(out, "{{\"count\":{},\"mean_len\":", ep.count);
        write_json_f32(out, ep.mean_len);
        out.push_str(",\"mean_return\":");
        write_json_f32(out, ep.mean_return);
        out.push('}');
    } else {
        out.push_str("null");
    }

    out.push_str(",\"actions\":{");
    for (idx, &frac) in stats.action_dist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(out, &stats.action_label(idx));
        out.push(':');
        write_json_f32(out, frac);
    }
    out.push('}');

    out.push_str(",\"metrics\":{");
    for (idx, m) in stats.metrics.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        write_json_str(out, &m.name);
        out.push(':');
        write_json_f32(out, m.value);
    }
    out.push('}');

    out.push_str(",\"tags\":{");
    for (ax_i, axis) in stats.tags.iter().enumerate() {
        if ax_i > 0 {
            out.push(',');
        }
        write_json_str(out, &axis.axis);
        out.push_str(":{");
        for (g_i, g) in axis.groups.iter().enumerate() {
            if g_i > 0 {
                out.push(',');
            }
            write_json_str(out, &g.label);
            out.push_str(":{\"ep\":");
            if let Some(ep) = g.episodes {
                let _ = write!(out, "{{\"count\":{},\"mean_len\":", ep.count);
                write_json_f32(out, ep.mean_len);
                out.push_str(",\"mean_return\":");
                write_json_f32(out, ep.mean_return);
                out.push('}');
            } else {
                out.push_str("null");
            }
            out.push_str(",\"metrics\":{");
            for (m_i, m) in g.metrics.iter().enumerate() {
                if m_i > 0 {
                    out.push(',');
                }
                write_json_str(out, &m.name);
                out.push(':');
                write_json_f32(out, m.value);
            }
            out.push_str("}}");
        }
        out.push('}');
    }
    out.push_str("}}");
}
