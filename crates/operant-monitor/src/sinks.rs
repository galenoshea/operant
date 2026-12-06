//! Zero-dependency training telemetry sinks: formatted terminal tables + sparklines,
//! live-flushed JSONL logs, and a self-contained offline interactive HTML/SVG dashboard.
//!
//! All sinks operate solely on [`PpoStats`] and compile with `default-features = false`
//! (zero CUDA or external crate dependencies). To forward metrics to external tools like
//! W&B, TensorBoard, or MLflow, implement [`RunSink`] and call [`PpoStats::flat_scalars`],
//! or tail the file produced by [`JsonlWriter`].

use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use operant::Result;
use operant::metrics::PpoStats;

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

// ---------------------------------------------------------------------------
// JsonlWriter (zero-dep RFC 8259 JSON Lines)
// ---------------------------------------------------------------------------

/// Live-flushing newline-delimited JSON (`.jsonl`) logger with zero external dependencies.
///
/// Every call to [`RunSink::log`] writes one self-contained JSON object and flushes immediately,
/// making it safe to tail live from external tools or forward into W&B / TensorBoard / DuckDB.
pub struct JsonlWriter<W: Write = BufWriter<File>> {
    out: W,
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
        })
    }
}

impl<W: Write> JsonlWriter<W> {
    /// Wraps any `std::io::Write` destination as a JSONL sink.
    #[must_use]
    pub fn from_writer(out: W) -> Self {
        Self { out }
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
        write_stats_json(&mut line, stats);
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
fn write_stats_json(out: &mut String, stats: &PpoStats) {
    out.push('{');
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

// ---------------------------------------------------------------------------
// HtmlReport (zero-dep self-contained offline interactive SVG dashboard)
// ---------------------------------------------------------------------------

/// Self-contained offline HTML report with interactive inline SVG charts.
///
/// Requires zero external JavaScript libraries, CDNs, or servers: open the output `.html`
/// file directly in any browser to inspect episode curves, per-tag overlays (e.g., per-map
/// and per-role), custom environment metrics, PPO diagnostics, and action distributions.
pub struct HtmlReport {
    path: PathBuf,
    title: String,
    history: Vec<PpoStats>,
    live_every: usize,
    logs_since_write: usize,
}

impl HtmlReport {
    /// Creates an [`HtmlReport`] that writes to `path`.
    ///
    /// By default, the file is atomically refreshed on every [`RunSink::log`] call (via a
    /// sibling temporary file + rename) so refreshing the browser during training shows live progress.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, title: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            title: title.into(),
            history: Vec::new(),
            live_every: 1,
            logs_since_write: 0,
        }
    }

    /// Controls how often [`RunSink::log`] rewrites the HTML file (`0` = only write on [`RunSink::finish`]).
    #[must_use]
    pub fn live_every(mut self, every: usize) -> Self {
        self.live_every = every;
        self
    }

    /// Returns the number of snapshots recorded so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Returns `true` if no snapshots have been recorded yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// Renders the complete self-contained HTML document as a `String`.
    #[must_use]
    pub fn render_html(&self) -> String {
        render_html_document(&self.title, &self.history)
    }

    /// Atomically writes the current HTML report to disk.
    pub fn write_now(&self) -> Result<()> {
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let html = self.render_html();
        let mut tmp_name = self.path.as_os_str().to_os_string();
        tmp_name.push(".tmp");
        let tmp_path = PathBuf::from(tmp_name);
        fs::write(&tmp_path, html.as_bytes())?;
        fs::rename(&tmp_path, &self.path)?;
        Ok(())
    }
}

impl RunSink for HtmlReport {
    fn log(&mut self, stats: &PpoStats) -> Result<()> {
        self.history.push(stats.clone());
        self.logs_since_write += 1;
        if self.live_every > 0 && self.logs_since_write >= self.live_every {
            self.write_now()?;
            self.logs_since_write = 0;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.write_now()
    }
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// Embeds `history` as JSON safely inside `<script>` (escaping `</` so it can never close the tag).
fn render_html_document(title: &str, history: &[PpoStats]) -> String {
    let safe_title = escape_html(title);
    let mut data_json = String::with_capacity(history.len() * 384 + 16);
    data_json.push('[');
    for (i, st) in history.iter().enumerate() {
        if i > 0 {
            data_json.push(',');
        }
        write_stats_json(&mut data_json, st);
    }
    data_json.push(']');
    // Prevent any embedded `</script>` inside metric/tag names from breaking the script element.
    let safe_json = data_json.replace("</", "<\\/");

    let mut html = String::with_capacity(safe_json.len() + 14_000);
    html.push_str(HTML_HEAD_PREFIX);
    html.push_str(&safe_title);
    html.push_str(HTML_HEAD_SUFFIX);
    html.push_str(&safe_title);
    html.push_str(HTML_BODY_MID);
    html.push_str(&safe_json);
    html.push_str(HTML_SCRIPT_TAIL);
    html
}

const HTML_HEAD_PREFIX: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>"#;

const HTML_HEAD_SUFFIX: &str = r#" — Operant Training Report</title>
<style>
:root{--bg:#0b0f17;--card:#131a26;--border:#233047;--text:#e6edf7;--muted:#8b9bb4;--accent:#38bdf8;--good:#34d399;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Ubuntu,sans-serif}
header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:20px;padding-bottom:14px;border-bottom:1px solid var(--border)}
h1{margin:0;font-size:20px;font-weight:600;letter-spacing:-0.01em}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#1b2638;color:var(--accent);font-size:12px;margin-left:8px;vertical-align:middle}
.controls{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--muted)}
select,button{background:var(--card);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
button.active{border-color:var(--accent);color:var(--accent)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:20px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.kpi .label{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}
.kpi .val{font-size:22px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}
.kpi .sub{font-size:11px;color:var(--muted);margin-top:2px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:16px}
.panel{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px;position:relative}
.panel-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.panel h2{margin:0;font-size:14px;font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:6px 12px;font-size:12px;margin-top:8px}
.leg-item{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none;color:var(--text)}
.leg-item.off{opacity:.35;text-decoration:line-through}
.swatch{width:10px;height:10px;border-radius:2px;display:inline-block}
svg.chart{width:100%;height:230px;display:block;overflow:visible}
.gridline{stroke:#1e293b;stroke-width:1}
.axis-text{fill:#8b9bb4;font-size:11px;font-variant-numeric:tabular-nums}
.guide{stroke:#475569;stroke-width:1;stroke-dasharray:3 3;pointer-events:none}
.tooltip{position:fixed;pointer-events:none;background:rgba(15,23,42,.95);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 8px 24px rgba(0,0,0,.45);display:none;z-index:50;min-width:160px}
.tooltip .tt-head{font-weight:600;margin-bottom:4px;color:var(--accent)}
.tooltip .tt-row{display:flex;justify-content:space-between;gap:14px;font-variant-numeric:tabular-nums}
.empty{color:var(--muted);padding:32px;text-align:center}
@media(max-width:560px){.grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div><h1>"#;

const HTML_BODY_MID: &str = r#"<span class="badge">Operant</span></h1></div>
  <div class="controls">
    <span>X-Axis:</span>
    <button id="btn-steps" class="active">Steps</button>
    <button id="btn-iter">Iter</button>
    <span style="margin-left:8px">Smoothing:</span>
    <select id="sel-smooth">
      <option value="0">Raw</option>
      <option value="0.6">EMA 0.6</option>
      <option value="0.85">EMA 0.85</option>
    </select>
  </div>
</header>
<div id="kpis" class="kpis"></div>
<div id="charts" class="grid"></div>
<div id="tooltip" class="tooltip"></div>
<script>
const DATA = "#;

const HTML_SCRIPT_TAIL: &str = r#";
const PALETTE = ['#38bdf8','#34d399','#fbbf24','#f472b6','#a78bfa','#fb923c','#2dd4bf','#f87171','#818cf8','#a3e635','#e879f9','#60a5fa'];
let xMode = 'steps';
let emaAlpha = 0;

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '-';
  const a = Math.abs(v);
  if (a >= 1e9) return (v/1e9).toFixed(2)+'B';
  if (a >= 1e6) return (v/1e6).toFixed(2)+'M';
  if (a >= 1e4) return (v/1e3).toFixed(1)+'K';
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3);
  if (a === 0) return '0';
  if (a < 1e-3) return v.toExponential(2);
  return v.toFixed(4);
}

function smooth(vals, alpha) {
  if (!alpha) return vals;
  let last = null;
  return vals.map(v => {
    if (v === null || v === undefined) return null;
    last = last === null ? v : alpha * last + (1 - alpha) * v;
    return last;
  });
}

function buildKpis() {
  const box = document.getElementById('kpis');
  if (!DATA.length) { box.innerHTML = '<div class="empty">No snapshots recorded yet.</div>'; return; }
  const last = DATA[DATA.length - 1];
  const lastEp = [...DATA].reverse().find(d => d.ep !== null);
  const totalEp = DATA.reduce((s, d) => s + (d.ep ? d.ep.count : 0), 0);
  const spsVals = DATA.map(d => d.sps).filter(v => v > 0);
  const avgSps = spsVals.length ? spsVals.reduce((a,b)=>a+b,0)/spsVals.length : 0;
  const items = [
    ['Mean Return', lastEp ? fmtNum(lastEp.ep.mean_return) : '-', lastEp ? `len ${fmtNum(lastEp.ep.mean_len)}` : 'waiting'],
    ['Total Steps', fmtNum(last.total_steps), `iter ${last.iter}`],
    ['Throughput', fmtNum(last.sps || avgSps) + ' SPS', `avg ${fmtNum(avgSps)} SPS`],
    ['Explained Var', fmtNum(last.ppo.explained_var), `vf_loss ${fmtNum(last.ppo.value_loss)}`],
    ['Policy Health', `KL ${fmtNum(last.ppo.approx_kl)}`, `clip ${(last.ppo.clip_frac*100).toFixed(1)}% · ent ${fmtNum(last.ppo.entropy)}`],
    ['Episodes', fmtNum(totalEp), `lr ${fmtNum(last.lr)}`]
  ];
  box.innerHTML = items.map(([l,v,s]) =>
    `<div class="kpi"><div class="label">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`
  ).join('');
}

function makeChartPanel(container, title, seriesList, extraHeaderEl) {
  const panel = document.createElement('div');
  panel.className = 'panel';
  const head = document.createElement('div');
  head.className = 'panel-head';
  const h2 = document.createElement('h2');
  h2.textContent = title;
  head.appendChild(h2);
  if (extraHeaderEl) head.appendChild(extraHeaderEl);
  panel.appendChild(head);

  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.classList.add('chart');
  panel.appendChild(svg);

  const legend = document.createElement('div');
  legend.className = 'legend';
  panel.appendChild(legend);
  container.appendChild(panel);

  const hidden = new Set();
  function draw() {
    const W = 560, H = 220, ML = 54, MR = 14, MT = 10, MB = 26;
    const PW = W - ML - MR, PH = H - MT - MB;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = '';

    const xs = DATA.map(d => xMode === 'steps' ? d.total_steps : d.iter);
    const xMin = xs.length ? xs[0] : 0;
    const xMax = xs.length > 1 ? xs[xs.length - 1] : xMin + 1;

    const prepared = seriesList.map((s, idx) => ({
      name: s.name,
      color: s.color || PALETTE[idx % PALETTE.length],
      vals: smooth(s.vals, emaAlpha),
      raw: s.vals
    }));

    let yMin = Infinity, yMax = -Infinity;
    prepared.forEach((s, i) => {
      if (hidden.has(i)) return;
      s.vals.forEach(v => { if (v !== null && Number.isFinite(v)) { yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); } });
    });
    if (!Number.isFinite(yMin)) { yMin = 0; yMax = 1; }
    if (Math.abs(yMax - yMin) < 1e-9) { yMin -= 1; yMax += 1; }
    const pad = (yMax - yMin) * 0.08;
    yMin -= pad; yMax += pad;

    const sx = x => ML + ((x - xMin) / (xMax - xMin || 1)) * PW;
    const sy = y => MT + PH - ((y - yMin) / (yMax - yMin || 1)) * PH;

    const ns = 'http://www.w3.org/2000/svg';
    for (let i = 0; i <= 4; i++) {
      const yv = yMin + (i / 4) * (yMax - yMin);
      const yp = sy(yv);
      const gl = document.createElementNS(ns, 'line');
      gl.setAttribute('x1', ML); gl.setAttribute('x2', W - MR);
      gl.setAttribute('y1', yp); gl.setAttribute('y2', yp);
      gl.setAttribute('class', 'gridline');
      svg.appendChild(gl);
      const tx = document.createElementNS(ns, 'text');
      tx.setAttribute('x', ML - 6); tx.setAttribute('y', yp + 4);
      tx.setAttribute('text-anchor', 'end'); tx.setAttribute('class', 'axis-text');
      tx.textContent = fmtNum(yv);
      svg.appendChild(tx);
    }
    for (let i = 0; i <= 4; i++) {
      const xv = xMin + (i / 4) * (xMax - xMin);
      const xp = sx(xv);
      const tx = document.createElementNS(ns, 'text');
      tx.setAttribute('x', xp); tx.setAttribute('y', H - 6);
      tx.setAttribute('text-anchor', 'middle'); tx.setAttribute('class', 'axis-text');
      tx.textContent = fmtNum(xv);
      svg.appendChild(tx);
    }

    prepared.forEach((s, idx) => {
      if (hidden.has(idx)) return;
      let dStr = '';
      let penDown = false;
      for (let i = 0; i < xs.length; i++) {
        const v = s.vals[i];
        if (v === null || v === undefined || !Number.isFinite(v)) { penDown = false; continue; }
        dStr += (penDown ? 'L' : 'M') + sx(xs[i]).toFixed(1) + ',' + sy(v).toFixed(1);
        penDown = true;
      }
      if (dStr) {
        const path = document.createElementNS(ns, 'path');
        path.setAttribute('d', dStr);
        path.setAttribute('fill', 'none');
        path.setAttribute('stroke', s.color);
        path.setAttribute('stroke-width', '2');
        svg.appendChild(path);
      }
    });

    const guide = document.createElementNS(ns, 'line');
    guide.setAttribute('y1', MT); guide.setAttribute('y2', MT + PH);
    guide.setAttribute('class', 'guide'); guide.style.display = 'none';
    svg.appendChild(guide);

    const overlay = document.createElementNS(ns, 'rect');
    overlay.setAttribute('x', ML); overlay.setAttribute('y', MT);
    overlay.setAttribute('width', PW); overlay.setAttribute('height', PH);
    overlay.setAttribute('fill', 'transparent');
    svg.appendChild(overlay);

    const tt = document.getElementById('tooltip');
    overlay.addEventListener('mousemove', e => {
      if (!xs.length) return;
      const rect = svg.getBoundingClientRect();
      const relX = ((e.clientX - rect.left) / rect.width) * W;
      const t = Math.max(0, Math.min(1, (relX - ML) / PW));
      const target = xMin + t * (xMax - xMin);
      let best = 0, bestDist = Infinity;
      for (let i = 0; i < xs.length; i++) {
        const d = Math.abs(xs[i] - target);
        if (d < bestDist) { bestDist = d; best = i; }
      }
      const gx = sx(xs[best]);
      guide.setAttribute('x1', gx); guide.setAttribute('x2', gx);
      guide.style.display = 'block';
      const rows = prepared.map((s, idx) => hidden.has(idx) ? '' :
        `<div class="tt-row"><span style="color:${s.color}">${s.name}</span><span>${fmtNum(s.raw[best])}</span></div>`
      ).join('');
      tt.innerHTML = `<div class="tt-head">iter ${DATA[best].iter} · ${fmtNum(DATA[best].total_steps)} steps</div>${rows}`;
      tt.style.display = 'block';
      tt.style.left = Math.min(window.innerWidth - 220, e.clientX + 14) + 'px';
      tt.style.top = Math.max(12, e.clientY - 20) + 'px';
    });
    overlay.addEventListener('mouseleave', () => {
      guide.style.display = 'none';
      tt.style.display = 'none';
    });

    legend.innerHTML = '';
    prepared.forEach((s, idx) => {
      const el = document.createElement('span');
      el.className = 'leg-item' + (hidden.has(idx) ? ' off' : '');
      el.innerHTML = `<span class="swatch" style="background:${s.color}"></span>${s.name}`;
      el.onclick = () => { hidden.has(idx) ? hidden.delete(idx) : hidden.add(idx); draw(); };
      legend.appendChild(el);
    });
  }
  draw();
  return { redraw: draw, updateSeries: next => { seriesList = next; draw(); } };
}

function renderAll() {
  buildKpis();
  const root = document.getElementById('charts');
  root.innerHTML = '';
  if (!DATA.length) return;

  // 1. Global episode return & length
  makeChartPanel(root, 'Episode Return', [
    { name: 'mean_return', vals: DATA.map(d => d.ep ? d.ep.mean_return : null), color: '#38bdf8' }
  ]);
  makeChartPanel(root, 'Episode Length', [
    { name: 'mean_len', vals: DATA.map(d => d.ep ? d.ep.mean_len : null), color: '#34d399' }
  ]);

  // 2. Per-tag axis panels with interactive metric selector
  const metricNames = [...new Set(DATA.flatMap(d => Object.keys(d.metrics || {})))];
  const axisNames = [...new Set(DATA.flatMap(d => Object.keys(d.tags || {})))];
  axisNames.forEach(axis => {
    const labels = [...new Set(DATA.flatMap(d => Object.keys((d.tags && d.tags[axis]) || {})))];
    const sel = document.createElement('select');
    const opts = [['ep_return', 'Episode Return'], ['ep_len', 'Episode Length'], ...metricNames.map(m => ['m:' + m, m])];
    opts.forEach(([k, label]) => {
      const o = document.createElement('option');
      o.value = k; o.textContent = label;
      sel.appendChild(o);
    });
    const buildSeries = key => labels.map((lbl, idx) => ({
      name: lbl,
      color: PALETTE[idx % PALETTE.length],
      vals: DATA.map(d => {
        const g = d.tags && d.tags[axis] && d.tags[axis][lbl];
        if (!g) return null;
        if (key === 'ep_return') return g.ep ? g.ep.mean_return : null;
        if (key === 'ep_len') return g.ep ? g.ep.mean_len : null;
        const mn = key.slice(2);
        return (g.metrics && mn in g.metrics) ? g.metrics[mn] : null;
      })
    }));
    const chart = makeChartPanel(root, `By ${axis}`, buildSeries('ep_return'), sel);
    sel.onchange = () => chart.updateSeries(buildSeries(sel.value));
  });

  // 3. Custom environment metrics (group `rew_*` reward dissection together, others in their own panel)
  if (metricNames.length) {
    const rewMetrics = metricNames.filter(m => m.startsWith('rew_'));
    const otherMetrics = metricNames.filter(m => !m.startsWith('rew_'));
    if (rewMetrics.length) {
      makeChartPanel(root, 'Reward Dissection', rewMetrics.map((m, idx) => ({
        name: m,
        color: PALETTE[idx % PALETTE.length],
        vals: DATA.map(d => (d.metrics && m in d.metrics) ? d.metrics[m] : null)
      })));
    }
    if (otherMetrics.length) {
      const sel = document.createElement('select');
      const allOpt = document.createElement('option');
      allOpt.value = '__all__'; allOpt.textContent = 'All metrics';
      sel.appendChild(allOpt);
      otherMetrics.forEach(m => {
        const o = document.createElement('option');
        o.value = m; o.textContent = m;
        sel.appendChild(o);
      });
      const buildM = key => (key === '__all__' ? otherMetrics : [key]).map((m, idx) => ({
        name: m,
        color: PALETTE[idx % PALETTE.length],
        vals: DATA.map(d => (d.metrics && m in d.metrics) ? d.metrics[m] : null)
      }));
      const chart = makeChartPanel(root, 'Environment Metrics', buildM('__all__'), sel);
      sel.onchange = () => chart.updateSeries(buildM(sel.value));
    }
  }

  // 4. PPO Health (Explained Variance & Entropy; KL & Clip Fraction; Losses)
  makeChartPanel(root, 'Critic & Exploration', [
    { name: 'explained_var', vals: DATA.map(d => d.ppo.explained_var), color: '#34d399' },
    { name: 'entropy', vals: DATA.map(d => d.ppo.entropy), color: '#a78bfa' }
  ]);
  makeChartPanel(root, 'PPO Clipping & KL', [
    { name: 'clip_frac', vals: DATA.map(d => d.ppo.clip_frac), color: '#fbbf24' },
    { name: 'approx_kl', vals: DATA.map(d => d.ppo.approx_kl), color: '#f87171' }
  ]);
  makeChartPanel(root, 'PPO Losses', [
    { name: 'policy_loss', vals: DATA.map(d => d.ppo.policy_loss), color: '#38bdf8' },
    { name: 'value_loss', vals: DATA.map(d => d.ppo.value_loss), color: '#fb923c' }
  ]);

  // 5. Action distribution
  const actionKeys = [...new Set(DATA.flatMap(d => Object.keys(d.actions || {})))];
  if (actionKeys.length) {
    makeChartPanel(root, 'Action Distribution', actionKeys.map((k, idx) => ({
      name: k,
      color: PALETTE[idx % PALETTE.length],
      vals: DATA.map(d => (d.actions && k in d.actions) ? d.actions[k] : null)
    })));
  }

  // 6. Throughput & LR
  makeChartPanel(root, 'Throughput (SPS)', [
    { name: 'sps', vals: DATA.map(d => d.sps > 0 ? d.sps : null), color: '#2dd4bf' }
  ]);
}

document.getElementById('btn-steps').onclick = e => {
  xMode = 'steps';
  e.target.classList.add('active');
  document.getElementById('btn-iter').classList.remove('active');
  renderAll();
};
document.getElementById('btn-iter').onclick = e => {
  xMode = 'iter';
  e.target.classList.add('active');
  document.getElementById('btn-steps').classList.remove('active');
  renderAll();
};
document.getElementById('sel-smooth').onchange = e => {
  emaAlpha = parseFloat(e.target.value) || 0;
  renderAll();
};
renderAll();
</script>
</body>
</html>
"#;
