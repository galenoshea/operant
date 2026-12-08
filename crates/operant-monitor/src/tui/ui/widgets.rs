//! Reusable TUI chart, panel, and value-formatting helpers.

use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Block, BorderType, Chart, Dataset, GraphType};

use super::{ACCENT, BORDER, GREEN, LABEL};
use crate::tui::state::Series;

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_single_series_chart(
    frame: &mut Frame<'_>,
    area: Rect,
    name: &str,
    series: &Series,
    x_max: f64,
    color: Color,
    dim_color: Color,
    use_ema: bool,
) {
    let (y_lo, y_hi) = series_bounds([series.raw.as_slice(), series.ema.as_slice()]);
    let mut datasets = Vec::with_capacity(2);
    if use_ema {
        datasets.push(
            Dataset::default()
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(dim_color))
                .data(&series.raw),
        );
        datasets.push(
            Dataset::default()
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(color))
                .data(&series.ema),
        );
    } else {
        datasets.push(
            Dataset::default()
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(color))
                .data(&series.raw),
        );
    }

    let cur = if use_ema {
        series.ema_last
    } else {
        series.last
    };
    let mut title_spans = vec![Span::styled(
        format!(" {name} "),
        Style::new().fg(ACCENT).bold(),
    )];
    if let Some(v) = cur {
        title_spans.push(Span::styled(
            format!("{} ", fmt_val(v)),
            Style::new().fg(Color::White).bold(),
        ));
    }

    let chart = Chart::new(datasets)
        .block(panel(Line::from(title_spans)))
        .legend_position(None)
        .x_axis(x_axis(x_max))
        .y_axis(y_axis(y_lo, y_hi));
    frame.render_widget(chart, area);
}

pub(super) fn draw_multi_series_chart(
    frame: &mut Frame<'_>,
    area: Rect,
    name: &str,
    items: &[(&str, &Series, Color)],
    x_max: f64,
    use_ema: bool,
) {
    let slices: Vec<&[(f64, f64)]> = items.iter().map(|(_, s, _)| s.points(use_ema)).collect();
    let (y_lo, y_hi) = series_bounds(slices);

    let datasets: Vec<Dataset<'_>> = items
        .iter()
        .map(|(label, s, col)| {
            Dataset::default()
                .name(*label)
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::new().fg(*col))
                .data(s.points(use_ema))
        })
        .collect();

    let mut title_spans = vec![Span::styled(
        format!(" {name} "),
        Style::new().fg(ACCENT).bold(),
    )];
    for (label, _, col) in items.iter().take(6) {
        title_spans.push(Span::styled(
            format!("■{} ", trunc(label, 10)),
            Style::new().fg(*col),
        ));
    }

    let chart = Chart::new(datasets)
        .block(panel(Line::from(title_spans)))
        .legend_position(None)
        .x_axis(x_axis(x_max))
        .y_axis(y_axis(y_lo, y_hi));
    frame.render_widget(chart, area);
}

fn series_bounds<'a>(slices: impl IntoIterator<Item = &'a [(f64, f64)]>) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for pts in slices {
        for &(_, y) in pts {
            if y.is_finite() {
                lo = lo.min(y);
                hi = hi.max(y);
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return (0.0, 1.0);
    }
    let span = hi - lo;
    if span.abs() < 1e-6 {
        let pad = (hi.abs() * 0.1).max(1.0);
        (lo - pad, hi + pad)
    } else {
        let pad = span * 0.08;
        (lo - pad, hi + pad)
    }
}

fn x_axis<'a>(x_max: f64) -> Axis<'a> {
    let x_max = x_max.max(1.0);
    Axis::default()
        .bounds([0.0, x_max])
        .labels(["0".to_string(), fmt_human(x_max * 0.5), fmt_human(x_max)])
        .style(Style::new().fg(LABEL))
}

fn y_axis<'a>(lo: f64, hi: f64) -> Axis<'a> {
    let mid = 0.5 * (lo + hi);
    Axis::default()
        .bounds([lo, hi])
        .labels([fmt_val(lo), fmt_val(mid), fmt_val(hi)])
        .style(Style::new().fg(LABEL))
}

pub(super) fn panel<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(BORDER))
        .title(title.into().fg(ACCENT).bold())
}

pub(super) fn kv<'a>(k: &'a str, v: String) -> Line<'a> {
    kv_styled(k, v, Style::new().fg(Color::White).bold())
}

pub(super) fn kv_styled<'a>(k: &'a str, v: String, style: Style) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!(" {k:<12}"), Style::new().fg(LABEL)),
        Span::styled(v, style),
    ])
}

pub(super) fn fmt_delta(delta: Option<f64>, higher_good: bool) -> (String, Color) {
    let Some(d) = delta.filter(|v| v.is_finite()) else {
        return ("-".into(), LABEL);
    };
    if d.abs() < 1e-6 {
        return ("0.00".into(), LABEL);
    }
    let good = if higher_good { d > 0.0 } else { d < 0.0 };
    let col = if good { GREEN } else { ACCENT };
    (format!("{d:+.2}"), col)
}

pub(super) fn fmt_human(x: f64) -> String {
    if !x.is_finite() {
        return "0".into();
    }
    match x.abs() {
        v if v >= 1e9 => format!("{:.2}B", x / 1e9),
        v if v >= 1e6 => format!("{:.2}M", x / 1e6),
        v if v >= 1e3 => format!("{:.1}k", x / 1e3),
        _ => format!("{x:.0}"),
    }
}

pub(super) fn fmt_val(x: f64) -> String {
    if !x.is_finite() {
        return "-".into();
    }
    let a = x.abs();
    if a >= 1e6 {
        fmt_human(x)
    } else if a >= 100.0 {
        format!("{x:.1}")
    } else if a >= 1.0 || a == 0.0 {
        format!("{x:.2}")
    } else if a >= 1e-3 {
        format!("{x:.4}")
    } else {
        format!("{x:.1e}")
    }
}

pub(super) fn fmt_duration(s: f64) -> String {
    if !s.is_finite() || s < 0.0 {
        return "0.0s".into();
    }
    if s < 60.0 {
        format!("{s:.1}s")
    } else if s < 3600.0 {
        format!("{}m {:02}s", (s / 60.0) as u64, (s % 60.0) as u64)
    } else {
        format!(
            "{}h {:02}m",
            (s / 3600.0) as u64,
            ((s % 3600.0) / 60.0) as u64
        )
    }
}

pub(super) fn trunc(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}
