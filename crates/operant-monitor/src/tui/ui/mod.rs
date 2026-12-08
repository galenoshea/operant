//! `ratatui` rendering for the Operant interactive training dashboard.

mod tabs;
mod widgets;

use operant::metrics::PpoStats;
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Gauge, Paragraph, Tabs, Wrap};

use crate::tui::state::{Dashboard, RunPhase, Tab};
use tabs::{draw_compare, draw_overview, draw_ppo_tab, draw_tables};
use widgets::{fmt_duration, fmt_human, panel};

// Operant true-color palette.
pub(super) const ACCENT: Color = Color::Rgb(255, 110, 100);
pub(super) const ACCENT_DIM: Color = Color::Rgb(120, 58, 58);
pub(super) const FRAME: Color = Color::Rgb(205, 70, 70);
pub(super) const BORDER: Color = Color::Rgb(58, 64, 80);
pub(super) const LABEL: Color = Color::Rgb(140, 148, 166);
pub(super) const TRACK: Color = Color::Rgb(36, 40, 52);
pub(super) const CYAN: Color = Color::Rgb(80, 200, 255);
pub(super) const GREEN: Color = Color::Rgb(90, 220, 150);
pub(super) const AMBER: Color = Color::Rgb(250, 190, 70);
pub(super) const VIOLET: Color = Color::Rgb(175, 140, 255);
pub(super) const PINK: Color = Color::Rgb(245, 120, 185);
pub(super) const ORANGE: Color = Color::Rgb(250, 145, 75);
pub(super) const TEAL: Color = Color::Rgb(55, 210, 195);
pub(super) const SKY: Color = Color::Rgb(120, 175, 255);

pub(super) const SERIES_COLORS: [Color; 8] = [CYAN, GREEN, AMBER, PINK, VIOLET, ORANGE, TEAL, SKY];

/// Renders the entire [`Dashboard`] into `frame`.
pub fn render(frame: &mut Frame<'_>, dash: &Dashboard) {
    let viewport = frame.area();
    let (pill_text, pill_color) = match &dash.phase {
        RunPhase::Setup(_) => (" ● SETUP ", AMBER),
        RunPhase::Running => (" ● LIVE ", GREEN),
        RunPhase::Stopping => (" ● STOPPING ", AMBER),
        RunPhase::Done => (" ● DONE ", CYAN),
        RunPhase::Error(_) => (" ● ERROR ", ACCENT),
    };

    let mut title_spans = vec![Span::styled(
        format!(" Operant · {} ", dash.title),
        Style::new().fg(ACCENT).bold(),
    )];
    if !dash.gpu.is_empty() {
        title_spans.push(Span::styled(
            format!("· {} ", dash.gpu),
            Style::new().fg(LABEL),
        ));
    }

    let footer = match &dash.phase {
        RunPhase::Done | RunPhase::Error(_) => {
            " 1-4 / ←→ Views · a Axis · m Metric · s Sort · e EMA · q Exit "
        }
        RunPhase::Stopping => " Stopping gracefully (saving checkpoint)… · q Force exit ",
        _ => " 1-4 / ←→ Views · a Axis · m Metric · s Sort · e EMA · q Stop ",
    };

    let outer = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(FRAME))
        .title(Line::from(title_spans))
        .title(
            Line::from(Span::styled(pill_text, Style::new().fg(pill_color).bold()))
                .alignment(Alignment::Right),
        )
        .title_bottom(Line::from(Span::styled(footer, Style::new().fg(LABEL))));

    let inner = outer.inner(viewport);
    frame.render_widget(outer, viewport);
    if inner.width < 20 || inner.height < 6 {
        return;
    }

    if let RunPhase::Error(err) = &dash.phase {
        let lines = vec![
            Line::from(Span::styled(
                "Training failed",
                Style::new().fg(ACCENT).bold(),
            )),
            Line::from(""),
            Line::from(err.as_str()),
        ];
        frame.render_widget(
            Paragraph::new(lines)
                .block(panel(" Error "))
                .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }

    let Some(last) = &dash.last else {
        draw_startup(frame, inner, dash);
        return;
    };

    let [tab_row, gauge_row, body] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(3),
        Constraint::Min(8),
    ])
    .areas(inner);

    draw_tab_bar(frame, tab_row, dash);
    draw_progress_gauge(frame, gauge_row, dash, last);

    match dash.tab {
        Tab::Overview => draw_overview(frame, body, dash, last),
        Tab::Tables => draw_tables(frame, body, dash, last),
        Tab::Compare => draw_compare(frame, body, dash),
        Tab::Ppo => draw_ppo_tab(frame, body, dash, last),
    }
}

fn draw_startup(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard) {
    let msg = match &dash.phase {
        RunPhase::Setup(s) => s.as_str(),
        RunPhase::Running => "Waiting for first stats snapshot...",
        RunPhase::Stopping => "Stopping before first stats snapshot...",
        RunPhase::Done => "Training completed before any stats snapshot was emitted.",
        RunPhase::Error(e) => e.as_str(),
    };
    let mut lines = Vec::new();
    if let Some(sub) = &dash.subtitle {
        lines.push(Line::from(Span::styled(
            sub.as_str(),
            Style::new().fg(LABEL),
        )));
        lines.push(Line::from(""));
    }
    lines.push(Line::from(vec![
        Span::styled("▸ ", Style::new().fg(ACCENT).bold()),
        Span::styled(msg, Style::new().fg(Color::White).bold()),
    ]));
    if let Some(setup_s) = dash.setup_secs {
        lines.push(Line::from(Span::styled(
            format!("  Setup completed in {setup_s:.2}s"),
            Style::new().fg(GREEN),
        )));
    }
    for note in &dash.notes {
        lines.push(Line::from(Span::styled(
            format!("  {note}"),
            Style::new().fg(LABEL),
        )));
    }
    frame.render_widget(
        Paragraph::new(lines)
            .block(panel(" Starting "))
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn draw_tab_bar(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard) {
    let [tabs_area, meta_area] =
        Layout::horizontal([Constraint::Min(44), Constraint::Fill(1)]).areas(area);

    let titles: Vec<Line<'_>> = Tab::ALL
        .iter()
        .map(|t| Line::from(format!(" {} ", t.label())))
        .collect();
    let tabs = Tabs::new(titles)
        .select(dash.tab.index())
        .style(Style::new().fg(LABEL))
        .highlight_style(
            Style::new()
                .fg(Color::Black)
                .bg(ACCENT)
                .add_modifier(Modifier::BOLD),
        )
        .divider(Span::styled("│", Style::new().fg(BORDER)));
    frame.render_widget(tabs, tabs_area);

    let ema_badge = if dash.use_ema { "EMA:ON" } else { "EMA:OFF" };
    let note_str = dash
        .notes
        .last()
        .map(String::as_str)
        .or(dash.subtitle.as_deref())
        .unwrap_or("");
    let right = Line::from(vec![
        Span::styled(note_str, Style::new().fg(LABEL)),
        Span::raw("  "),
        Span::styled(
            format!("[{ema_badge}]"),
            Style::new()
                .fg(if dash.use_ema { CYAN } else { LABEL })
                .bold(),
        ),
    ])
    .alignment(Alignment::Right);
    frame.render_widget(Paragraph::new(right), meta_area);
}

fn draw_progress_gauge(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard, last: &PpoStats) {
    let elapsed = dash.elapsed_secs();
    let sps = if last.sps > 0.0 {
        last.sps
    } else if elapsed > 0.0 {
        last.total_steps as f64 / elapsed
    } else {
        0.0
    };

    let (ratio, label) = if let Some(total) = dash.total_steps.filter(|&t| t > 0) {
        let r = (last.total_steps as f64 / total as f64).clamp(0.0, 1.0);
        let eta = if matches!(dash.phase, RunPhase::Done) {
            "done".into()
        } else if sps > 0.0 {
            fmt_duration((total.saturating_sub(last.total_steps)) as f64 / sps)
        } else {
            "-".into()
        };
        (
            r,
            format!(
                "{:.1}% · {} / {} steps · {} SPS · iter {} · lr {:.2e} · ETA {eta}",
                r * 100.0,
                fmt_human(last.total_steps as f64),
                fmt_human(total as f64),
                fmt_human(sps),
                last.iter,
                last.lr,
            ),
        )
    } else {
        (
            0.0,
            format!(
                "{} steps · {} SPS · iter {} · lr {:.2e} · {}",
                fmt_human(last.total_steps as f64),
                fmt_human(sps),
                last.iter,
                last.lr,
                fmt_duration(elapsed),
            ),
        )
    };

    let gauge = Gauge::default()
        .block(panel(" Training Progress "))
        .gauge_style(Style::new().fg(ACCENT).bg(TRACK))
        .use_unicode(true)
        .ratio(ratio)
        .label(Span::styled(label, Style::new().fg(Color::White).bold()));
    frame.render_widget(gauge, area);
}

// ---------------------------------------------------------------------------
// Tab 1: Overview (KPIs + 2x2 high-res Braille line plots)
// ---------------------------------------------------------------------------
