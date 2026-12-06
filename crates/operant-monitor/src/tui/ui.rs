//! `ratatui` rendering for the Operant interactive training dashboard.

use operant::metrics::PpoStats;
use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, BorderType, Cell, Chart, Dataset, Gauge, GraphType, Paragraph, Row, Table, Tabs,
    Wrap,
};

use crate::tui::state::{Dashboard, RunPhase, Series, Tab};

// Operant true-color palette.
const ACCENT: Color = Color::Rgb(255, 110, 100);
const ACCENT_DIM: Color = Color::Rgb(120, 58, 58);
const FRAME: Color = Color::Rgb(205, 70, 70);
const BORDER: Color = Color::Rgb(58, 64, 80);
const LABEL: Color = Color::Rgb(140, 148, 166);
const TRACK: Color = Color::Rgb(36, 40, 52);
const CYAN: Color = Color::Rgb(80, 200, 255);
const GREEN: Color = Color::Rgb(90, 220, 150);
const AMBER: Color = Color::Rgb(250, 190, 70);
const VIOLET: Color = Color::Rgb(175, 140, 255);
const PINK: Color = Color::Rgb(245, 120, 185);
const ORANGE: Color = Color::Rgb(250, 145, 75);
const TEAL: Color = Color::Rgb(55, 210, 195);
const SKY: Color = Color::Rgb(120, 175, 255);

const SERIES_COLORS: [Color; 8] = [CYAN, GREEN, AMBER, PINK, VIOLET, ORANGE, TEAL, SKY];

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

fn draw_overview(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard, last: &PpoStats) {
    let [kpi_row, chart_area] =
        Layout::vertical([Constraint::Length(7), Constraint::Min(10)]).areas(area);

    let [c1, c2, c3] = Layout::horizontal([
        Constraint::Percentage(31),
        Constraint::Percentage(33),
        Constraint::Percentage(36),
    ])
    .areas(kpi_row);

    // Card 1: Throughput & Schedule
    let elapsed = dash.elapsed_secs();
    let progress_lines = vec![
        kv_styled("SPS", fmt_human(last.sps), Style::new().fg(CYAN).bold()),
        kv("Peak SPS", fmt_human(dash.peak_sps)),
        kv("Iteration", last.iter.to_string()),
        kv("Learn rate", format!("{:.3e}", last.lr)),
        kv(
            "Uptime",
            format!(
                "{} (setup {})",
                fmt_duration(elapsed),
                dash.setup_secs.map_or("-".into(), fmt_duration)
            ),
        ),
    ];
    frame.render_widget(Paragraph::new(progress_lines).block(panel(" Runtime ")), c1);

    // Card 2: Episodes & PPO Health
    let (ret_s, len_s) = match last.episodes {
        Some(ep) => (
            format!("{:+.2}", ep.mean_return),
            format!("{:.1}", ep.mean_len),
        ),
        None => ("-".into(), "-".into()),
    };
    let best_s = dash
        .best_return
        .map_or_else(|| "-".into(), |b| format!("{b:+.2}"));
    let ev_color = if last.explained_var >= 0.7 {
        GREEN
    } else if last.explained_var >= 0.3 {
        AMBER
    } else {
        ACCENT
    };
    let ep_lines = vec![
        kv_styled(
            "Return",
            format!("{ret_s}  (best {best_s})"),
            Style::new().fg(GREEN).bold(),
        ),
        kv(
            "Ep length",
            format!("{len_s}  (n={})", fmt_human(dash.total_episodes as f64)),
        ),
        kv_styled(
            "Explained V",
            format!("{:+.3}", last.explained_var),
            Style::new().fg(ev_color).bold(),
        ),
        kv(
            "Clip / KL",
            format!("{:.1}%  ·  {:.4}", last.clip_frac * 100.0, last.approx_kl),
        ),
        kv(
            "Entropy",
            format!("{:.3}  ·  vf {:.3}", last.entropy, last.value_loss),
        ),
    ];
    frame.render_widget(
        Paragraph::new(ep_lines).block(panel(" Episodes & PPO ")),
        c2,
    );

    // Card 3: Action Distribution bars
    draw_action_card(frame, c3, last);

    // 2x2 Charts
    let [row1, row2] = Layout::vertical([Constraint::Percentage(50), Constraint::Percentage(50)])
        .areas(chart_area);
    let [tl, tr] =
        Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(row1);
    let [bl, br] =
        Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(row2);

    let x_max = last.total_steps as f64;
    draw_single_series_chart(
        frame,
        tl,
        "Mean Episode Return",
        &dash.ep_return,
        x_max,
        ACCENT,
        ACCENT_DIM,
        dash.use_ema,
    );
    draw_single_series_chart(
        frame,
        tr,
        "Mean Episode Length",
        &dash.ep_len,
        x_max,
        GREEN,
        Color::Rgb(40, 100, 70),
        dash.use_ema,
    );

    // Bottom-left: Reward dissection (`rew_*`) if present, else PPO losses
    let rew_keys: Vec<&String> = dash
        .metric_order
        .iter()
        .filter(|k| k.starts_with("rew_"))
        .collect();
    if !rew_keys.is_empty() {
        let items: Vec<(&str, &Series, Color)> = rew_keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let s = dash.metrics.get(*k)?;
                Some((k.as_str(), s, SERIES_COLORS[i % SERIES_COLORS.len()]))
            })
            .collect();
        draw_multi_series_chart(frame, bl, "Reward Dissection", &items, x_max, dash.use_ema);
    } else {
        let items = vec![
            ("policy_loss", &dash.policy_loss, CYAN),
            ("value_loss", &dash.value_loss, AMBER),
        ];
        draw_multi_series_chart(frame, bl, "PPO Losses", &items, x_max, dash.use_ema);
    }

    // Bottom-right: Non-reward custom metric (or Throughput SPS if none)
    let other_keys: Vec<&String> = dash
        .metric_order
        .iter()
        .filter(|k| !k.starts_with("rew_"))
        .collect();
    if !other_keys.is_empty() {
        let idx = dash.selected_metric % (other_keys.len() + 1);
        if idx < other_keys.len()
            && let Some(series) = dash.metrics.get(other_keys[idx])
        {
            let title = format!("Metric: {} [m]", other_keys[idx]);
            draw_single_series_chart(
                frame,
                br,
                &title,
                series,
                x_max,
                CYAN,
                Color::Rgb(35, 90, 120),
                dash.use_ema,
            );
        } else {
            draw_single_series_chart(
                frame,
                br,
                "Throughput (SPS) [m]",
                &dash.sps,
                x_max,
                TEAL,
                Color::Rgb(28, 95, 90),
                dash.use_ema,
            );
        }
    } else {
        draw_single_series_chart(
            frame,
            br,
            "Throughput (SPS)",
            &dash.sps,
            x_max,
            TEAL,
            Color::Rgb(28, 95, 90),
            dash.use_ema,
        );
    }
}

fn draw_action_card(frame: &mut Frame<'_>, area: Rect, last: &PpoStats) {
    let mut lines = Vec::new();
    if last.action_dist.is_empty() {
        lines.push(Line::from(Span::styled(
            " No action samples yet",
            Style::new().fg(LABEL),
        )));
    } else {
        let mut ranked: Vec<(usize, f32)> = last.action_dist.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_rows = area.height.saturating_sub(2) as usize;
        let bar_w = area.width.saturating_sub(20).clamp(4, 14) as usize;
        for (rank_i, (idx, frac)) in ranked.into_iter().take(max_rows).enumerate() {
            let lbl = last.action_label(idx);
            let filled = ((f64::from(frac) * bar_w as f64).round() as usize).min(bar_w);
            let bar: String = "█".repeat(filled) + &"░".repeat(bar_w - filled);
            let color = SERIES_COLORS[rank_i % SERIES_COLORS.len()];
            lines.push(Line::from(vec![
                Span::styled(format!(" {:<7} ", trunc(&lbl, 7)), Style::new().fg(LABEL)),
                Span::styled(bar, Style::new().fg(color)),
                Span::styled(
                    format!(" {:>5.1}%", frac * 100.0),
                    Style::new().fg(Color::White).bold(),
                ),
            ]));
        }
    }
    frame.render_widget(
        Paragraph::new(lines).block(panel(" Action Distribution ")),
        area,
    );
}

// ---------------------------------------------------------------------------
// Tab 2: Tables (Global metrics + multi-axis SlotTag breakdown tables)
// ---------------------------------------------------------------------------

fn draw_tables(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard, last: &PpoStats) {
    let top_h = if dash.metric_order.is_empty() {
        9
    } else {
        (dash.metric_order.len().clamp(5, 10) + 3) as u16
    };
    let [top_area, tags_area] =
        Layout::vertical([Constraint::Length(top_h), Constraint::Min(8)]).areas(area);

    let [ppo_box, metrics_box] =
        Layout::horizontal([Constraint::Percentage(38), Constraint::Percentage(62)])
            .areas(top_area);

    // PPO diagnostics table
    let ppo_rows = [
        ("policy_loss", &dash.policy_loss, false),
        ("value_loss", &dash.value_loss, false),
        ("entropy", &dash.entropy, false),
        ("approx_kl", &dash.approx_kl, false),
        ("clip_frac %", &dash.clip_frac, false),
        ("explained_var", &dash.explained_var, true),
        ("lr", &dash.lr, false),
    ]
    .into_iter()
    .map(|(name, s, higher_good)| {
        let val = s.last.map_or("-".into(), fmt_val);
        let (d_str, d_col) = fmt_delta(s.delta(), higher_good);
        let rng = match (s.min, s.max) {
            (Some(lo), Some(hi)) => format!("{}..{}", fmt_val(lo), fmt_val(hi)),
            _ => "-".into(),
        };
        Row::new(vec![
            Cell::from(name).style(Style::new().fg(LABEL)),
            Cell::from(val).style(Style::new().fg(Color::White).bold()),
            Cell::from(d_str).style(Style::new().fg(d_col)),
            Cell::from(rng).style(Style::new().fg(LABEL)),
        ])
    });
    let ppo_table = Table::new(
        ppo_rows,
        [
            Constraint::Length(14),
            Constraint::Length(10),
            Constraint::Length(9),
            Constraint::Fill(1),
        ],
    )
    .header(
        Row::new(["PPO Metric", "Latest", "Δ", "Range"])
            .style(Style::new().fg(ACCENT).bold())
            .bottom_margin(0),
    )
    .block(panel(" PPO Diagnostics "));
    frame.render_widget(ppo_table, ppo_box);

    // Global custom metrics table
    if dash.metric_order.is_empty() {
        frame.render_widget(
            Paragraph::new(" No custom Env::metric_specs() declared.")
                .style(Style::new().fg(LABEL))
                .block(panel(" Environment Metrics ")),
            metrics_box,
        );
    } else {
        let m_rows = dash.metric_order.iter().filter_map(|name| {
            let s = dash.metrics.get(name)?;
            let val = s.last.map_or("-".into(), fmt_val);
            let ema = s.ema_last.map_or("-".into(), fmt_val);
            let higher_good = !name.contains("crash") && !name.contains("pen");
            let (d_str, d_col) = fmt_delta(s.delta(), higher_good);
            let lo = s.min.map_or("-".into(), fmt_val);
            let hi = s.max.map_or("-".into(), fmt_val);
            Some(Row::new(vec![
                Cell::from(name.as_str()).style(Style::new().fg(CYAN)),
                Cell::from(val).style(Style::new().fg(Color::White).bold()),
                Cell::from(ema).style(Style::new().fg(LABEL)),
                Cell::from(d_str).style(Style::new().fg(d_col)),
                Cell::from(lo).style(Style::new().fg(LABEL)),
                Cell::from(hi).style(Style::new().fg(LABEL)),
            ]))
        });
        let m_table = Table::new(
            m_rows,
            [
                Constraint::Min(14),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(10),
            ],
        )
        .header(
            Row::new(["Metric", "Latest", "EMA", "Δ", "Min", "Max"])
                .style(Style::new().fg(ACCENT).bold()),
        )
        .block(panel(" Environment Metrics "));
        frame.render_widget(m_table, metrics_box);
    }

    // Per-tag axis breakdown tables
    if last.tags.is_empty() {
        frame.render_widget(
            Paragraph::new(" No Env::slot_tags() declared. Implement Env::slot_tags() to slice metrics by map, agent role, or curriculum tier.")
                .style(Style::new().fg(LABEL))
                .wrap(Wrap { trim: true })
                .block(panel(" Tag Breakdowns ")),
            tags_area,
        );
        return;
    }

    if last.tags.len() == 1 {
        draw_single_tag_table(frame, tags_area, &last.tags[0], dash);
    } else if last.tags.len() == 2 && tags_area.height >= 12 {
        let [top_t, bot_t] =
            Layout::vertical([Constraint::Percentage(50), Constraint::Percentage(50)])
                .areas(tags_area);
        draw_single_tag_table(frame, top_t, &last.tags[0], dash);
        draw_single_tag_table(frame, bot_t, &last.tags[1], dash);
    } else {
        let idx = dash.selected_axis % last.tags.len();
        draw_single_tag_table(frame, tags_area, &last.tags[idx], dash);
    }
}

fn draw_single_tag_table(
    frame: &mut Frame<'_>,
    area: Rect,
    axis: &operant::metrics::TagAxisStats,
    dash: &Dashboard,
) {
    // Fit as many custom metric columns as cleanly fit in the terminal width.
    let fixed_w = 16 + 10 + 8 + 7; // label + ep_ret + ep_len + n + spacing
    let avail_metric_cols = (area.width.saturating_sub(fixed_w + 4) / 11) as usize;
    let shown_metrics = dash.metric_order.len().min(avail_metric_cols);

    // Sort groups according to `dash.table_sort_col` (0 = declaration order).
    let mut order: Vec<usize> = (0..axis.groups.len()).collect();
    if dash.table_sort_col > 0 {
        let col = dash.table_sort_col;
        order.sort_by(|&a, &b| {
            let va = group_sort_key(&axis.groups[a], col);
            let vb = group_sort_key(&axis.groups[b], col);
            vb.total_cmp(&va)
        });
    }

    let best_ret = axis
        .groups
        .iter()
        .filter_map(|g| g.episodes.map(|e| e.mean_return))
        .fold(f32::NEG_INFINITY, f32::max);

    let sort_mark = |col_idx: usize, name: &str| -> String {
        if dash.table_sort_col == col_idx {
            format!("{name}▼")
        } else {
            name.to_string()
        }
    };

    let mut header_cells = vec![
        Cell::from(axis.axis.as_str()),
        Cell::from(sort_mark(1, "ep_ret")),
        Cell::from(sort_mark(2, "ep_len")),
        Cell::from("n"),
    ];
    for (i, m) in dash.metric_order.iter().take(shown_metrics).enumerate() {
        header_cells.push(Cell::from(sort_mark(3 + i, trunc(m, 10))));
    }

    let rows = order.into_iter().map(|idx| {
        let g = &axis.groups[idx];
        let is_best = g
            .episodes
            .is_some_and(|ep| best_ret.is_finite() && (ep.mean_return - best_ret).abs() < 1e-4);
        let label_style = if is_best {
            Style::new().fg(GREEN).bold()
        } else {
            Style::new().fg(Color::White)
        };
        let mut cells = vec![Cell::from(g.label.as_str()).style(label_style)];
        if let Some(ep) = g.episodes {
            cells.push(Cell::from(format!("{:+.2}", ep.mean_return)).style(label_style));
            cells.push(Cell::from(format!("{:.1}", ep.mean_len)));
            cells.push(Cell::from(ep.count.to_string()).style(Style::new().fg(LABEL)));
            for m_i in 0..shown_metrics {
                let text = g
                    .metrics
                    .get(m_i)
                    .map_or_else(|| "-".into(), |mv| fmt_val(f64::from(mv.value)));
                cells.push(Cell::from(text));
            }
        } else {
            cells.push(Cell::from("-").style(Style::new().fg(LABEL)));
            cells.push(Cell::from("-").style(Style::new().fg(LABEL)));
            cells.push(Cell::from("0").style(Style::new().fg(LABEL)));
            for _ in 0..shown_metrics {
                cells.push(Cell::from("-").style(Style::new().fg(LABEL)));
            }
        }
        Row::new(cells)
    });

    let mut widths = vec![
        Constraint::Length(15),
        Constraint::Length(10),
        Constraint::Length(8),
        Constraint::Length(7),
    ];
    for _ in 0..shown_metrics {
        widths.push(Constraint::Min(10));
    }

    let title = format!(
        " By {}  (s: sort · {} groups) ",
        axis.axis,
        axis.groups.len()
    );
    let table = Table::new(rows, widths)
        .header(Row::new(header_cells).style(Style::new().fg(ACCENT).bold()))
        .block(panel(title));
    frame.render_widget(table, area);
}

fn group_sort_key(g: &operant::metrics::TagGroupStats, col: usize) -> f32 {
    match col {
        1 => g.episodes.map_or(f32::NEG_INFINITY, |e| e.mean_return),
        2 => g.episodes.map_or(f32::NEG_INFINITY, |e| e.mean_len),
        n => g.metrics.get(n - 3).map_or(f32::NEG_INFINITY, |m| m.value),
    }
}

// ---------------------------------------------------------------------------
// Tab 3: Compare (Multi-line per-tag Braille plots)
// ---------------------------------------------------------------------------

fn draw_compare(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard) {
    if dash.axes.is_empty() {
        frame.render_widget(
            Paragraph::new(" No Env::slot_tags() declared. Implement Env::slot_tags() to compare groups over time.")
                .style(Style::new().fg(LABEL))
                .block(panel(" Compare Groups ")),
            area,
        );
        return;
    }

    let ax = &dash.axes[dash.selected_axis % dash.axes.len()];
    let metric_names = dash.compare_metric_names();
    let m_key = &metric_names[dash.selected_metric % metric_names.len()];

    let legend_h = (ax.labels.len().clamp(2, 8) + 3) as u16;
    let [bar_area, chart_area, leg_area] = Layout::vertical([
        Constraint::Length(3),
        Constraint::Min(10),
        Constraint::Length(legend_h),
    ])
    .areas(area);

    let selector = Line::from(vec![
        Span::styled(" Axis [a]: ", Style::new().fg(LABEL)),
        Span::styled(&ax.axis, Style::new().fg(ACCENT).bold()),
        Span::styled("    Metric [m]: ", Style::new().fg(LABEL)),
        Span::styled(m_key.as_str(), Style::new().fg(CYAN).bold()),
        Span::styled(
            format!("    ({} groups)", ax.labels.len()),
            Style::new().fg(LABEL),
        ),
    ]);
    frame.render_widget(
        Paragraph::new(selector).block(panel(" Slice Controls ")),
        bar_area,
    );

    let items: Vec<(&str, &Series, Color)> = ax
        .labels
        .iter()
        .enumerate()
        .filter_map(|(i, label)| {
            let gh = ax.groups.get(label)?;
            let series = match m_key.as_str() {
                "ep_ret" => &gh.ep_return,
                "ep_len" => &gh.ep_len,
                other => gh.metrics.get(other)?,
            };
            Some((
                label.as_str(),
                series,
                SERIES_COLORS[i % SERIES_COLORS.len()],
            ))
        })
        .collect();

    let x_max = dash.last.as_ref().map_or(1.0, |l| l.total_steps as f64);
    let title = format!("{} by {}", m_key, ax.axis);
    draw_multi_series_chart(frame, chart_area, &title, &items, x_max, dash.use_ema);

    let leg_rows = items.iter().map(|(label, s, col)| {
        let latest = s.last.map_or("-".into(), fmt_val);
        let ema = s.ema_last.map_or("-".into(), fmt_val);
        let (d_str, d_col) = fmt_delta(
            s.delta(),
            !m_key.contains("crash") && !m_key.contains("pen"),
        );
        let lo = s.min.map_or("-".into(), fmt_val);
        let hi = s.max.map_or("-".into(), fmt_val);
        Row::new(vec![
            Cell::from(Span::styled(
                format!("■ {label}"),
                Style::new().fg(*col).bold(),
            )),
            Cell::from(latest).style(Style::new().fg(Color::White).bold()),
            Cell::from(ema).style(Style::new().fg(LABEL)),
            Cell::from(d_str).style(Style::new().fg(d_col)),
            Cell::from(lo).style(Style::new().fg(LABEL)),
            Cell::from(hi).style(Style::new().fg(LABEL)),
        ])
    });
    let leg_table = Table::new(
        leg_rows,
        [
            Constraint::Min(16),
            Constraint::Length(11),
            Constraint::Length(11),
            Constraint::Length(10),
            Constraint::Length(11),
            Constraint::Length(11),
        ],
    )
    .header(
        Row::new(["Group", "Latest", "EMA", "Δ", "Min", "Max"])
            .style(Style::new().fg(ACCENT).bold()),
    )
    .block(panel(" Group Summary "));
    frame.render_widget(leg_table, leg_area);
}

// ---------------------------------------------------------------------------
// Tab 4: PPO & Actions (2x2 deep diagnostic charts)
// ---------------------------------------------------------------------------

fn draw_ppo_tab(frame: &mut Frame<'_>, area: Rect, dash: &Dashboard, last: &PpoStats) {
    let [row1, row2] =
        Layout::vertical([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(area);
    let [tl, tr] =
        Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(row1);
    let [bl, br] =
        Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]).areas(row2);

    let x_max = last.total_steps as f64;
    let ev_title = format!("Explained Variance  (vf_loss {:.3})", last.value_loss);
    draw_single_series_chart(
        frame,
        tl,
        &ev_title,
        &dash.explained_var,
        x_max,
        GREEN,
        Color::Rgb(40, 100, 70),
        dash.use_ema,
    );

    let ent_title = format!("Policy Entropy  (pg_loss {:+.4})", last.policy_loss);
    draw_single_series_chart(
        frame,
        tr,
        &ent_title,
        &dash.entropy,
        x_max,
        VIOLET,
        Color::Rgb(85, 65, 130),
        dash.use_ema,
    );

    let clip_title = format!("Clip Fraction (%)  (approx_kl {:.4})", last.approx_kl);
    draw_single_series_chart(
        frame,
        bl,
        &clip_title,
        &dash.clip_frac,
        x_max,
        AMBER,
        Color::Rgb(120, 90, 35),
        dash.use_ema,
    );

    // Action distribution over time (top 6 most-used actions by latest share)
    if dash.action_series.is_empty() {
        draw_single_series_chart(
            frame,
            br,
            "Throughput (SPS)",
            &dash.sps,
            x_max,
            CYAN,
            Color::Rgb(35, 90, 120),
            dash.use_ema,
        );
    } else {
        let mut order: Vec<usize> = (0..dash.action_series.len()).collect();
        order.sort_by(|&a, &b| {
            let va = dash.action_series[a].last.unwrap_or(0.0);
            let vb = dash.action_series[b].last.unwrap_or(0.0);
            vb.total_cmp(&va)
        });
        let items: Vec<(&str, &Series, Color)> = order
            .into_iter()
            .take(6)
            .enumerate()
            .map(|(i, idx)| {
                (
                    dash.action_labels[idx].as_str(),
                    &dash.action_series[idx],
                    SERIES_COLORS[i % SERIES_COLORS.len()],
                )
            })
            .collect();
        draw_multi_series_chart(
            frame,
            br,
            "Action Share (%) — Top Actions",
            &items,
            x_max,
            dash.use_ema,
        );
    }
}

// ---------------------------------------------------------------------------
// Chart & formatting helpers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_single_series_chart(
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

fn draw_multi_series_chart(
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

fn panel<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(BORDER))
        .title(title.into().fg(ACCENT).bold())
}

fn kv<'a>(k: &'a str, v: String) -> Line<'a> {
    kv_styled(k, v, Style::new().fg(Color::White).bold())
}

fn kv_styled<'a>(k: &'a str, v: String, style: Style) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!(" {k:<12}"), Style::new().fg(LABEL)),
        Span::styled(v, style),
    ])
}

fn fmt_delta(delta: Option<f64>, higher_good: bool) -> (String, Color) {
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

fn fmt_human(x: f64) -> String {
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

fn fmt_val(x: f64) -> String {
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

fn fmt_duration(s: f64) -> String {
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

fn trunc(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}
