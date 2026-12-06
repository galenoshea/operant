//! Rendering and interaction tests for `operant-monitor` TUI using `ratatui::backend::TestBackend`.
#![cfg(feature = "tui")]

use operant::metrics::{
    EpisodeStats, MetricAgg, MetricValue, PpoStats, TagAxisStats, TagGroupStats,
};
use operant_monitor::tui::ui;
use operant_monitor::{Dashboard, KeyAction, RunPhase, Series, Tab};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

fn make_stats(iter: usize, base_ret: f32) -> PpoStats {
    PpoStats {
        iter,
        total_steps: iter as u64 * 262_144,
        sps: 9_800_000.0,
        lr: 0.008,
        episodes: Some(EpisodeStats {
            count: 4000,
            mean_len: 710.0,
            mean_return: base_ret,
        }),
        policy_loss: -0.02,
        value_loss: 1.85,
        entropy: 0.78,
        approx_kl: 0.012,
        clip_frac: 0.14,
        explained_var: 0.94,
        action_names: vec![
            "gas".into(),
            "gas_L".into(),
            "gas_R".into(),
            "coast".into(),
            "brake".into(),
        ],
        action_dist: vec![0.25, 0.45, 0.25, 0.03, 0.02],
        metrics: vec![
            MetricValue {
                name: "speed_mps".into(),
                agg: MetricAgg::Mean,
                value: 49.5,
            },
            MetricValue {
                name: "crashes".into(),
                agg: MetricAgg::Sum,
                value: 0.12,
            },
            MetricValue {
                name: "rew_progress".into(),
                agg: MetricAgg::Sum,
                value: base_ret + 15.0,
            },
            MetricValue {
                name: "rew_race".into(),
                agg: MetricAgg::Sum,
                value: 18.0,
            },
            MetricValue {
                name: "rew_penalty".into(),
                agg: MetricAgg::Sum,
                value: -33.0,
            },
        ],
        tags: vec![
            TagAxisStats {
                axis: "map".into(),
                groups: vec![
                    TagGroupStats {
                        label: "Alpine GP".into(),
                        episodes: Some(EpisodeStats {
                            count: 2000,
                            mean_len: 950.0,
                            mean_return: base_ret + 40.0,
                        }),
                        metrics: vec![
                            MetricValue {
                                name: "speed_mps".into(),
                                agg: MetricAgg::Mean,
                                value: 51.0,
                            },
                            MetricValue {
                                name: "crashes".into(),
                                agg: MetricAgg::Sum,
                                value: 0.03,
                            },
                        ],
                    },
                    TagGroupStats {
                        label: "Redrock Peaks".into(),
                        episodes: Some(EpisodeStats {
                            count: 2000,
                            mean_len: 470.0,
                            mean_return: base_ret - 40.0,
                        }),
                        metrics: vec![
                            MetricValue {
                                name: "speed_mps".into(),
                                agg: MetricAgg::Mean,
                                value: 48.0,
                            },
                            MetricValue {
                                name: "crashes".into(),
                                agg: MetricAgg::Sum,
                                value: 0.21,
                            },
                        ],
                    },
                ],
            },
            TagAxisStats {
                axis: "role".into(),
                groups: vec![
                    TagGroupStats {
                        label: "DEFENDER".into(),
                        episodes: Some(EpisodeStats {
                            count: 2000,
                            mean_len: 710.0,
                            mean_return: base_ret + 5.0,
                        }),
                        metrics: vec![MetricValue {
                            name: "speed_mps".into(),
                            agg: MetricAgg::Mean,
                            value: 49.0,
                        }],
                    },
                    TagGroupStats {
                        label: "HUNTER".into(),
                        episodes: Some(EpisodeStats {
                            count: 2000,
                            mean_len: 710.0,
                            mean_return: base_ret + 12.0,
                        }),
                        metrics: vec![MetricValue {
                            name: "speed_mps".into(),
                            agg: MetricAgg::Mean,
                            value: 50.0,
                        }],
                    },
                ],
            },
        ],
    }
}

fn render_text(dash: &Dashboard, width: u16, height: u16) -> String {
    let mut term = Terminal::new(TestBackend::new(width, height)).expect("terminal");
    term.draw(|f| ui::render(f, dash)).expect("draw");
    term.backend()
        .buffer()
        .content()
        .iter()
        .map(ratatui::buffer::Cell::symbol)
        .collect()
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

#[test]
fn all_tabs_render_cleanly_across_terminal_sizes() {
    let mut dash = Dashboard::new("rlcing");
    dash.total_steps = Some(786_432_000);
    dash.set_status("Compiling cuTile kernels...");

    let startup = render_text(&dash, 120, 36);
    assert!(startup.contains("Compiling cuTile kernels"));

    dash.mark_ready("RTX 3090", 52.3);
    dash.apply_stats(make_stats(100, 65.0));
    dash.apply_stats(make_stats(200, 125.0));

    for tab in Tab::ALL {
        dash.tab = tab;
        let wide = render_text(&dash, 160, 44);
        let std = render_text(&dash, 120, 36);
        let narrow = render_text(&dash, 60, 22);
        assert!(wide.contains("rlcing"));
        assert!(std.contains("RTX 3090"));
        assert!(!narrow.is_empty());

        match tab {
            Tab::Overview => {
                assert!(std.contains("Mean Episode Return"));
                assert!(std.contains("Reward Dissection"));
                assert!(std.contains("Action Distribution"));
            }
            Tab::Tables => {
                assert!(std.contains("PPO Diagnostics"));
                assert!(std.contains("Alpine GP"));
                assert!(std.contains("Redrock Peaks"));
                assert!(std.contains("DEFENDER"));
            }
            Tab::Compare => {
                assert!(std.contains("Slice Controls"));
                assert!(std.contains("Group Summary"));
                assert!(std.contains("Alpine GP"));
            }
            Tab::Ppo => {
                assert!(std.contains("Explained Variance"));
                assert!(std.contains("Policy Entropy"));
                assert!(std.contains("Clip Fraction"));
            }
        }
    }

    dash.mark_error("CUDA OOM");
    let err_view = render_text(&dash, 100, 24);
    assert!(err_view.contains("CUDA OOM"));
}

#[test]
fn keyboard_navigation_and_graceful_stop_work() {
    let mut dash = Dashboard::new("test");
    dash.mark_ready("GPU", 1.0);
    dash.apply_stats(make_stats(10, 50.0));

    assert_eq!(dash.tab, Tab::Overview);
    assert_eq!(dash.handle_key(key(KeyCode::Tab)), KeyAction::None);
    assert_eq!(dash.tab, Tab::Tables);
    assert_eq!(dash.handle_key(key(KeyCode::Char('3'))), KeyAction::None);
    assert_eq!(dash.tab, Tab::Compare);
    assert_eq!(dash.handle_key(key(KeyCode::Char('a'))), KeyAction::None);
    assert_eq!(dash.selected_axis, 1);
    assert_eq!(dash.handle_key(key(KeyCode::Char('m'))), KeyAction::None);
    assert_eq!(dash.selected_metric, 1);
    assert_eq!(dash.handle_key(key(KeyCode::Char('s'))), KeyAction::None);
    assert_eq!(dash.table_sort_col, 1);
    assert_eq!(dash.handle_key(key(KeyCode::Char('e'))), KeyAction::None);
    assert!(!dash.use_ema);

    // First `q` requests graceful stop; second `q` exits immediately.
    assert_eq!(
        dash.handle_key(key(KeyCode::Char('q'))),
        KeyAction::RequestStop
    );
    assert_eq!(dash.phase, RunPhase::Stopping);
    assert_eq!(dash.handle_key(key(KeyCode::Char('q'))), KeyAction::ExitNow);
}

#[test]
fn series_history_stays_bounded_and_ignores_non_finite() {
    let mut s = Series::default();
    s.push(0.0, f64::NAN);
    s.push(1.0, f64::INFINITY);
    assert!(s.raw.is_empty());

    for i in 0..1200 {
        s.push(i as f64, i as f64 * 2.0);
    }
    assert!(s.raw.len() < 512);
    assert_eq!(s.raw.len(), s.ema.len());
    assert!(s.raw.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(s.delta(), Some(2.0));
}
