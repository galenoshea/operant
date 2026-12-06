//! Pure-Rust unit tests for metrics, `SlotTag`, `PpoStats::flat_scalars`, and zero-dep sinks.
//! Runs cleanly both with default CUDA features and with `--no-default-features`.

use std::collections::HashMap;

use operant::log::{ConsoleReporter, HtmlReport, JsonlWriter, MultiSink, RunSink};
use operant::metrics::{
    EpisodeStats, MAX_METRICS, MetricAgg, MetricSpec, MetricValue, PpoStats, SlotTag, TagAxisStats,
    TagGroupStats, metric_stride,
};

fn sample_stats(iter: usize, ret: f32) -> PpoStats {
    PpoStats {
        iter,
        total_steps: (iter as u64) * 131_072,
        sps: 9_850_000.0,
        lr: 0.025,
        episodes: Some(EpisodeStats {
            count: 512,
            mean_len: 120.0,
            mean_return: ret,
        }),
        policy_loss: -0.0125,
        value_loss: 0.34,
        entropy: 1.42,
        approx_kl: 0.0045,
        clip_frac: 0.062,
        explained_var: 0.87,
        action_names: vec!["gas".into(), "left".into(), "right".into(), "brake".into()],
        action_dist: vec![0.50, 0.22, 0.20, 0.08],
        metrics: vec![
            MetricValue {
                name: "speed_mps".into(),
                agg: MetricAgg::Mean,
                value: 38.5,
            },
            MetricValue {
                name: "rew_overtake".into(),
                agg: MetricAgg::Sum,
                value: 6.25,
            },
        ],
        tags: vec![
            TagAxisStats {
                axis: "map".into(),
                groups: vec![
                    TagGroupStats {
                        label: "alpine".into(),
                        episodes: Some(EpisodeStats {
                            count: 256,
                            mean_len: 125.0,
                            mean_return: ret + 5.0,
                        }),
                        metrics: vec![
                            MetricValue {
                                name: "speed_mps".into(),
                                agg: MetricAgg::Mean,
                                value: 36.0,
                            },
                            MetricValue {
                                name: "rew_overtake".into(),
                                agg: MetricAgg::Sum,
                                value: 5.5,
                            },
                        ],
                    },
                    TagGroupStats {
                        label: "monza".into(),
                        episodes: Some(EpisodeStats {
                            count: 256,
                            mean_len: 115.0,
                            mean_return: ret - 5.0,
                        }),
                        metrics: vec![
                            MetricValue {
                                name: "speed_mps".into(),
                                agg: MetricAgg::Mean,
                                value: 41.0,
                            },
                            MetricValue {
                                name: "rew_overtake".into(),
                                agg: MetricAgg::Sum,
                                value: 7.0,
                            },
                        ],
                    },
                ],
            },
            TagAxisStats {
                axis: "role".into(),
                groups: vec![TagGroupStats {
                    label: "hunter".into(),
                    episodes: None,
                    metrics: Vec::new(),
                }],
            },
        ],
    }
}

#[test]
fn metric_stride_powers_of_two() {
    assert_eq!(metric_stride(0), 0);
    assert_eq!(metric_stride(1), 1);
    assert_eq!(metric_stride(2), 2);
    assert_eq!(metric_stride(3), 4);
    assert_eq!(metric_stride(4), 4);
    assert_eq!(metric_stride(5), 8);
    assert_eq!(metric_stride(8), 8);
    assert_eq!(metric_stride(9), 16);
    assert_eq!(metric_stride(MAX_METRICS), 16);
    assert_eq!(MetricSpec::sum("a").agg, MetricAgg::Sum);
    assert_eq!(MetricSpec::mean("b").agg, MetricAgg::Mean);
}

#[test]
fn slot_tag_validation_rejects_bad_inputs() {
    assert!(SlotTag::new("", ["a"], vec![0; 4]).validate(4).is_err());
    assert!(
        SlotTag::new("map", Vec::<String>::new(), vec![])
            .validate(0)
            .is_err()
    );
    assert!(
        SlotTag::new("map", ["alpine", ""], vec![0, 1])
            .validate(2)
            .is_err()
    );
    assert!(
        SlotTag::new("map", ["alpine", "monza"], vec![0, 1, 0])
            .validate(4)
            .is_err()
    );
    assert!(
        SlotTag::new("map", ["alpine", "monza"], vec![0, 2])
            .validate(2)
            .is_err()
    );
    assert!(
        SlotTag::new("map", ["alpine", "monza"], vec![0, 1, 0, 1])
            .validate(4)
            .is_ok()
    );
}

#[test]
fn flat_scalars_contains_full_namespaced_schema() {
    let st = sample_stats(10, 100.0);
    assert_eq!(st.metric("speed_mps"), Some(38.5));
    assert_eq!(st.metric("missing"), None);
    assert_eq!(
        st.tag("map")
            .and_then(|a| a.group("monza"))
            .and_then(|g| g.metric("speed_mps")),
        Some(41.0)
    );

    let map: HashMap<String, f64> = st.flat_scalars().into_iter().collect();
    assert!((map["perf/sps"] - 9_850_000.0).abs() < 1e-6);
    assert!((map["perf/lr"] - 0.025).abs() < 1e-6);
    assert!((map["ppo/clip_frac"] - 0.062).abs() < 1e-6);
    assert!((map["ppo/explained_var"] - 0.87).abs() < 1e-6);
    assert!((map["ep/count"] - 512.0).abs() < 1e-6);
    assert!((map["ep/mean_return"] - 100.0).abs() < 1e-6);
    assert!((map["action/gas"] - 0.50).abs() < 1e-6);
    assert!((map["metric/rew_overtake"] - 6.25).abs() < 1e-6);
    assert!((map["tag/map/alpine/ep/mean_return"] - 105.0).abs() < 1e-6);
    assert!((map["tag/map/monza/metric/speed_mps"] - 41.0).abs() < 1e-6);
    assert!(!map.contains_key("tag/role/hunter/ep/mean_return"));
}

#[test]
fn console_reporter_formats_tables_and_sparkline() {
    let mut rep = ConsoleReporter::to_writer(Vec::<u8>::new()).with_title("rlcing");
    rep.log(&sample_stats(1, 50.0)).expect("log 1");
    rep.log(&sample_stats(2, 100.0)).expect("log 2");
    rep.finish().expect("finish");

    let text = String::from_utf8(rep.into_inner()).expect("utf8");
    assert!(text.contains("rlcing | iter     2"));
    assert!(text.contains("clip   6.2%"));
    assert!(text.contains("ev +0.870"));
    assert!(text.contains("gas 50.0%"));
    assert!(text.contains("speed_mps="));
    assert!(text.contains("alpine"));
    assert!(text.contains("monza"));
    assert!(text.contains('▁') && text.contains('█'));
}

#[test]
fn jsonl_writer_escapes_strings_and_sanitizes_non_finite_floats() {
    let mut st = sample_stats(3, f32::NAN);
    st.sps = f64::INFINITY;
    st.metrics[0].name = "a\"b\\c\nd".into();

    let mut w = JsonlWriter::from_writer(Vec::<u8>::new());
    w.log(&st).expect("log");
    w.finish().expect("finish");

    let raw = String::from_utf8(w.into_inner()).expect("utf8");
    let lines: Vec<&str> = raw.lines().collect();
    assert_eq!(lines.len(), 1);
    let line = lines[0];
    assert!(line.starts_with("{\"iter\":3,"));
    assert!(line.ends_with('}'));
    assert!(line.contains("\"sps\":null"));
    assert!(line.contains("\"mean_return\":null"));
    assert!(line.contains("\"a\\\"b\\\\c\\nd\":38.5"));
    assert!(!line.contains("NaN"));
    assert!(!line.contains("inf"));
}

#[test]
fn html_report_and_multi_sink_generate_offline_self_contained_report() {
    let dir = std::env::temp_dir().join(format!("operant_report_test_{}", std::process::id()));
    let html_path = dir.join("report.html");
    let jsonl_path = dir.join("metrics.jsonl");

    let mut sink = MultiSink::new()
        .with(JsonlWriter::create(&jsonl_path).expect("jsonl"))
        .with(HtmlReport::new(&html_path, "Test </script> Run").live_every(2));

    let mut st1 = sample_stats(1, 20.0);
    st1.metrics[0].name = "rew_</script>_safe".into();
    let st2 = sample_stats(2, 65.0);
    sink.log(&st1).expect("log 1");
    sink.log(&st2).expect("log 2");
    sink.finish().expect("finish");

    let html = std::fs::read_to_string(&html_path).expect("read html");
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("Test &lt;/script&gt; Run"));
    assert!(
        !html.contains("<script src") && !html.contains("<link ") && !html.contains("https://")
    );
    assert!(html.contains("rew_<\\/script>_safe"));
    assert!(html.contains("Reward Dissection"));

    let jsonl = std::fs::read_to_string(&jsonl_path).expect("read jsonl");
    assert_eq!(jsonl.lines().count(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}
