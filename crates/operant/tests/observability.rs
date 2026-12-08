//! Pure-Rust unit tests for `operant::metrics` (`MetricSpec`, `SlotTag`, `PpoStats::flat_scalars`).
//! Runs cleanly both with default CUDA features and with `--no-default-features`.

use std::collections::HashMap;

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
    assert!(!MetricSpec::sum("a").is_reward_term());
    assert_eq!(MetricSpec::mean("b").agg, MetricAgg::Mean);
    assert!(!MetricSpec::mean("b").is_reward_term());
    let r1 = MetricSpec::reward("c", 2.5);
    assert_eq!(r1.agg, MetricAgg::Sum);
    assert_eq!(r1.reward_weight, Some(2.5));
    assert!(r1.is_reward_term());
    let r2 = MetricSpec::reward_mean("d", -0.15);
    assert_eq!(r2.agg, MetricAgg::Mean);
    assert_eq!(r2.reward_weight, Some(-0.15));
    assert!(r2.is_reward_term());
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
