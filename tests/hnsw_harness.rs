#[allow(dead_code)]
#[path = "../benchmarks/hnsw.rs"]
mod hnsw;

use std::fs;
use std::path::PathBuf;

use hnsw::{
    BuildSpec, Corpus, DATA_SEED, Progress, QUERY_SEED, Shape, Spec, SplitMix64, append_record,
    complete_lines, fill_clustered, fill_spread, id_recall, metric_order, parse_proc_status,
    summarize, validate_build, validate_ef, validate_spec,
};
use vectorforge::{Collection, Hit, Metric};

fn hit(id: u64, score: f64) -> Hit {
    Hit { id, score }
}

fn temp_dir() -> PathBuf {
    let root = std::env::var_os("VECTORFORGE_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = root.join(format!("vectorforge-hnsw-harness-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("dir");
    dir
}

#[test]
fn proc_status_reads_current_and_peak_resident_kilobytes() {
    let (current, peak) =
        parse_proc_status("Name:\tbench\nVmRSS:\t4 kB\nVmHWM:\t8 kB\n").expect("status");
    assert_eq!(current, 4 * 1024);
    assert_eq!(peak, 8 * 1024);
    assert!(parse_proc_status("VmRSS:\t1 kB\n").is_err());
}

#[test]
fn the_spread_generator_repeats_for_the_same_seed() {
    let mut first = SplitMix64::new(DATA_SEED);
    let mut second = SplitMix64::new(DATA_SEED);
    assert_eq!(
        fill_spread(&mut first, 5, 4, true),
        fill_spread(&mut second, 5, 4, true)
    );
}

#[test]
fn queries_use_a_different_seed_from_the_dataset() {
    let mut data = SplitMix64::new(DATA_SEED);
    let mut queries = SplitMix64::new(QUERY_SEED);
    let rows = fill_spread(&mut data, 1, 8, false);
    let query = fill_spread(&mut queries, 1, 8, false);
    assert_ne!(rows, query);
    let mut again = SplitMix64::new(DATA_SEED);
    assert_eq!(fill_spread(&mut again, 1, 8, false), rows);
}

#[test]
fn clustered_rows_stay_finite_for_cosine() {
    let mut rng = SplitMix64::new(DATA_SEED);
    let rows = fill_clustered(&mut rng, 8, 4, 2, true);
    assert_eq!(rows.len(), 32);
    assert!(rows.iter().all(|value| value.is_finite()));
}

#[test]
fn recall_counts_missing_hits_against_the_exact_list() {
    let exact = vec![hit(1, 3.0), hit(2, 2.0), hit(3, 1.0)];
    let approx = vec![hit(2, 2.0), hit(9, 0.0)];
    assert_eq!(id_recall(&exact, &approx).expect("recall"), 1.0 / 3.0);
    let short = vec![hit(1, 3.0)];
    assert_eq!(id_recall(&exact, &short).expect("short"), 1.0 / 3.0);
    assert!(id_recall(&exact, &[hit(1, 3.0), hit(1, 3.0)]).is_err());
}

#[test]
fn squared_distance_order_rejects_a_larger_score_first() {
    assert!(metric_order(
        Metric::SquaredEuclidean,
        &[hit(2, 1.0), hit(1, 4.0)]
    ));
    assert!(!metric_order(
        Metric::SquaredEuclidean,
        &[hit(1, 4.0), hit(2, 1.0)]
    ));
    assert!(metric_order(Metric::Dot, &[hit(1, 0.0), hit(9, 0.0)]));
    assert!(!metric_order(Metric::Dot, &[hit(9, 0.0), hit(1, 0.0)]));
}

#[test]
fn parameters_reject_an_empty_spec_a_short_ef_and_m_of_one() {
    let mut spec = Spec {
        rows: 0,
        dimension: 4,
        k: 1,
        queries: 1,
        warmup: 0,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: DATA_SEED,
        query_seed: QUERY_SEED,
    };
    assert!(validate_spec(&spec).is_err());
    spec.rows = 10;
    spec.shape = Shape::Clustered { clusters: 0 };
    assert!(validate_spec(&spec).is_err());
    assert!(validate_ef(10, 10, 0).is_err());
    assert!(validate_ef(10, 10, 9).is_err());
    assert!(validate_ef(10, 10, 10).is_ok());
    assert!(
        validate_build(&BuildSpec {
            m: 1,
            max_level: 4,
            graph_seed: 1,
            ef_construction: 16,
        })
        .is_err()
    );
    assert!(
        validate_build(&BuildSpec {
            m: 8,
            max_level: 4,
            graph_seed: 1,
            ef_construction: 4,
        })
        .is_err()
    );
}

#[test]
fn percentile_and_throughput_use_the_whole_timed_loop() {
    let summary = summarize(&[10, 20, 30, 40]).expect("summary");
    assert_eq!(summary.p50_ns, 20);
    assert_eq!(summary.p95_ns, 40);
    assert_eq!(summary.min_ns, 10);
    assert_eq!(summary.max_ns, 40);
    assert_eq!(summary.mean_ns, 25);
    assert_eq!(summary.total_ns, 100);
    assert_eq!(summary.queries_per_second, 40_000_000.0);
}

#[test]
fn csv_keeps_finished_rows_and_drops_a_partial_tail() {
    let dir = temp_dir();
    let path = dir.join("rows.csv");
    append_record(&path, "name,ef", "alpha,16").expect("first");
    append_record(&path, "name,ef", "beta,32").expect("second");
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("open");
    use std::io::Write;
    write!(file, "partial,64").expect("partial");
    let text = fs::read_to_string(&path).expect("read");
    assert_eq!(
        complete_lines(&text),
        vec!["name,ef", "alpha,16", "beta,32"]
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_small_graph_matches_engine_scores_and_accounts_for_its_slots() {
    let spec = Spec {
        rows: 3,
        dimension: 2,
        k: 2,
        queries: 1,
        warmup: 0,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: DATA_SEED,
        query_seed: QUERY_SEED,
    };
    let matrix = vec![1.0f32, 0.0, 0.0, 1.0, -1.0, 0.0];
    let ids = vec![10u64, 20, 5];
    let mut collection = Collection::new(2, Metric::Dot).expect("dimension");
    collection.insert(10, &[1.0, 0.0]).expect("10");
    collection.insert(20, &[0.0, 1.0]).expect("20");
    collection.insert(5, &[-1.0, 0.0]).expect("5");
    let corpus =
        Corpus::from_parts(spec, collection, matrix, ids, vec![1.0, 0.0], 1).expect("corpus");
    let exact = corpus.time_exact(1).expect("exact");
    assert_eq!(exact.hits[0][0].id, 10);
    assert_eq!(exact.hits[0][0].score, 1.0);
    assert_eq!(exact.hits[0][1].id, 20);
    assert_eq!(exact.hits[0][1].score, 0.0);
    let mut timed_recall = None;
    let facts = corpus
        .time_hnsw(
            &BuildSpec {
                m: 2,
                max_level: 0,
                graph_seed: 1,
                ef_construction: 2,
            },
            &[2],
            1,
            &exact.hits,
            |progress| {
                if let Progress::Timed(_, timed) = progress {
                    timed_recall = Some(timed.recall_at_k);
                    assert_eq!(timed.trials.len(), 1);
                    assert_eq!(timed.trials[0].len(), 1);
                }
                if let Progress::Counted(counted) = progress {
                    assert!(counted.mean_scores >= 1.0);
                    assert!(counted.mean_scores <= 3.0);
                }
            },
        )
        .expect("hnsw");
    assert_eq!(timed_recall, Some(1.0));
    assert_eq!(facts.storage.component_bytes_len(), 24);
    assert!(facts.storage.component_capacity >= facts.storage.component_len);
    assert!(facts.footprint.adjacency_capacity >= facts.footprint.adjacency_len);
    assert!(facts.footprint.allocated_heap_bytes() >= facts.footprint.adjacency_allocated_bytes());
    assert_eq!(
        facts.layers.reachable + facts.layers.unreachable,
        facts.footprint.nodes
    );
    assert_eq!(facts.layers.any_layer_reachable, facts.layers.reachable);
    assert_eq!(
        facts.footprint.adjacency_len,
        facts.layers.edges.iter().sum::<usize>()
    );
}

#[test]
fn ef_below_the_result_count_is_rejected_before_a_timed_walk() {
    let spec = Spec {
        rows: 4,
        dimension: 2,
        k: 3,
        queries: 1,
        warmup: 0,
        metric: Metric::Dot,
        shape: Shape::Spread,
        data_seed: 7,
        query_seed: 8,
    };
    let corpus = Corpus::prepare(&spec).expect("prepare");
    let exact = corpus.time_exact(1).expect("exact");
    let error = corpus
        .time_hnsw(
            &BuildSpec {
                m: 2,
                max_level: 0,
                graph_seed: 1,
                ef_construction: 2,
            },
            &[2],
            1,
            &exact.hits,
            |_| {},
        )
        .expect_err("short ef");
    assert!(error.contains("efSearch"));
}
