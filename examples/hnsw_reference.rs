//! Export one dataset and measure exact search, default HNSW, and the opt-in repair.
//!
//! The files are the hnswlib input. Python must not draw a second dataset.
//! Pass `small` to skip the 1,000 by 768 builds.

#[allow(dead_code)]
#[path = "../benchmarks/hnsw.rs"]
mod harness;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use harness::{SplitMix64, fill_clustered, fill_spread, percentile};
use sha2::{Digest, Sha256};
use vectorforge::hnsw::{BuildParams, HnswIndex};
use vectorforge::{Collection, Hit, Metric};

const QUERY_SEED: u64 = 0x5646_3034_0000_0016;
const DATA_SEED: u64 = 0x5646_3034_0000_0001;

fn main() {
    let small = std::env::args().any(|arg| arg == "small");
    let root = std::env::var_os("VECTORFORGE_HNSW_REFERENCE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("vectorforge-hnsw-reference"));
    fs::create_dir_all(&root).expect("output directory");
    let mut summary = String::from(
        "case,mode,recall1,recall5,recall10,median_ns,p95_ns,build_ns,layer0,any_layer,nodes,scores,expansions,prunes,back_links,repaired,displaced,heap_bytes,short\n",
    );
    for case in cases(small) {
        summary.push_str(&run_case(&root, &case));
    }
    fs::write(root.join("summary.csv"), &summary).expect("summary");
    print!("{summary}");
}

struct Case {
    name: &'static str,
    kind: Kind,
    data_seed: u64,
    graph_seed: u64,
    max_level: u32,
    m: u32,
    ef_construction: u32,
    ef_search: u32,
    k: usize,
    queries: usize,
}

enum Kind {
    Orthogonal {
        scale: f32,
    },
    TestSpread {
        rows: usize,
        dimension: usize,
    },
    Spread {
        rows: usize,
        dimension: usize,
    },
    Clustered {
        rows: usize,
        dimension: usize,
        clusters: usize,
    },
}

fn cases(small: bool) -> Vec<Case> {
    let mut cases = vec![
        Case {
            name: "orthogonal-seed1",
            kind: Kind::Orthogonal { scale: 5.0 },
            data_seed: 0,
            graph_seed: 1,
            max_level: 4,
            m: 4,
            ef_construction: 8,
            ef_search: 16,
            k: 10,
            queries: 8,
        },
        Case {
            name: "orthogonal-seed2",
            kind: Kind::Orthogonal { scale: 5.0 },
            data_seed: 0,
            graph_seed: 2,
            max_level: 4,
            m: 4,
            ef_construction: 8,
            ef_search: 16,
            k: 10,
            queries: 8,
        },
        Case {
            name: "spread200-m8",
            kind: Kind::TestSpread {
                rows: 200,
                dimension: 32,
            },
            data_seed: DATA_SEED,
            graph_seed: 1,
            max_level: 4,
            m: 8,
            ef_construction: 32,
            ef_search: 32,
            k: 10,
            queries: 8,
        },
        Case {
            name: "spread200-m8-seedb",
            kind: Kind::TestSpread {
                rows: 200,
                dimension: 32,
            },
            data_seed: DATA_SEED ^ 0x9E37_79B9_7F4A_7C15,
            graph_seed: 1,
            max_level: 4,
            m: 8,
            ef_construction: 32,
            ef_search: 32,
            k: 10,
            queries: 8,
        },
        Case {
            name: "spread200-m16",
            kind: Kind::TestSpread {
                rows: 200,
                dimension: 32,
            },
            data_seed: DATA_SEED,
            graph_seed: 1,
            max_level: 4,
            m: 16,
            ef_construction: 32,
            ef_search: 32,
            k: 10,
            queries: 8,
        },
        Case {
            name: "pilot1000x128",
            kind: Kind::Spread {
                rows: 1000,
                dimension: 128,
            },
            data_seed: DATA_SEED,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 20,
        },
        Case {
            name: "pilot1000x128-seedb",
            kind: Kind::Spread {
                rows: 1000,
                dimension: 128,
            },
            data_seed: DATA_SEED ^ 0x9E37_79B9_7F4A_7C15,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 20,
        },
    ];
    if !small {
        cases.push(Case {
            name: "spread1000x768",
            kind: Kind::Spread {
                rows: 1000,
                dimension: 768,
            },
            data_seed: DATA_SEED,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 20,
        });
        cases.push(Case {
            name: "cluster1000x768",
            kind: Kind::Clustered {
                rows: 1000,
                dimension: 768,
                clusters: 32,
            },
            data_seed: DATA_SEED,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 20,
        });
        cases.push(Case {
            name: "spread10000x128",
            kind: Kind::Spread {
                rows: 10_000,
                dimension: 128,
            },
            data_seed: DATA_SEED,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 10,
        });
        cases.push(Case {
            name: "cluster10000x768",
            kind: Kind::Clustered {
                rows: 10_000,
                dimension: 768,
                clusters: 32,
            },
            data_seed: DATA_SEED,
            graph_seed: 0x5646_3034_0000_0014,
            max_level: 16,
            m: 16,
            ef_construction: 128,
            ef_search: 128,
            k: 10,
            queries: 10,
        });
    }
    cases
}

struct Dataset {
    rows: Vec<(u64, Vec<f32>)>,
    queries: Vec<Vec<f32>>,
    dimension: usize,
}

fn run_case(root: &Path, case: &Case) -> String {
    let data = dataset(case);
    let dir = root.join(case.name);
    fs::create_dir_all(&dir).expect("case directory");
    let mut collection = Collection::new(data.dimension, Metric::Dot).expect("collection");
    for (id, row) in &data.rows {
        collection.insert(*id, row).expect("insert");
    }
    let mut exact_ids = Vec::new();
    for query in &data.queries {
        let hits = collection.search(query, case.k).expect("exact");
        if hits.len() != case.k {
            panic!("{} exact returned {}", case.name, hits.len());
        }
        exact_ids.extend(hits.iter().map(|hit| hit.id));
    }
    write_dataset(&dir, case, &data, &exact_ids);
    let params = BuildParams::new(
        case.m,
        case.max_level,
        case.graph_seed,
        case.ef_construction,
    )
    .expect("params");
    let mut lines = String::from(
        "mode,recall1,recall5,recall10,median_ns,p95_ns,build_ns,layer0,any_layer,nodes,scores,expansions,prunes,back_links,repaired,displaced,heap_bytes,short\n",
    );
    lines.push_str(&measure(
        case,
        &collection,
        &data,
        &exact_ids,
        params,
        false,
    ));
    lines.push_str(&measure(case, &collection, &data, &exact_ids, params, true));
    fs::write(dir.join("vectorforge.csv"), &lines).expect("vectorforge csv");
    eprintln!("{} vectorforge done", case.name);
    lines
        .lines()
        .skip(1)
        .map(|line| format!("{},{line}\n", case.name))
        .collect()
}

fn measure(
    case: &Case,
    collection: &Collection,
    data: &Dataset,
    exact_ids: &[u64],
    params: BuildParams,
    repair: bool,
) -> String {
    let started = Instant::now();
    let index = if repair {
        HnswIndex::build_keeping_an_in_edge(collection, params).expect("repair")
    } else {
        HnswIndex::build(collection, params).expect("build")
    };
    let build_ns = started.elapsed().as_nanos();
    let mode = if repair { "repair" } else { "baseline" };
    let layer0 = index.len() - index.unreachable_nodes().expect("walk").len();
    let any_layer = reachable_any_layer(&index);
    let _ = index
        .search(&data.queries[0], case.k, case.ef_search)
        .expect("warmup");
    for _ in 0..4 {
        let _ = index
            .search(&data.queries[0], case.k, case.ef_search)
            .expect("warmup");
    }
    let mut samples = Vec::new();
    let mut recall1 = 0usize;
    let mut recall5 = 0usize;
    let mut recall10 = 0usize;
    let mut total1 = 0usize;
    let mut total5 = 0usize;
    let mut total10 = 0usize;
    let mut short = 0usize;
    for pass in 0..3 {
        for (query_index, query) in data.queries.iter().enumerate() {
            let started = Instant::now();
            let hits = index.search(query, case.k, case.ef_search).expect("search");
            samples.push(started.elapsed().as_nanos());
            if pass != 0 {
                continue;
            }
            if hits.len() < case.k {
                short += 1;
            }
            let exact = &exact_ids[query_index * case.k..(query_index + 1) * case.k];
            let (matched, total) = count_recall(exact, &hits, 1);
            recall1 += matched;
            total1 += total;
            let (matched, total) = count_recall(exact, &hits, 5);
            recall5 += matched;
            total5 += total;
            let (matched, total) = count_recall(exact, &hits, case.k);
            recall10 += matched;
            total10 += total;
        }
    }
    let stats = index.stats();
    let heap = index.footprint().allocated_heap_bytes();
    format!(
        "{mode},{recall1}/{total1},{recall5}/{total5},{recall10}/{total10},{},{},{build_ns},{layer0},{any_layer},{},{},{},{},{},{},{},{heap},{short}\n",
        percentile(&samples, 50).expect("median"),
        percentile(&samples, 95).expect("p95"),
        index.len(),
        stats.score_evaluations,
        stats.expansions,
        stats.prunes,
        stats.pruned_back_links,
        stats.repaired_edges,
        stats.displaced_by_repair,
    )
}

fn reachable_any_layer(index: &HnswIndex<'_>) -> usize {
    let count = index.len();
    let mut seen = vec![false; count];
    let Some(entry) = index.entry() else {
        return 0;
    };
    let mut stack = vec![entry];
    seen[entry as usize] = true;
    while let Some(node) = stack.pop() {
        let level = index.level(node).expect("level");
        for layer in 0..=level {
            for &next in index.neighbours(node, layer).expect("links") {
                if !seen[next as usize] {
                    seen[next as usize] = true;
                    stack.push(next);
                }
            }
        }
    }
    seen.iter().filter(|seen| **seen).count()
}

fn count_recall(exact: &[u64], hits: &[Hit], k: usize) -> (usize, usize) {
    let exact = &exact[..k.min(exact.len())];
    let matched = exact
        .iter()
        .filter(|id| hits.iter().take(k).any(|hit| hit.id == **id))
        .count();
    (matched, exact.len())
}

fn dataset(case: &Case) -> Dataset {
    match case.kind {
        Kind::Orthogonal { scale } => {
            let mut rows = Vec::new();
            for cluster in 0..8u64 {
                for i in 0..20u64 {
                    let mut vector = vec![0.0f32; 8];
                    vector[cluster as usize] = scale + i as f32 * 0.01;
                    vector[(cluster as usize + 1) % 8] = 0.05;
                    rows.push((cluster * 20 + i + 1, vector));
                }
            }
            let queries = (0..8)
                .map(|cluster| {
                    let mut query = vec![0.0f32; 8];
                    query[cluster] = 1.0;
                    query
                })
                .collect();
            Dataset {
                rows,
                queries,
                dimension: 8,
            }
        }
        Kind::TestSpread { rows, dimension } => {
            let mut rng = SplitMix64::new(case.data_seed);
            let mut stored = Vec::new();
            for id in 0..rows as u64 {
                let row = (0..dimension).map(|_| test_unit(&mut rng)).collect();
                stored.push((id + 1, row));
            }
            let mut rng = SplitMix64::new(QUERY_SEED);
            let queries = (0..case.queries)
                .map(|_| (0..dimension).map(|_| test_unit(&mut rng)).collect())
                .collect();
            Dataset {
                rows: stored,
                queries,
                dimension,
            }
        }
        Kind::Spread { rows, dimension } => generated(case, rows, dimension, None),
        Kind::Clustered {
            rows,
            dimension,
            clusters,
        } => generated(case, rows, dimension, Some(clusters)),
    }
}

fn generated(case: &Case, rows: usize, dimension: usize, clusters: Option<usize>) -> Dataset {
    let mut rng = SplitMix64::new(case.data_seed);
    let matrix = match clusters {
        Some(clusters) => fill_clustered(&mut rng, rows, dimension, clusters, false),
        None => fill_spread(&mut rng, rows, dimension, false),
    };
    let mut rng = SplitMix64::new(QUERY_SEED);
    let queries_matrix = fill_spread(&mut rng, case.queries, dimension, false);
    Dataset {
        rows: matrix
            .chunks(dimension)
            .enumerate()
            .map(|(row, values)| (row as u64, values.to_vec()))
            .collect(),
        queries: queries_matrix
            .chunks(dimension)
            .map(|row| row.to_vec())
            .collect(),
        dimension,
    }
}

fn test_unit(rng: &mut SplitMix64) -> f32 {
    let draw = rng.next_u64() >> 11;
    let unit = draw as f64 / (1u64 << 53) as f64;
    (unit * 2.0 - 1.0) as f32
}

fn write_dataset(dir: &Path, case: &Case, data: &Dataset, exact_ids: &[u64]) {
    let mut vectors = Vec::new();
    let mut ids = Vec::new();
    for (id, row) in &data.rows {
        ids.extend_from_slice(&id.to_le_bytes());
        for value in row {
            vectors.extend_from_slice(&value.to_le_bytes());
        }
    }
    let mut queries = Vec::new();
    for query in &data.queries {
        for value in query {
            queries.extend_from_slice(&value.to_le_bytes());
        }
    }
    let mut exact = Vec::new();
    for id in exact_ids {
        exact.extend_from_slice(&id.to_le_bytes());
    }
    fs::write(dir.join("vectors.f32"), &vectors).expect("vectors");
    fs::write(dir.join("queries.f32"), &queries).expect("queries");
    fs::write(dir.join("ids.u64"), &ids).expect("ids");
    fs::write(dir.join("exact.u64"), &exact).expect("exact");
    let meta = format!(
        "name={}\nrows={}\ndimension={}\nmetric=dot\nm={}\nef_construction={}\nef_search={}\nk={}\ndata_seed={}\ngraph_seed={}\nquery_seed={QUERY_SEED}\nvector_sha256={}\nquery_sha256={}\nid_sha256={}\nexact_sha256={}\n",
        case.name,
        data.rows.len(),
        data.dimension,
        case.m,
        case.ef_construction,
        case.ef_search,
        case.k,
        case.data_seed,
        case.graph_seed,
        sha256(&vectors),
        sha256(&queries),
        sha256(&ids),
        sha256(&exact),
    );
    fs::write(dir.join("meta.txt"), meta).expect("meta");
}

fn sha256(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
