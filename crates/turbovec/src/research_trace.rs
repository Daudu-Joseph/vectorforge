//! Optional candidate-stage recording for research diagnostics.
//!
//! Off unless the `research-trace` feature is enabled and a caller has
//! armed the collector. Default search does not read this module.

use std::sync::Mutex;
use std::time::Instant;

/// One query's staged-search candidate lists, in slot order of appearance.
#[derive(Clone, Debug, Default)]
pub struct StageTrace {
    pub planes: bool,
    pub k: usize,
    pub n_allowed: usize,
    pub s_len: usize,
    pub mid_len: usize,
    pub t_len: usize,
    pub rescore_all_on_pool: bool,
    pub shortlist: Vec<usize>,
    pub shortlist_scores: Vec<f32>,
    pub after_first: Vec<usize>,
    pub after_first_scores: Vec<f32>,
    pub after_mid: Vec<usize>,
    pub after_mid_scores: Vec<f32>,
    pub after_full: Vec<usize>,
    pub after_full_scores: Vec<f32>,
    pub rescore_input: Vec<usize>,
    pub rescore_input_scores: Vec<f32>,
    pub rescore_output: Vec<usize>,
    pub rescore_scores: Vec<f32>,
    pub compressed_topk: Vec<i64>,
    pub compressed_topk_scores: Vec<f32>,
    pub shortlist_ns: u128,
    pub rerank_ns: u128,
}

struct Collector {
    armed: bool,
    started: Option<Instant>,
    trace: StageTrace,
}

static COLLECTOR: Mutex<Collector> = Mutex::new(Collector {
    armed: false,
    started: None,
    trace: StageTrace {
        planes: false,
        k: 0,
        n_allowed: 0,
        s_len: 0,
        mid_len: 0,
        t_len: 0,
        rescore_all_on_pool: false,
        shortlist: Vec::new(),
        shortlist_scores: Vec::new(),
        after_first: Vec::new(),
        after_first_scores: Vec::new(),
        after_mid: Vec::new(),
        after_mid_scores: Vec::new(),
        after_full: Vec::new(),
        after_full_scores: Vec::new(),
        rescore_input: Vec::new(),
        rescore_input_scores: Vec::new(),
        rescore_output: Vec::new(),
        rescore_scores: Vec::new(),
        compressed_topk: Vec::new(),
        compressed_topk_scores: Vec::new(),
        shortlist_ns: 0,
        rerank_ns: 0,
    },
});

fn with_collector(f: impl FnOnce(&mut Collector)) {
    if let Ok(mut guard) = COLLECTOR.lock() {
        f(&mut guard);
    }
}

/// Arm the collector for the next search on this process.
pub fn enable_stage_trace() {
    with_collector(|c| {
        c.armed = true;
        c.started = Some(Instant::now());
        c.trace = StageTrace::default();
    });
}

/// Take the last armed search's stage lists, if recording was enabled.
pub fn take_stage_trace() -> Option<StageTrace> {
    let mut out = None;
    with_collector(|c| {
        if c.armed {
            out = Some(c.trace.clone());
        }
        c.armed = false;
        c.started = None;
    });
    out
}

pub(crate) fn armed() -> bool {
    COLLECTOR.lock().map(|c| c.armed).unwrap_or(false)
}

pub(crate) fn begin_search(planes: bool, k: usize, n_allowed: usize) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.planes = planes;
        c.trace.k = k;
        c.trace.n_allowed = n_allowed;
        c.started = Some(Instant::now());
    });
}

pub(crate) fn record_widths(s_len: usize, mid_len: usize, t_len: usize) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.s_len = s_len;
        c.trace.mid_len = mid_len;
        c.trace.t_len = t_len;
    });
}

pub(crate) fn record_rescore_all_on_pool(enabled: bool) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.rescore_all_on_pool = enabled;
    });
}

pub(crate) fn record_shortlist(ids: &[usize], scores: &[f32], elapsed_ns: u128) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.shortlist = ids.to_vec();
        c.trace.shortlist_scores = scores.to_vec();
        c.trace.shortlist_ns = elapsed_ns;
    });
}

pub(crate) fn record_after_first(candidates: &[(usize, f32)]) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.after_first = ids_of(candidates);
        c.trace.after_first_scores = candidates.iter().map(|candidate| candidate.1).collect();
    });
}

pub(crate) fn record_after_mid(candidates: &[(usize, f32)]) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.after_mid = ids_of(candidates);
        c.trace.after_mid_scores = candidates.iter().map(|candidate| candidate.1).collect();
    });
}

pub(crate) fn record_after_full(candidates: &[(usize, f32)]) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.after_full = ids_of(candidates);
        c.trace.after_full_scores = candidates.iter().map(|candidate| candidate.1).collect();
    });
}

pub(crate) fn record_rescore_input(candidates: &[(usize, f32)]) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.rescore_input = ids_of(candidates);
        c.trace.rescore_input_scores = candidates.iter().map(|candidate| candidate.1).collect();
    });
}

pub(crate) fn record_rescore_output(candidates: &[(f32, i64)]) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.rescore_output = candidates.iter().map(|candidate| candidate.1 as usize).collect();
        c.trace.rescore_scores = candidates.iter().map(|candidate| candidate.0).collect();
    });
}

pub(crate) fn record_compressed_topk(scores: &[f32], ids: &[i64], elapsed_ns: u128) {
    if !armed() {
        return;
    }
    with_collector(|c| {
        c.trace.compressed_topk = ids.to_vec();
        c.trace.compressed_topk_scores = scores.to_vec();
        c.trace.rerank_ns = elapsed_ns;
    });
}

pub(crate) fn ids_of(cands: &[(usize, f32)]) -> Vec<usize> {
    cands.iter().map(|c| c.0).collect()
}
