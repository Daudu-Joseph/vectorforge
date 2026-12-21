//! Research-only sign-plane shortlist helpers.
//!
//! Off unless the `research-shortlist` feature is enabled. Production
//! search does not call this module.

use crate::SearchResults;

/// Slot and score pairs from one shortlist query row.
///
/// Negative indices are dropped. Order is the order returned by
/// [`crate::TurboQuantIndex::try_shortlist_with_mask`]: score descending,
/// then slot ascending.
pub fn pairs(results: &SearchResults) -> Vec<(usize, f32)> {
    results
        .indices
        .iter()
        .zip(results.scores.iter())
        .filter_map(|(&id, &score)| (id >= 0).then_some((id as usize, score)))
        .collect()
}
