//! Query-level routing between the currently implemented search engines.
//!
//! A backend is selected once per query. Exact and HNSW continue to return
//! their own authoritative `Hit` values; this boundary does not rescore them.
//! A future approximate candidate source needs a separate candidate-to-hit
//! finalization path and will be added only with that implementation.

use crate::hnsw::HnswIndex;
use crate::{Collection, Error, Hit};

/// A borrowed search implementation. The HNSW index keeps its existing borrow
/// of an immutable collection; this enum owns neither object.
pub(crate) enum SearchBackend<'index, 'collection> {
    Exact(&'index Collection),
    Hnsw {
        index: &'index HnswIndex<'collection>,
        ef_search: u32,
    },
}

impl SearchBackend<'_, '_> {
    /// Route one query without dispatch or allocation inside the row-scoring loop.
    pub(crate) fn search(&self, query: &[f32], k: usize) -> Result<Vec<Hit>, Error> {
        match self {
            Self::Exact(collection) => collection.search_exact(query, k),
            Self::Hnsw { index, ef_search } => index
                .search_with_stats(query, k, *ef_search)
                .map(|(hits, _stats)| hits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SearchBackend;
    use crate::hnsw::{BuildParams, HnswIndex};
    use crate::{Collection, Error, Metric};

    #[test]
    fn exact_route_preserves_public_scores_and_tie_order() {
        let mut collection = Collection::new(2, Metric::Dot).expect("collection");
        collection.insert(9, &[1.0, 0.0]).expect("9");
        collection.insert(3, &[1.0, 0.0]).expect("3");
        collection.insert(5, &[0.0, 1.0]).expect("5");

        let public = collection.search(&[1.0, 0.0], 3).expect("public search");
        let routed = SearchBackend::Exact(&collection)
            .search(&[1.0, 0.0], 3)
            .expect("routed search");
        assert_eq!(
            public
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            routed
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            routed.iter().map(|hit| hit.id).collect::<Vec<_>>(),
            [3, 9, 5]
        );

        assert_eq!(
            SearchBackend::Exact(&collection).search(&[f32::NAN, 0.0], 0),
            Err(Error::EmptyK),
            "k validation remains before query validation"
        );
    }

    #[test]
    fn hnsw_route_preserves_the_borrowed_graph_result() {
        let mut collection = Collection::new(2, Metric::Dot).expect("collection");
        for (id, vector) in [
            (8, [1.0, 0.0]),
            (2, [0.9, 0.1]),
            (5, [0.0, 1.0]),
            (7, [-1.0, 0.0]),
        ] {
            collection.insert(id, &vector).expect("insert");
        }
        let index = HnswIndex::build(
            &collection,
            BuildParams::new(2, 2, 7, 4).expect("parameters"),
        )
        .expect("graph");
        let public = index
            .search_with_stats(&[1.0, 0.0], 2, 2)
            .expect("stats search")
            .0;
        let routed = SearchBackend::Hnsw {
            index: &index,
            ef_search: 2,
        }
        .search(&[1.0, 0.0], 2)
        .expect("routed search");
        assert_eq!(
            public
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
            routed
                .iter()
                .map(|hit| (hit.id, hit.score.to_bits()))
                .collect::<Vec<_>>()
        );
    }
}
