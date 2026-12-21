//! Minimal accelerated-search example for the private alpha API.

use vectorforge::turbovec::{TurboVecConfig, TurboVecIndex};
use vectorforge::{Collection, Metric};

fn main() -> Result<(), String> {
    let mut collection = Collection::new(8, Metric::Dot).map_err(|error| format!("{error:?}"))?;
    collection
        .insert(101, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .map_err(|error| format!("{error:?}"))?;
    collection
        .insert(102, &[0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        .map_err(|error| format!("{error:?}"))?;

    let index = TurboVecIndex::build(&collection)
        .map_err(|error| format!("TurboVec build failed: {error}"))?;
    let query = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let result = index
        .search(&collection, &query, 2, TurboVecConfig::standard())
        .map_err(|error| format!("TurboVec search failed: {error}"))?;
    println!(
        "candidate_count={} complete={}",
        result.candidate_count, result.complete
    );
    for hit in result.hits {
        println!("id={} score={}", hit.id, hit.score);
    }
    Ok(())
}
