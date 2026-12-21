//! Release-build timing for the current exact scan.
//!
//! Pass `--out` with a directory outside the source tree. This example does not
//! compare VectorForge with another database.

#[path = "../benchmarks/harness.rs"]
mod harness;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use harness::{
    Plan, SEED, csv_header, csv_row, run_trial, verify_hand_case, verify_synthetic_sample,
};
use vectorforge::Metric;

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut smoke = false;
    let mut matrix = false;
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke" => smoke = true,
            "--matrix" => matrix = true,
            "--out" => {
                out = Some(PathBuf::from(args.next().ok_or("--out needs a directory")?));
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if smoke == matrix {
        return Err("pass exactly one of --smoke or --matrix, and --out".to_string());
    }
    let out = out.ok_or("pass --out with a directory outside the source tree")?;
    fs::create_dir_all(&out).map_err(|error| error.to_string())?;

    verify_hand_case()?;
    verify_synthetic_sample()?;

    let jobs = if smoke { smoke_jobs() } else { matrix_jobs() };
    let mut lines = vec![csv_header().to_string()];
    let mut notes = Vec::new();
    for job in jobs {
        for run in 1..=job.runs {
            let trial = run_trial(job.name, run, job.plan)?;
            if trial.errors != 0 {
                return Err(format!(
                    "{} run {run} counted {} hit-count errors",
                    job.name, trial.errors
                ));
            }
            notes.push(format!(
                "{} run {run}: insert {} ns, search {} ns, p50 {} ns, payload {} bytes, errors {}",
                job.name,
                trial.insert_ns,
                trial.latencies_ns.iter().sum::<u128>(),
                harness::percentile(&trial.latencies_ns, 50)?,
                trial.payload_bytes,
                trial.errors
            ));
            lines.push(csv_row(&trial)?);
            println!("{}", notes.last().unwrap());
        }
    }
    let csv_path = out.join(if smoke { "smoke.csv" } else { "baseline.csv" });
    let note_path = out.join(if smoke { "smoke.md" } else { "baseline.md" });
    fs::write(&csv_path, lines.join("\n") + "\n").map_err(|error| error.to_string())?;
    let mut markdown = String::new();
    markdown.push_str("# Exact-scan baseline\n\n");
    markdown.push_str(&format!("Seed `{SEED:#x}`.\n\n"));
    markdown.push_str(&git_note());
    markdown.push_str("\n\n");
    for note in notes {
        markdown.push_str("- ");
        markdown.push_str(&note);
        markdown.push('\n');
    }
    markdown.push_str(
        "\nInsertion time includes validation, copying, identifier-map updates, and vector growth. It is a total, not a worst-case latency. Search time starts after warmup and excludes printing. p99 on a 100-query sample is the upper end of that sample, not a long-run tail.\n",
    );
    fs::write(&note_path, markdown).map_err(|error| error.to_string())?;
    println!("wrote {}", csv_path.display());
    Ok(())
}

struct Job {
    name: &'static str,
    plan: Plan,
    runs: usize,
}

fn smoke_jobs() -> Vec<Job> {
    vec![Job {
        name: "smoke",
        plan: Plan::new(200, 32, 10, 20, 5, Metric::Dot).expect("smoke plan"),
        runs: 1,
    }]
}

fn matrix_jobs() -> Vec<Job> {
    let dot = Metric::Dot;
    vec![
        job("anchor", 10_000, 128, 10, dot, 5),
        job("rows-1k", 1_000, 128, 10, dot, 1),
        job("rows-50k", 50_000, 128, 10, dot, 1),
        job("dim-32", 10_000, 32, 10, dot, 1),
        job("dim-384", 10_000, 384, 10, dot, 1),
        job("dim-768", 10_000, 768, 10, dot, 1),
        job("metric-cosine", 10_000, 128, 10, Metric::Cosine, 1),
        job(
            "metric-squared",
            10_000,
            128,
            10,
            Metric::SquaredEuclidean,
            1,
        ),
        job("k-1", 10_000, 128, 1, dot, 1),
        job("k-100", 10_000, 128, 100, dot, 1),
    ]
}

fn job(
    name: &'static str,
    rows: usize,
    dimension: usize,
    k: usize,
    metric: Metric,
    runs: usize,
) -> Job {
    Job {
        name,
        plan: Plan::new(rows, dimension, k, 100, 10, metric).expect("plan"),
        runs,
    }
}

fn git_note() -> String {
    let head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let status = Command::new("git")
        .args(["status", "--short"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    format!("HEAD `{head}`.\n\nWorking tree:\n\n```\n{status}\n```")
}
