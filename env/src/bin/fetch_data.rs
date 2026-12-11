//! Fetch and verify the coding tasks:   cargo run --release -p env --bin fetch_data
//!   1. fetch rows spread over each split from HF's dataset viewer API (JSON,
//!      only the rows we use, no parquet downloads)
//!   2. drop tests over MAX_TEST_BYTES, keep tasks with >= MIN_TESTS tests,
//!      cap them at MAX_TESTS
//!   3. verify: one of the task's reference solutions must pass every test.
//!      Drops broken tasks, tests our grader, and sets the task's time limit
//!      from the reference's runtime (tasks over MAX_TIME_LIMIT are dropped)
//!   4. hold out every EVAL_EVERY-th verified task as eval; write
//!      data/train.jsonl (train) and data/eval.jsonl
//! Step 3 runs the dataset's solutions with python (PYTHON=... to choose which).

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result};
use env::task::{parse_tests, run_test, short, Task, Verdict};
use serde_json::Value;

const DATASET: &str = "agentica-org/DeepCoder-Preview-Dataset";
/// the viewer API returns at most this many rows per request
const PAGE: usize = 100;
/// (config, rows to fetch); all "train" splits
const TRAIN: [(&str, usize); 2] = [("primeintellect", 2000), ("taco", 2000)];
/// every EVAL_EVERY-th verified task (by id) goes to eval, never trained on.
/// (codeforces/test can't be the eval: ~1 test per task there, too weak to grade)
const EVAL_EVERY: usize = 37;
const MIN_TESTS: usize = 5;
const MAX_TESTS: usize = 32;
/// a few tests carry MBs of input; dropping them keeps train.jsonl ~30 MB, not ~400
const MAX_TEST_BYTES: usize = 64 * 1024;
/// tasks whose reference needs longer than this per test make slow tool calls
const MAX_TIME_LIMIT: f64 = 10.0;
/// reference solutions tried per task before giving up on it
const REF_TRIES: usize = 3;
/// per-test limit while verifying; the task's own limit is set from the result
const VERIFY_LIMIT: Duration = Duration::from_secs(10);

/// One page of rows: (row index, columns), minus rows the API truncated (a
/// truncated test would grade wrongly), plus the split's total row count.
fn fetch(config: &str, split: &str, offset: usize) -> Result<(Vec<(usize, Value)>, usize)> {
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset={DATASET}&config={config}&split={split}&offset={offset}&length={PAGE}"
    );
    // network hiccups (connection reset, TLS init failed): retry with backoff;
    // an HTTP status (e.g. 422 for an unreadable row group) fails right away
    let mut attempt = 0;
    let resp = loop {
        match ureq::get(&url).call() {
            Err(ureq::Error::Transport(e)) if attempt < 5 => {
                attempt += 1;
                eprintln!("fetch offset {offset}: {e}; retry {attempt}/5");
                std::thread::sleep(Duration::from_secs(2 << attempt));
            }
            r => break r.with_context(|| url.clone())?,
        }
    };
    let body: Value = resp.into_json()?;
    let total = body["num_rows_total"].as_u64().context("no num_rows_total")? as usize;
    let rows = body["rows"]
        .as_array()
        .context("no rows")?
        .iter()
        .filter(|r| r["truncated_cells"].as_array().is_none_or(|t| t.is_empty()))
        .map(|r| (r["row_idx"].as_u64().unwrap_or(0) as usize, r["row"].clone()))
        .collect();
    Ok((rows, total))
}

/// ~n tasks spread evenly over the split (deterministic: reruns pick the same
/// ones), each with its reference solutions.
fn sample(config: &str, split: &str, n: usize, min_tests: usize) -> Result<Vec<(Task, Vec<String>)>> {
    // Some parquet row groups are too big for the viewer API (HTTP 422 "scan size
    // limit exceeded" for every row in them): skip those pages, and let the next
    // pass (shifted by one page) fill in until we have n tasks.
    let (_, total) = fetch(config, split, 0)?;
    let offsets: Vec<usize> = (0..total).step_by(PAGE).collect();
    let step = (offsets.len() / n.div_ceil(PAGE).max(1)).max(1);
    let order = (0..step).flat_map(|shift| offsets.iter().skip(shift).step_by(step).copied());
    let mut out = Vec::new();
    let (mut skipped, mut failed) = (0, 0);
    for offset in order {
        if out.len() >= n {
            break;
        }
        let Ok((rows, _)) = fetch(config, split, offset) else {
            failed += 1;
            continue;
        };
        for (idx, row) in rows {
            match to_task(config, idx, &row) {
                Ok((t, sols)) if t.tests.len() >= min_tests => out.push((t, sols)),
                _ => skipped += 1,
            }
        }
    }
    println!("{config}/{split}: {} tasks ({skipped} skipped: unparsable or < {min_tests} tests; {failed} pages unreadable by the API)", out.len());
    Ok(out)
}

fn to_task(source: &str, index: usize, row: &Value) -> Result<(Task, Vec<String>)> {
    let mut tests = parse_tests(row["tests"].as_str().context("no tests")?, None)?;
    tests.retain(|t| t.input.len() + t.expected.len() <= MAX_TEST_BYTES);
    tests.truncate(MAX_TESTS);
    let solutions = row["solutions"].as_array().into_iter().flatten().filter_map(Value::as_str).map(strip_fence).collect();
    let task = Task {
        id: format!("{source}/{index}"),
        source: source.to_string(),
        problem: row["problem"].as_str().context("no problem")?.to_string(),
        starter_code: row["starter_code"].as_str().filter(|s| !s.trim().is_empty()).map(str::to_string),
        tests,
        reference: None,
        time_limit: MAX_TIME_LIMIT, // set by verify()
    };
    Ok((task, solutions))
}

/// primeintellect wraps solutions in ```python fences
fn strip_fence(s: &str) -> String {
    let t = s.trim();
    let t = t.strip_prefix("```python").or_else(|| t.strip_prefix("```")).unwrap_or(t);
    t.strip_suffix("```").unwrap_or(t).trim().to_string()
}

/// The first reference solution that passes every test becomes the task's
/// reference; the time limit is 5x its slowest test (at least 2 s).
fn verify(mut task: Task, solutions: &[String], python: &str, file: &Path) -> Option<Task> {
    for sol in solutions.iter().take(REF_TRIES) {
        std::fs::write(file, sol).ok()?;
        let mut slowest: f64 = 0.0;
        let ok = task.tests.iter().all(|t| {
            let (v, secs) = run_test(python, file, t, VERIFY_LIMIT);
            slowest = slowest.max(secs);
            v == Verdict::Pass
        });
        if ok {
            task.reference = Some(sol.clone());
            task.time_limit = (5.0 * slowest).max(2.0);
            return (task.time_limit <= MAX_TIME_LIMIT).then_some(task);
        }
    }
    None
}

fn write_jsonl(path: &str, tasks: &[Task]) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for t in tasks {
        serde_json::to_writer(&mut w, t)?;
        w.write_all(b"\n")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let python = std::env::var("PYTHON").unwrap_or_else(|_| if cfg!(windows) { "python" } else { "python3" }.to_string());
    std::fs::create_dir_all("data/tmp")?;

    let mut candidates = Vec::new();
    for (config, n) in TRAIN {
        candidates.extend(sample(config, "train", n, MIN_TESTS)?);
    }

    // verify on all cores; each worker reuses one solution file
    let next = AtomicUsize::new(0);
    let kept = Mutex::new(Vec::new());
    // half the cores (WORKERS=n to override): all of them, each running an
    // unbounded Python solution, can freeze a laptop
    let workers = std::env::var("WORKERS").ok().and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1));
    std::thread::scope(|s| {
        for w in 0..workers {
            let (next, kept, candidates, python) = (&next, &kept, &candidates, &python);
            s.spawn(move || {
                let file = Path::new("data/tmp").join(format!("ref{w}.py"));
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((task, sols)) = candidates.get(i) else { break };
                    if let Some(t) = verify(task.clone(), sols, python, &file) {
                        kept.lock().unwrap().push(t);
                    }
                    if (i + 1) % 200 == 0 {
                        println!("verified {}/{}, kept {}", i + 1, candidates.len(), kept.lock().unwrap().len());
                    }
                }
            });
        }
    });
    let mut verified = kept.into_inner().unwrap();
    verified.sort_by(|a, b| a.id.cmp(&b.id));
    // the same problem appears under several rows (and in both sources): keep the
    // first, so eval can't share a problem with train
    let mut seen = std::collections::HashSet::new();
    verified.retain(|t| seen.insert(t.problem.clone()));
    println!("{} of {} candidates passed verification", verified.len(), candidates.len());
    let (eval, tasks): (Vec<_>, Vec<_>) = verified.into_iter().enumerate().partition(|(i, _)| i % EVAL_EVERY == 0);
    let strip = |v: Vec<(usize, Task)>| v.into_iter().map(|(_, t)| t).collect::<Vec<_>>();
    let (eval, tasks) = (strip(eval), strip(tasks));
    write_jsonl("data/train.jsonl", &tasks)?;
    write_jsonl("data/eval.jsonl", &eval)?;
    println!("data/train.jsonl: {} tasks, data/eval.jsonl: {} tasks", tasks.len(), eval.len());
    if let Some(t) = tasks.first() {
        println!("example: {} ({} tests, {:.1}s limit): {}", t.id, t.tests.len(), t.time_limit, short(&t.problem));
    }
    let _ = std::fs::remove_dir_all("data/tmp");
    Ok(())
}