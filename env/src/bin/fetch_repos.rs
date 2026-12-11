//! Build the repo bug-fix tasks:   cargo run --release -p env --bin fetch_repos
//!   1. download each library at a pinned tag (GitHub tarball, 50 KB-9 MB) and
//!      keep its package and tests in data/repos/<name>/, plus a pytest.ini
//!   2. baseline: run the tests twice, the first time with per-test coverage.
//!      Tests that pass both times are usable; coverage says which of them
//!      run each line
//!   3. list one-spot mutations inside the package's functions (Python's ast)
//!   4. validate a sample: run the tests covering each mutation's line and the
//!      rest of their test files; keep it if 1..=MAX_FAILING fail (fail-to-pass;
//!      up to MAX_PASS_TO_PASS of the passing ones become pass-to-pass)
//!   5. combine pairs of kept bugs into harder two-bug tasks
//!   6. write data/repo_train.jsonl and data/repo_eval.jsonl, then grade two
//!      tasks per repo end to end (buggy -> not all pass, fixed -> all pass)
//! Needs a python with the test tools (PYTHON=..., default .venv):
//!   python -m venv .venv
//!   .venv/Scripts/python -m pip install pytest pytest-cov freezegun typeguard more_itertools wcwidth
//! Re-runs reuse the downloads in data/repos.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use env::episode::{local_fresh, Env, Limits};
use env::repo::{apply, copy_repo, is_test, pytest, repo_files, Edit, RepoTask, REPOS_DIR};
use env::task::run_process;
use env::tools::{python_env, scratch_dir, LocalSandbox};
use serde::Deserialize;
use serde_json::Value;

struct Repo {
    name: &'static str,
    /// codeload.github.com path of the tarball
    url: &'static str,
    /// package directories: kept, covered and mutated
    packages: &'static [&'static str],
    tests: &'static str,
    /// files removed after download
    drop: &'static [&'static str],
    /// files written after download (versions a build step would generate)
    stubs: &'static [(&'static str, &'static str)],
    /// held out: all its tasks go to eval
    eval: bool,
}

const REPOS: &[Repo] = &[
    Repo { name: "more-itertools", url: "more-itertools/more-itertools/tar.gz/refs/tags/v10.5.0", packages: &["more_itertools"], tests: "tests", drop: &[], stubs: &[], eval: false },
    Repo { name: "toolz", url: "pytoolz/toolz/tar.gz/refs/tags/1.0.0", packages: &["toolz", "tlz"], tests: "toolz/tests", drop: &[], stubs: &[], eval: false },
    // its conftest.py uses a hook signature pytest 9 rejects
    Repo { name: "boltons", url: "mahmoud/boltons/tar.gz/refs/tags/25.0.0", packages: &["boltons"], tests: "tests", drop: &["tests/conftest.py"], stubs: &[], eval: false },
    Repo { name: "sortedcontainers", url: "grantjenks/python-sortedcontainers/tar.gz/refs/tags/v2.4.0", packages: &["sortedcontainers"], tests: "tests", drop: &[], stubs: &[], eval: false },
    Repo { name: "tabulate", url: "astanin/python-tabulate/tar.gz/refs/tags/v0.9.0", packages: &["tabulate"], tests: "test", drop: &[], stubs: &[], eval: false },
    Repo {
        name: "humanize",
        url: "python-humanize/humanize/tar.gz/refs/tags/4.11.0",
        packages: &["src/humanize"],
        tests: "tests",
        drop: &[],
        stubs: &[("src/humanize/_version.py", "__version__ = version = \"4.11.0\"\n")],
        eval: false,
    },
    Repo { name: "inflect", url: "jaraco/inflect/tar.gz/refs/tags/v7.4.0", packages: &["inflect"], tests: "tests", drop: &[], stubs: &[], eval: true },
];

/// mutations validated per repo (held-out repo: EVAL_CANDIDATES)
const CANDIDATES: usize = 800;
const EVAL_CANDIDATES: usize = 300;
/// spread candidates over the code: at most this many per function
const CANDIDATES_PER_FUNC: usize = 4;
/// and at most this share (in %) of one mutation kind (deletes dominate otherwise)
const MAX_OP_SHARE: usize = 30;
/// bugs kept per function
const KEEP_PER_FUNC: usize = 3;
/// tests run per mutation
const MAX_COVERING: usize = 300;
/// more failing tests than this: too blunt a bug (breaks the whole module)
const MAX_FAILING: usize = 20;
const MAX_PASS_TO_PASS: usize = 20;
/// one two-bug task per this many single-bug tasks
const PAIR_EVERY: usize = 4;
/// every EVAL_EVERY-th task of a training repo goes to eval
const EVAL_EVERY: usize = 37;
const SUITE_LIMIT: Duration = Duration::from_secs(600);
const MUTANT_LIMIT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Deserialize)]
struct Site {
    #[serde(default)]
    file: String,
    start: usize,
    end: usize,
    new: String,
    op: String,
    func: String,
    line: usize,
}

impl Site {
    fn edit(&self) -> Edit {
        Edit { file: self.file.clone(), start: self.start, end: self.end, new: self.new.clone() }
    }
    fn key(&self) -> u64 {
        hash(&(&self.file, self.start, &self.new))
    }
}

/// a validated bug: one or more sites and what they break
struct Bug {
    sites: Vec<Site>,
    covering: Vec<String>,
    fail_to_pass: Vec<String>,
    pass_to_pass: Vec<String>,
    /// (test, error) for the first failing tests, for the problem statement
    errors: Vec<(String, String)>,
    secs: f64,
}

fn main() -> Result<()> {
    let python = match std::env::var("PYTHON") {
        Ok(p) => p,
        Err(_) => {
            let venv = if cfg!(windows) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" };
            // absolute: pytest runs inside each repo directory
            std::env::current_dir()?.join(venv).to_string_lossy().into_owned()
        }
    };
    let workers = std::env::var("WORKERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1));
    std::fs::create_dir_all(REPOS_DIR)?;

    let (mut train, mut eval) = (Vec::new(), Vec::new());
    for repo in REPOS {
        let dir = Path::new(REPOS_DIR).join(repo.name);
        if !dir.exists() {
            download(repo, &dir)?;
        }
        let (covering, stable) = baseline(repo, &dir, &python)?;
        let sites = mutation_sites(repo, &dir, &python, &covering)?;
        let n = if repo.eval { EVAL_CANDIDATES } else { CANDIDATES };
        // run the covering tests plus the rest of their test files: the ones
        // that still pass guard against "fixes" that break other code
        let candidates: Vec<(Vec<Site>, Vec<String>)> =
            sample(sites, n).into_iter().map(|(s, c)| (vec![s], with_test_files(&c, &stable))).collect();
        let tried = candidates.len();
        let singles = keep_spread(validate_all(&dir, &python, candidates, MAX_FAILING, workers));
        let pairs = pair_up(&singles);
        let n_pairs = singles.len() / PAIR_EVERY;
        let mut pairs = validate_all(&dir, &python, pairs, 2 * MAX_FAILING, workers);
        pairs.truncate(n_pairs);
        println!("{}: {tried} mutations tried, {} single-bug + {} two-bug tasks", repo.name, singles.len(), pairs.len());

        let tasks: Vec<RepoTask> = singles.into_iter().chain(pairs).enumerate().map(|(i, b)| to_task(repo, i, b)).collect();
        for t in tasks.iter().take(2) {
            check(t, &python)?;
        }
        for (i, t) in tasks.into_iter().enumerate() {
            if repo.eval || i % EVAL_EVERY == 0 {
                eval.push(t);
            } else {
                train.push(t);
            }
        }
    }
    write_jsonl("data/repo_train.jsonl", &train)?;
    write_jsonl("data/repo_eval.jsonl", &eval)?;
    println!("data/repo_train.jsonl: {} tasks, data/repo_eval.jsonl: {} tasks", train.len(), eval.len());
    Ok(())
}

/// Download the tarball and keep the packages, the tests, README and a root
/// conftest.py; then add the stubs and a pytest.ini (so `python -m pytest`
/// works in the sandbox without installing the package).
fn download(repo: &Repo, dir: &Path) -> Result<()> {
    let url = format!("https://codeload.github.com/{}", repo.url);
    let resp = ureq::get(&url).call().with_context(|| url.clone())?;
    let part = dir.with_extension("part");
    let _ = std::fs::remove_dir_all(&part);
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(resp.into_reader()));
    for entry in archive.entries()? {
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue; // directories are created below; symlinks skipped (Windows can't make them)
        }
        let path: PathBuf = entry.path()?.components().skip(1).collect(); // drop "<repo>-<tag>/"
        let rel = path.to_string_lossy().replace('\\', "/");
        let under = |p: &str| rel.starts_with(&format!("{p}/"));
        let keep = repo.packages.iter().any(|p| under(p)) || under(repo.tests) || (!rel.contains('/') && (rel.starts_with("README") || rel == "conftest.py"));
        if !keep || repo.drop.contains(&rel.as_str()) {
            continue;
        }
        let dst = part.join(&path);
        std::fs::create_dir_all(dst.parent().unwrap())?;
        entry.unpack(&dst)?;
    }
    for (file, text) in repo.stubs {
        std::fs::write(part.join(file), text)?;
    }
    let pythonpath = if repo.packages[0].starts_with("src/") { "src" } else { "." };
    let ini = format!("[pytest]\npythonpath = {pythonpath}\ntestpaths = {}\naddopts = -p no:cacheprovider\n", repo.tests);
    std::fs::write(part.join("pytest.ini"), ini)?;
    std::fs::rename(&part, dir)?;
    Ok(())
}

/// Run the suite twice (the first time with per-test coverage). Returns
/// (file, line) -> the tests that pass both times and run that line, and all
/// tests that pass both times.
fn baseline(repo: &Repo, dir: &Path, python: &str) -> Result<(HashMap<(String, usize), Vec<String>>, Vec<String>)> {
    let tmp = scratch_dir("coverage")?;
    let (rc, json) = (tmp.join("coveragerc"), tmp.join("coverage.json"));
    std::fs::write(&rc, "[json]\nshow_contexts = True\n")?;
    let mut extra: Vec<String> = ["-p", "pytest_cov.plugin", "--cov-context=test"].map(String::from).to_vec();
    extra.push(format!("--cov-config={}", rc.display()));
    extra.push(format!("--cov-report=json:{}", json.display()));
    extra.extend(repo.packages.iter().map(|p| format!("--cov={p}")));
    let first = pytest(python, dir, &[], SUITE_LIMIT, &extra)?;
    let second = pytest(python, dir, &[], SUITE_LIMIT, &[])?;
    let (Some(a), Some(b)) = (first.results, second.results) else {
        bail!("{}: the test suite did not finish (is pytest-cov installed in {python}?)", repo.name);
    };
    let passed = |r: &HashMap<String, env::repo::Outcome>, t: &str| r.get(t).is_some_and(|o| o.outcome == "passed");
    let stable: HashSet<&String> = a.keys().filter(|t| passed(&a, t) && passed(&b, t)).collect();

    let cov: Value = serde_json::from_str(&std::fs::read_to_string(&json)?)?;
    let mut covering = HashMap::new();
    for (file, data) in cov["files"].as_object().context("coverage json has no files")? {
        let file = file.replace('\\', "/");
        for (line, contexts) in data["contexts"].as_object().into_iter().flatten() {
            // contexts are "<node id>|run" (or |setup, |teardown)
            let tests: BTreeSet<String> = contexts
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|c| c.as_str()?.split('|').next())
                .filter(|t| stable.contains(&t.to_string()))
                .map(String::from)
                .collect();
            if !tests.is_empty() {
                covering.insert((file.clone(), line.parse()?), tests.into_iter().collect());
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
    println!("{}: {} of {} tests pass reliably ({:.0}s per run)", repo.name, stable.len(), a.len(), second.secs);
    let mut stable: Vec<String> = stable.into_iter().cloned().collect();
    stable.sort();
    Ok((covering, stable))
}

/// `tests` plus every stable test in the same test files.
fn with_test_files(tests: &[String], stable: &[String]) -> Vec<String> {
    let file = |t: &str| t.split("::").next().unwrap_or(t).to_string();
    let files: HashSet<String> = tests.iter().map(|t| file(t)).collect();
    let all: BTreeSet<String> = tests.iter().cloned().chain(stable.iter().filter(|t| files.contains(&file(t))).cloned()).collect();
    all.into_iter().collect()
}

/// Every mutation site in the package whose line some stable test runs,
/// with those tests.
fn mutation_sites(repo: &Repo, dir: &Path, python: &str, covering: &HashMap<(String, usize), Vec<String>>) -> Result<Vec<(Site, Vec<String>)>> {
    let mut out = Vec::new();
    for f in repo_files(dir)? {
        let in_package = repo.packages.iter().any(|p| f.starts_with(&format!("{p}/")));
        if !in_package || !f.ends_with(".py") || is_test(&f) || f.ends_with("_version.py") {
            continue;
        }
        let mut cmd = Command::new(python);
        cmd.arg("-I").arg("-c").arg(MUTATE).arg(dir.join(&f));
        python_env(&mut cmd);
        let o = run_process(cmd, "", Duration::from_secs(120))?;
        for line in o.stdout.lines() {
            let mut s: Site = serde_json::from_str(line)?;
            s.file = f.clone();
            if let Some(tests) = covering.get(&(f.clone(), s.line)) {
                out.push((s, tests.clone()));
            }
        }
    }
    Ok(out)
}

/// Up to n sites in a fixed pseudo-random order, spread over functions and
/// mutation kinds.
fn sample(mut sites: Vec<(Site, Vec<String>)>, n: usize) -> Vec<(Site, Vec<String>)> {
    sites.sort_by_key(|(s, _)| s.key());
    let (mut per_func, mut per_op) = (HashMap::new(), HashMap::new());
    let op_cap = (n * MAX_OP_SHARE / 100).max(1);
    let mut out = Vec::new();
    for (s, tests) in sites {
        let f = per_func.entry((s.file.clone(), s.func.clone())).or_insert(0);
        let o = per_op.entry(s.op.clone()).or_insert(0);
        if *f < CANDIDATES_PER_FUNC && *o < op_cap {
            *f += 1;
            *o += 1;
            out.push((s, tests));
            if out.len() == n {
                break;
            }
        }
    }
    out
}

/// Validate candidates on `workers` threads, each with its own copy of the repo.
fn validate_all(dir: &Path, python: &str, candidates: Vec<(Vec<Site>, Vec<String>)>, max_failing: usize, workers: usize) -> Vec<Bug> {
    let next = AtomicUsize::new(0);
    let kept = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| -> Result<()> {
                let work = scratch_dir("mutants")?;
                copy_repo(dir, &work)?;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some((sites, covering)) = candidates.get(i) else { break };
                    if let Some(bug) = validate(&work, python, sites, covering, max_failing)? {
                        kept.lock().unwrap().push((i, bug));
                    }
                    if (i + 1) % 100 == 0 {
                        println!("  validated {}/{}, kept {}", i + 1, candidates.len(), kept.lock().unwrap().len());
                    }
                }
                let _ = std::fs::remove_dir_all(&work);
                Ok(())
            });
        }
    });
    let mut kept = kept.into_inner().unwrap();
    kept.sort_by_key(|(i, _)| *i);
    kept.into_iter().map(|(_, b)| b).collect()
}

/// Apply the sites in `work`, run the tests, restore the files.
fn validate(work: &Path, python: &str, sites: &[Site], tests: &[String], max_failing: usize) -> Result<Option<Bug>> {
    let files: BTreeSet<&str> = sites.iter().map(|s| s.file.as_str()).collect();
    let mut originals = Vec::new();
    for f in files {
        let path = work.join(f);
        let clean = std::fs::read(&path)?;
        let edits: Vec<Edit> = sites.iter().filter(|s| s.file == f).map(Site::edit).collect();
        std::fs::write(&path, apply(&clean, &edits.iter().collect::<Vec<_>>()))?;
        originals.push((path, clean));
    }
    let covering = tests;
    let mut tests = tests.to_vec();
    tests.sort_by_key(|t| hash(t));
    tests.truncate(MAX_COVERING);
    tests.sort();
    let run = pytest(python, work, &tests, MUTANT_LIMIT, &[]);
    for (path, clean) in originals {
        std::fs::write(path, clean)?;
    }
    let run = run?;
    // timed out (e.g. an infinite loop) or a test file failed to import
    let Some(r) = run.results else { return Ok(None) };
    if r.values().any(|o| o.outcome == "error") || tests.iter().any(|t| !r.contains_key(t)) {
        return Ok(None);
    }
    let fail_to_pass: Vec<String> = tests.iter().filter(|t| r[*t].outcome == "failed").cloned().collect();
    if fail_to_pass.is_empty() || fail_to_pass.len() > max_failing {
        return Ok(None);
    }
    let mut pass_to_pass: Vec<String> = tests.iter().filter(|t| r[*t].outcome == "passed").cloned().collect();
    pass_to_pass.sort_by_key(|t| hash(t)); // a spread over the files, not their first tests
    pass_to_pass.truncate(MAX_PASS_TO_PASS);
    pass_to_pass.sort();
    let errors = fail_to_pass.iter().take(2).map(|t| (t.clone(), r[t].error.clone())).collect();
    Ok(Some(Bug { sites: sites.to_vec(), covering: covering.to_vec(), fail_to_pass, pass_to_pass, errors, secs: run.secs }))
}

/// At most KEEP_PER_FUNC bugs per function.
fn keep_spread(bugs: Vec<Bug>) -> Vec<Bug> {
    let mut per_func: HashMap<(String, String), usize> = HashMap::new();
    bugs.into_iter()
        .filter(|b| {
            let n = per_func.entry((b.sites[0].file.clone(), b.sites[0].func.clone())).or_insert(0);
            *n += 1;
            *n <= KEEP_PER_FUNC
        })
        .collect()
}

/// Two-bug candidates: each bug paired with the one half the list away, if
/// they are in different functions. Twice as many as needed (some fail).
fn pair_up(singles: &[Bug]) -> Vec<(Vec<Site>, Vec<String>)> {
    let n = singles.len();
    let mut out = Vec::new();
    for i in 0..n {
        if out.len() == 2 * (n / PAIR_EVERY) {
            break;
        }
        let (a, b) = (&singles[i].sites[0], &singles[(i + n / 2) % n].sites[0]);
        let overlap = a.file == b.file && a.start < b.end && b.start < a.end;
        if a.func == b.func || overlap {
            continue;
        }
        let covering: BTreeSet<String> = singles[i].covering.iter().chain(&singles[(i + n / 2) % n].covering).cloned().collect();
        out.push((vec![a.clone(), b.clone()], covering.into_iter().collect()));
    }
    out
}

fn to_task(repo: &Repo, i: usize, bug: Bug) -> RepoTask {
    RepoTask {
        id: format!("{}/{i}", repo.name),
        repo: repo.name.to_string(),
        edits: bug.sites.iter().map(Site::edit).collect(),
        problem: problem(&bug),
        time_limit: (5.0 * bug.secs).clamp(30.0, 120.0),
        bugs: bug.sites.iter().map(|s| format!("{}:{} {} ({})", s.file, s.line, s.func, s.op)).collect(),
        fail_to_pass: bug.fail_to_pass,
        pass_to_pass: bug.pass_to_pass,
    }
}

/// The user message: like a bug report from CI.
fn problem(bug: &Bug) -> String {
    let (what, it) = if bug.sites.len() > 1 { ("bugs", "them") } else { ("a bug", "it") };
    let mut s = format!(
        "Some tests in this repository fail because of {what} in the library code. Find and fix {it} in the source code; do not change the tests.\n\nFailing tests:\n"
    );
    for t in bug.fail_to_pass.iter().take(5) {
        s += &format!("- {t}\n");
    }
    if bug.fail_to_pass.len() > 5 {
        s += &format!("- ... and {} more\n", bug.fail_to_pass.len() - 5);
    }
    s += "\nRun a test with `python -m pytest <test id>`.\n";
    for (t, err) in &bug.errors {
        s += &format!("\n{t} fails with:\n```\n{err}\n```\n");
    }
    s
}

/// End to end through the Env: the buggy repo must fail grading, and the
/// repo with the clean files written back (the reference fix) must pass.
fn check(task: &RepoTask, python: &str) -> Result<()> {
    let limits = Limits::repo();
    let mut sb = LocalSandbox::new(python)?;
    task.setup(&mut sb, &limits)?;
    let g = task.grade(&sb, &mut local_fresh(task, python)?, &limits)?;
    let (buggy, total) = (g.tests_passed, g.tests_total);
    for (f, _) in task.buggy_files()? {
        env::tools::Sandbox::write(&mut sb, &f, &std::fs::read(task.base().join(&f))?)?;
    }
    let fixed = task.grade(&sb, &mut local_fresh(task, python)?, &limits)?.tests_passed;
    let ok = buggy < total && fixed == total;
    println!("  check {}: buggy {buggy}/{total}, fixed {fixed}/{total} {}", task.id, if ok { "ok" } else { "FAILED" });
    if !ok {
        bail!("grading check failed for {}", task.id);
    }
    Ok(())
}

fn hash<T: Hash>(t: &T) -> u64 {
    let mut h = DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

fn write_jsonl(path: &str, tasks: &[RepoTask]) -> Result<()> {
    let mut out = String::new();
    for t in tasks {
        out += &serde_json::to_string(t)?;
        out.push('\n');
    }
    Ok(std::fs::write(path, out)?)
}

/// Lists one-spot mutations of a Python file:  python -c MUTATE <file>
/// One JSON object per line: {start, end, new, op, func, line}. start/end are
/// byte offsets; bytes[start:end] -> new gives the mutant. Only code inside
/// functions; line is the statement's first line (what coverage reports);
/// every mutant compiles.
const MUTATE: &str = r##"
import ast, json, re, sys

CMP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"),
       ast.Eq: ("==", "!="), ast.NotEq: ("!=", "=="), ast.Is: ("is", "is not"), ast.IsNot: ("is not", "is"),
       ast.In: ("in", "not in"), ast.NotIn: ("not in", "in")}
BIN = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.BitAnd: ("&", "|"), ast.BitOr: ("|", "&"),
       ast.LShift: ("<<", ">>"), ast.RShift: (">>", "<<"), ast.FloorDiv: ("//", "*")}
BOOL = {ast.And: ("and", "or"), ast.Or: ("or", "and")}
DELETABLE = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)

path = sys.argv[1]
src = open(path, "rb").read()
starts = [0]
for line in src.splitlines(keepends=True):
    starts.append(starts[-1] + len(line))
sites = []


def span(n):
    return starts[n.lineno - 1] + n.col_offset, starts[n.end_lineno - 1] + n.end_col_offset


def text(n):
    a, b = span(n)
    return src[a:b].decode()


def site(a, b, new, op, func, line):
    sites.append({"start": a, "end": b, "new": new, "op": op, "func": func, "line": line})


def token(left, right, tok, new, op, func, line):
    # the operator sits in the gap between its operands
    a, b = span(left)[1], span(right)[0]
    gap = src[a:b].decode()
    pattern = r"\s+".join(re.escape(w) for w in tok.split())
    m = re.search(r"(?<![\w<>=!])" + pattern + r"(?![\w<>=])", gap)
    if m:
        site(a + len(gap[:m.start()].encode()), a + len(gap[:m.end()].encode()), new, op, func, line)


def own_exprs(stmt):
    # expressions of a statement, not of the statements nested in it
    stack = [c for c in ast.iter_child_nodes(stmt) if not isinstance(c, (ast.stmt, ast.excepthandler, ast.match_case))]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(ast.iter_child_nodes(n))


def mutate_function(fn, func):
    bodies = [fn.body]
    while bodies:
        body = bodies.pop()
        for s in body:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            line = s.lineno
            for field in ("body", "orelse", "finalbody"):
                if isinstance(getattr(s, field, None), list):
                    bodies.append(getattr(s, field))
            for h in getattr(s, "handlers", []) + getattr(s, "cases", []):
                bodies.append(h.body)
            # delete a simple statement that has its lines to itself
            if isinstance(s, DELETABLE) and len(body) > 1 and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)):
                a, b = span(s)
                ls, le = starts[s.lineno - 1], starts[s.end_lineno]
                after = src[b:le].strip()
                if not src[ls:a].strip() and (not after or after.startswith(b"#")):
                    site(ls, le, "", "delete", func, line)
            if isinstance(s, ast.If):
                site(*span(s.test), "not (" + text(s.test) + ")", "negate_if", func, line)
            if isinstance(s, ast.AugAssign) and type(s.op) in BIN:
                tok, new = BIN[type(s.op)]
                token(s.target, s.value, tok + "=", new + "=", "aug_op", func, line)
            for n in own_exprs(s):
                if isinstance(n, ast.Compare):
                    for i, o in enumerate(n.ops):
                        if type(o) in CMP:
                            left = n.left if i == 0 else n.comparators[i - 1]
                            token(left, n.comparators[i], *CMP[type(o)], "compare", func, line)
                elif isinstance(n, ast.BinOp) and type(n.op) in BIN:
                    token(n.left, n.right, *BIN[type(n.op)], "binop", func, line)
                elif isinstance(n, ast.BoolOp):
                    token(n.values[0], n.values[1], *BOOL[type(n.op)], "boolop", func, line)
                elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
                    site(*span(n), text(n.operand), "drop_not", func, line)
                elif isinstance(n, ast.Constant) and type(n.value) is int and text(n).isdigit():
                    site(*span(n), str(n.value + 1), "constant", func, line)
                    if n.value > 0:
                        site(*span(n), str(n.value - 1), "constant", func, line)
                elif isinstance(n, ast.Call) and len(n.args) >= 2 and not any(isinstance(x, ast.Starred) for x in n.args[:2]):
                    x, y = n.args[0], n.args[1]
                    if text(x) != text(y):
                        middle = src[span(x)[1]:span(y)[0]].decode()
                        site(span(x)[0], span(y)[1], text(y) + middle + text(x), "swap_args", func, line)


def visit(node, qual):
    for c in ast.iter_child_nodes(node):
        if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            q = qual + [c.name]
            if not isinstance(c, ast.ClassDef):
                mutate_function(c, ".".join(q))
            visit(c, q)
        elif isinstance(c, ast.stmt):
            visit(c, qual)


visit(ast.parse(src), [])
seen = set()
for s in sites:
    key = (s["start"], s["end"], s["new"])
    if key in seen:
        continue
    seen.add(key)
    try:
        compile(src[:s["start"]] + s["new"].encode() + src[s["end"]:], path, "exec")
    except (SyntaxError, ValueError):
        continue
    print(json.dumps(s))
"##;