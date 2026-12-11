//! Repo bug-fix tasks: a real Python library with a bug injected. The model
//! gets the failing tests and must fix the library so they pass again.
//!
//! data/repos/<repo>/ holds each library's clean package, tests and a
//! pytest.ini (written by fetch_repos). A task is that tree plus a few byte
//! edits to it: the bug.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::episode::{Env, Grade, Limits};
use crate::task::run_process;
use crate::tools::{python_env, scratch_dir, Sandbox};

pub const REPOS_DIR: &str = "data/repos";

/// Replace bytes start..end of `file` with `new`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edit {
    pub file: String,
    pub start: usize,
    pub end: usize,
    pub new: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoTask {
    /// "<repo>/<n>"
    pub id: String,
    pub repo: String,
    /// the bug(s); undoing them is the reference fix
    pub edits: Vec<Edit>,
    /// the user message: failing tests and their errors
    pub problem: String,
    /// pytest node ids the bug breaks: must pass after the fix
    pub fail_to_pass: Vec<String>,
    /// node ids that pass with and without the bug: must keep passing
    pub pass_to_pass: Vec<String>,
    /// seconds for the grading run
    pub time_limit: f64,
    /// "file:line function (mutation)" per bug, for analysis; never shown to the model
    pub bugs: Vec<String>,
}

impl RepoTask {
    pub fn base(&self) -> PathBuf {
        Path::new(REPOS_DIR).join(&self.repo)
    }

    /// (path, buggy content) of every file the bug edits
    pub fn buggy_files(&self) -> Result<Vec<(String, Vec<u8>)>> {
        let mut files: Vec<&str> = self.edits.iter().map(|e| e.file.as_str()).collect();
        files.sort();
        files.dedup();
        files
            .into_iter()
            .map(|f| {
                let clean = std::fs::read(self.base().join(f)).with_context(|| format!("read {f}"))?;
                let edits: Vec<&Edit> = self.edits.iter().filter(|e| e.file == f).collect();
                Ok((f.to_string(), apply(&clean, &edits)))
            })
            .collect()
    }
}

impl Env for RepoTask {
    fn id(&self) -> &str {
        &self.id
    }

    /// The failing tests and their errors, plus the repository's library
    /// files, so the model knows where the code is instead of guessing paths.
    fn prompt(&self) -> String {
        let files: Vec<String> = repo_files(&self.base())
            .unwrap_or_default()
            .into_iter()
            .filter(|f| f.ends_with(".py") && !is_test(f))
            .collect();
        // Test ids can hold spaces and brackets ("test_x[1.0 RB]"): unquoted,
        // the shell splits them and the test never runs. Models copy a ready
        // command far more reliably than they follow a quoting rule, so the
        // prompt gives the exact command for the failing tests.
        let quoted: Vec<String> = self.fail_to_pass.iter().map(|t| format!("'{}'", t.replace('\'', r"'\''"))).collect();
        let problem = self.problem.trim_end().replace(
            "Run a test with `python -m pytest <test id>`.",
            &format!(
                "Run the failing tests with exactly this command (the quotes matter: test ids can contain spaces and brackets):\n```\npython -m pytest -q {}\n```",
                quoted.join(" ")
            ),
        );
        // The grader also runs tests that pass now and must keep passing
        // (pass_to_pass). Without being told, a model "fixes" the failing
        // tests by breaking others -- which forfeits all credit. So: the whole
        // test files those tests live in, as one ready command.
        let mut test_files: Vec<&str> =
            self.fail_to_pass.iter().chain(&self.pass_to_pass).map(|t| t.split("::").next().unwrap_or(t)).collect();
        test_files.sort();
        test_files.dedup();
        format!(
            "{problem}\n\nYour fix must not break anything that works now: other tests are graded too. Before you \
             submit, run the whole test files involved; everything in them must pass:\n```\npython -m pytest -q {}\n```\n\n\
             Library source files (the bug is in one of them):\n{}\n",
            test_files.join(" "),
            files.join("\n")
        )
    }

    /// the whole repo, with the bug in it
        fn template_key(&self) -> String {
        format!("repo/{}", self.repo)
    }

    /// the clean repo
    fn template_files(&self) -> Result<Vec<(String, Vec<u8>)>> {
        let base = self.base();
        repo_files(&base)?
            .into_iter()
            .map(|f| {
                let data = std::fs::read(base.join(&f)).with_context(|| format!("read {f}"))?;
                Ok((f, data))
            })
            .collect()
    }

    /// the files the bug changes, with the bug in them
    fn overlay(&self, _limits: &Limits) -> Result<Vec<(String, Vec<u8>)>> {
        self.buggy_files()
    }

    /// The model's library code (every non-test .py file) goes into a fresh
    /// clean repo, so edits to tests, conftest.py or pytest.ini change nothing.
    /// A file the model deleted becomes empty, which breaks its imports just as
    /// deleting it would. Then the fail-to-pass and pass-to-pass tests run.
    ///
    /// Reward: 1 if every test passes. Otherwise partial credit, but only if
    /// every pass-to-pass test still passes (nothing that worked was broken):
    /// 0.5 x the fraction of fail-to-pass tests fixed. A fix that breaks other
    /// code earns nothing, so breaking things is never a way to reward.
    fn grade(&self, work: &dyn Sandbox, fresh: &mut dyn Sandbox, _limits: &Limits) -> Result<Grade> {
        for f in repo_files(&self.base())?.into_iter().filter(|f| f.ends_with(".py") && !is_test(f)) {
            fresh.write(&f, work.read(&f).unwrap_or_default().as_bytes())?;
        }
        let tests: Vec<String> = self.fail_to_pass.iter().chain(&self.pass_to_pass).cloned().collect();
        let spec = serde_json::json!({"kind": "repo", "tests": tests, "time_limit": self.time_limit + 10.0});
        let results = crate::grade::run(fresh, &spec, Duration::from_secs_f64(self.time_limit + 30.0))?;
        let ok = |t: &String| results.get(t).is_some_and(|o| o == "passed");
        let fixed = self.fail_to_pass.iter().filter(|t| ok(t)).count();
        let kept = self.pass_to_pass.iter().filter(|t| ok(t)).count();
        let (passed, total) = (fixed + kept, tests.len());
        let reward = if passed == total {
            1.0
        } else if kept == self.pass_to_pass.len() && !self.fail_to_pass.is_empty() {
            0.5 * fixed as f64 / self.fail_to_pass.len() as f64
        } else {
            0.0
        };
        Ok(Grade { tests_passed: passed, tests_total: total, reward })
    }
}

/// `base` with `edits` applied (byte offsets into `base`; edits don't overlap).
pub fn apply(base: &[u8], edits: &[&Edit]) -> Vec<u8> {
    let mut edits = edits.to_vec();
    edits.sort_by_key(|e| std::cmp::Reverse(e.start));
    let mut out = base.to_vec();
    for e in edits {
        out.splice(e.start..e.end, e.new.bytes());
    }
    out
}

/// Test code (tests/ or test/ directories, test_*.py, conftest.py): never
/// mutated, and the model's edits to it are not graded.
pub fn is_test(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    path.split('/').any(|c| c == "tests" || c == "test") || name.starts_with("test_") || name == "conftest.py"
}

/// Every file under `root`, as sorted relative paths with '/'.
pub fn repo_files(root: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
            let p = entry?.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p.strip_prefix(root)?.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out.sort();
    Ok(out)
}

pub fn copy_repo(from: &Path, to: &Path) -> Result<()> {
    for f in repo_files(from)? {
        let dst = to.join(&f);
        if let Some(d) = dst.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::copy(from.join(&f), &dst)?;
    }
    Ok(())
}

/// One test's result, from the lotus_report plugin.
#[derive(Debug, Clone, Deserialize)]
pub struct Outcome {
    /// passed, failed, skipped, or error (could not be collected)
    pub outcome: String,
    /// for failures: the test's own frames and the error message
    pub error: String,
}

pub struct PytestRun {
    /// node id -> outcome; None if pytest timed out or died before reporting
    pub results: Option<HashMap<String, Outcome>>,
    pub secs: f64,
}

/// Run pytest in `dir` on `tests` (node ids; empty = the whole suite) with a
/// time limit. `extra`: more pytest arguments.
pub fn pytest(python: &str, dir: &Path, tests: &[String], limit: Duration, extra: &[String]) -> Result<PytestRun> {
    let tmp = scratch_dir("pytest")?;
    let report = tmp.join("report.json");
    let mut cmd = Command::new(python);
    cmd.args(["-m", "pytest", "-q", "--tb=short", "-p", "lotus_report"]).args(extra).current_dir(dir);
    if !tests.is_empty() {
        // node ids go in an args file: thousands of them overflow a command line
        let args = tmp.join("args.txt");
        std::fs::write(&args, tests.join("\n"))?;
        cmd.arg(format!("@{}", args.display()));
    }
    python_env(&mut cmd);
    cmd.env("PYTHONPATH", plugin_dir()?).env("LOTUS_REPORT", &report).env("LOTUS_TIMEOUT", limit.as_secs_f64().to_string());
    // the plugin exits python itself at the limit (a killed venv launcher can
    // leave python running on Windows); the kill here is the backstop
    let out = run_process(cmd, "", limit + Duration::from_secs(10))?;
    let results = match out.status {
        Some(_) => std::fs::read_to_string(&report).ok().and_then(|s| serde_json::from_str(&s).ok()),
        None => None,
    };
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(PytestRun { results, secs: out.secs })
}

/// A directory holding lotus_report.py, for PYTHONPATH.
fn plugin_dir() -> Result<&'static Path> {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    if let Some(d) = DIR.get() {
        return Ok(d);
    }
    let d = scratch_dir("plugin")?;
    std::fs::write(d.join("lotus_report.py"), PLUGIN)?;
    Ok(DIR.get_or_init(|| d))
}

/// pytest plugin (-p lotus_report): writes {node id: {outcome, error}} as JSON
/// to $LOTUS_REPORT. `error` keeps only the test's own frames, so it shows
/// what failed, not where in the library the bug is.
const PLUGIN: &str = r#"
import faulthandler, json, os

results = {}
_devnull = open(os.devnull, "w")
if os.environ.get("LOTUS_TIMEOUT"):
    faulthandler.dump_traceback_later(float(os.environ["LOTUS_TIMEOUT"]), exit=True, file=_devnull)


def _is_test(path):
    p = "/" + str(path).replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    return "/tests/" in p or "/test/" in p or name.startswith("test_") or name == "conftest.py"


def _brief(report):
    lr = report.longrepr
    try:
        parts = ["\n".join(e.lines) for e in lr.reprtraceback.reprentries if _is_test(e.reprfileloc.path)]
        text = "\n".join(parts)
        crash = lr.reprcrash.message
        if crash.splitlines()[0] not in text:
            text += "\nE   " + crash
        return text.strip()[-2000:]
    except Exception:
        return str(lr)[-2000:]


def pytest_runtest_logreport(report):
    r = results.setdefault(report.nodeid, {"outcome": "passed", "error": ""})
    if report.failed:
        if r["outcome"] != "failed":
            r["outcome"], r["error"] = "failed", _brief(report)
    elif report.skipped and r["outcome"] == "passed":
        r["outcome"] = "skipped"


def pytest_collectreport(report):
    if report.failed:
        results[report.nodeid or "<collection>"] = {"outcome": "error", "error": _brief(report)}


def pytest_sessionfinish(session, exitstatus):
    with open(os.environ["LOTUS_REPORT"], "w", encoding="utf-8") as f:
        json.dump(results, f)
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_edits() {
        let e = |start, end, new: &str| Edit { file: "a.py".into(), start, end, new: new.into() };
        let out = apply(b"if a < b and c:", &[&e(5, 6, "<="), &e(9, 12, "or")]);
        assert_eq!(out, b"if a <= b or c:");
    }

    #[test]
    fn test_paths() {
        assert!(is_test("tests/test_more.py") && is_test("toolz/tests/test_dicttoolz.py") && is_test("conftest.py"));
        assert!(!is_test("more_itertools/more.py") && !is_test("src/humanize/time.py"));
    }
}