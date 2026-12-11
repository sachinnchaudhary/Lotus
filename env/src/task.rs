//! A coding task, and how a solution is checked against one of its tests.

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::episode::{Env, Grade, Limits};
use crate::tools::Sandbox;

/// How a test runs the solution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TestKind {
    /// `python solution.py < input`, stdout compared with `expected` token by token
    Stdin,
    /// call `func_name(*args)` (TACO / Codewars style: a plain function, or a
    /// method of `Solution`); `input` is the JSON list of arguments, `expected`
    /// the JSON return value, which TACO sometimes wraps in a one-element list
    Functional { func_name: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestCase {
    #[serde(flatten)]
    pub kind: TestKind,
    pub input: String,
    pub expected: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    /// "<source>/<row>", stable across runs
    pub id: String,
    /// dataset config it came from: primeintellect, taco, codeforces
    pub source: String,
    pub problem: String,
    /// solution.py's starting content (functional tasks)
    pub starter_code: Option<String>,
    pub tests: Vec<TestCase>,
    /// a solution that passes every test (verification only, never in the sandbox)
    pub reference: Option<String>,
    /// seconds per test
    pub time_limit: f64,
}

impl Task {
    /// Up to `max_visible` tests go into the sandbox (tests/visible); the rest are
    /// hidden and only run by the grader. At least one test always stays hidden.
    pub fn split_tests(&self, max_visible: usize) -> (&[TestCase], &[TestCase]) {
        let k = max_visible.min(self.tests.len().saturating_sub(1));
        self.tests.split_at(k)
    }
}

impl Env for Task {
    fn id(&self) -> &str {
        &self.id
    }

    /// The problem (one-shot boilerplate removed) plus where the answer goes.
    fn prompt(&self) -> String {
        let how = match &self.tests[0].kind {
            TestKind::Stdin => "Write a Python 3 program in solution.py that reads the input from stdin and prints the answer to stdout.".to_string(),
            TestKind::Functional { func_name } => {
                format!("Write the function `{func_name}` at the top level of solution.py; the tests call it with the inputs as arguments.")
            }
        };
        format!("{}\n\n{how}\nThe problem is also in PROBLEM.md, and `python run_tests.py` runs the visible example tests.", clean_problem(&self.problem))
    }

        fn template_key(&self) -> String {
        "coding".into()
    }

    fn template_files(&self) -> Result<Vec<(String, Vec<u8>)>> {
        Ok(vec![("run_tests.py".into(), RUN_TESTS.into())])
    }

    /// PROBLEM.md, solution.py and the visible tests. Hidden tests are never
    /// in the sandbox.
    fn overlay(&self, limits: &Limits) -> Result<Vec<(String, Vec<u8>)>> {
        let (visible, _) = self.split_tests(limits.visible_tests);
        Ok(vec![
            ("PROBLEM.md".into(), clean_problem(&self.problem).into_bytes()),
            ("solution.py".into(), self.starter_code.clone().unwrap_or_default().into_bytes()),
            ("tests/visible.json".into(), json!({"time_limit": self.time_limit, "tests": visible}).to_string().into_bytes()),
        ])
    }

    /// The hidden tests on the model's solution.py, in a fresh sandbox. Stops
    /// at the first failure.
    fn grade(&self, work: &dyn Sandbox, fresh: &mut dyn Sandbox, limits: &Limits) -> Result<Grade> {
        let (_, hidden) = self.split_tests(limits.visible_tests);
        fresh.write("solution.py", work.read("solution.py").unwrap_or_default().as_bytes())?;
        let spec = json!({"kind": "coding", "tests": hidden, "time_limit": self.time_limit});
        let budget = Duration::from_secs_f64(self.time_limit * hidden.len() as f64 + 10.0);
        let results = crate::grade::run(fresh, &spec, budget)?;
        Ok(Grade::binary(results.values().filter(|o| *o == "passed").count(), hidden.len()))
    }
}

/// The datasets phrase problems for one-shot answers; drop those lines.
fn clean_problem(p: &str) -> String {
    let p = p.trim();
    let p = p.strip_prefix("Solve the following coding problem using the programming language python:").unwrap_or(p);
    let p = p.trim_end().strip_suffix("Now solve the problem and return the code.").unwrap_or(p);
    p.trim().to_string()
}

/// Parse DeepCoder's `tests` column (a JSON string). Two shapes:
///   [{"input": .., "output": .., "type"|"testtype": "stdin_stdout"|"stdin"|..}, ..]
///   {"inputs": [..], "outputs": [..], "fn_name": ..}            (TACO)
pub fn parse_tests(raw: &str, func_name: Option<&str>) -> Result<Vec<TestCase>> {
    let v: Value = serde_json::from_str(raw).context("tests is not JSON")?;
    let kind = |testtype: Option<&str>, fn_name: Option<&str>| match (testtype, fn_name.or(func_name)) {
        (Some("stdin" | "stdin_stdout"), _) | (_, None) => TestKind::Stdin,
        (_, Some(f)) => TestKind::Functional { func_name: f.to_string() },
    };
    let tests: Vec<TestCase> = match &v {
        Value::Array(items) => items
            .iter()
            .map(|t| {
                let testtype = t["testtype"].as_str().or(t["type"].as_str());
                TestCase { kind: kind(testtype, t["fn_name"].as_str()), input: text(&t["input"]), expected: text(&t["output"]) }
            })
            .collect(),
        Value::Object(o) => {
            let (Some(ins), Some(outs)) = (o.get("inputs").and_then(Value::as_array), o.get("outputs").and_then(Value::as_array)) else {
                bail!("tests object without inputs/outputs: {:?}", o.keys().collect::<Vec<_>>());
            };
            anyhow::ensure!(ins.len() == outs.len(), "{} inputs vs {} outputs", ins.len(), outs.len());
            let k = kind(None, o.get("fn_name").and_then(Value::as_str));
            ins.iter().zip(outs).map(|(i, e)| TestCase { kind: k.clone(), input: text(i), expected: text(e) }).collect()
        }
        other => bail!("unexpected tests JSON: {}", short(&other.to_string())),
    };
    anyhow::ensure!(!tests.is_empty(), "no tests");
    Ok(tests)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Pass,
    Wrong,
    Timeout,
    /// crashed (last stderr line) or couldn't start
    Error(String),
}

/// Runs a functional test: imports solution.py, calls the function, compares
/// in Python (so tuples vs lists and TACO's [value] wrapping compare equal).
const DRIVER: &str = r#"
import json, sys
sys.setrecursionlimit(1 << 20)
path, name = sys.argv[1], sys.argv[2]
ns = {"__name__": "solution"}
exec(compile(open(path).read(), path, "exec"), ns)
fn = ns[name] if name in ns else getattr(ns["Solution"](), name)
case = json.loads(sys.stdin.read())
args = case["args"] if isinstance(case["args"], list) else [case["args"]]
r = json.loads(json.dumps(fn(*args)))
e = case["expected"]
print("PASS" if r == e or [r] == e else "WRONG")
"#;

/// Run `solution` (a .py file) on one test with a time limit. Returns the
/// verdict and how long it took.
pub fn run_test(python: &str, solution: &Path, test: &TestCase, limit: Duration) -> (Verdict, f64) {
    let mut cmd = Command::new(python);
    let input = match &test.kind {
        TestKind::Stdin => {
            cmd.arg(solution);
            test.input.clone()
        }
        TestKind::Functional { func_name } => {
            cmd.arg("-c").arg(DRIVER).arg(solution).arg(func_name);
            let json = |s: &str| serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.to_string()));
            json!({ "args": json(&test.input), "expected": json(&test.expected) }).to_string()
        }
    };
    let out = match run_process(cmd, &input, limit) {
        Ok(o) => o,
        Err(e) => return (Verdict::Error(format!("spawn {python}: {e}")), 0.0),
    };
    let verdict = match out.status {
        None => Verdict::Timeout,
        Some(s) if !s.success() => Verdict::Error(short(out.stderr.lines().last().unwrap_or("non-zero exit"))),
        Some(_) => {
            let pass = match &test.kind {
                TestKind::Stdin => out.stdout.split_whitespace().eq(test.expected.split_whitespace()),
                TestKind::Functional { .. } => out.stdout.lines().last() == Some("PASS"),
            };
            if pass { Verdict::Pass } else { Verdict::Wrong }
        }
    };
    (verdict, out.secs)
}

/// A finished process. `status` is None when it was killed at the time limit.
pub struct ProcOutput {
    pub status: Option<ExitStatus>,
    pub stdout: String,
    pub stderr: String,
    pub secs: f64,
}

/// Run `cmd` with `input` on stdin, killing it after `limit`. Used by the
/// grader and by the sandbox's bash tool.
pub fn run_process(mut cmd: Command, input: &str, limit: Duration) -> std::io::Result<ProcOutput> {
    let start = Instant::now();
    let mut child = cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // feed stdin and drain stdout/stderr on threads, so big inputs/outputs can't deadlock
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_string();
    let writer = std::thread::spawn(move || drop(stdin.write_all(input.as_bytes())));
    let drain = |mut r: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = r.read_to_end(&mut b);
            String::from_utf8_lossy(&b).into_owned()
        })
    };
    let out = drain(Box::new(child.stdout.take().unwrap()));
    let err = drain(Box::new(child.stderr.take().unwrap()));
    let status = loop {
        if let Ok(Some(s)) = child.try_wait() {
            break Some(s);
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let secs = start.elapsed().as_secs_f64();
    let _ = writer.join();
    Ok(ProcOutput { status, stdout: out.join().unwrap_or_default(), stderr: err.join().unwrap_or_default(), secs })
}

/// Read a .jsonl task file (one JSON task per line): `load::<Task>(..)`.
pub fn load<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<Vec<T>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str(l)?)).collect()
}

/// Strings as they are; anything else (lists, numbers) as compact JSON.
fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// First 200 chars on one line, for logs.
pub fn short(s: &str) -> String {
    s.chars().take(200).collect::<String>().replace('\n', "\\n")
}

/// run_tests.py inside the sandbox: runs the visible tests and shows the
/// model what went wrong. (Grading uses task::run_test on the hidden tests.)
const RUN_TESTS: &str = r#""""Run the visible example tests against solution.py:  python run_tests.py"""
import json, subprocess, sys

CALL = r'''
import json, sys
sys.setrecursionlimit(1 << 20)
ns = {"__name__": "solution"}
exec(compile(open("solution.py").read(), "solution.py", "exec"), ns)
name = sys.argv[1]
fn = ns[name] if name in ns else getattr(ns["Solution"](), name)
args = json.loads(sys.stdin.read())
print(json.dumps(fn(*(args if isinstance(args, list) else [args]))))
'''


def as_json(s):
    try:
        return json.loads(s)
    except ValueError:
        return s


spec = json.load(open("tests/visible.json"))
tests, limit = spec["tests"], spec["time_limit"]
passed = 0
for i, t in enumerate(tests, 1):
    if t["kind"] == "stdin":
        cmd = [sys.executable, "solution.py"]
    else:
        cmd = [sys.executable, "-c", CALL, t["func_name"]]
    try:
        r = subprocess.run(cmd, input=t["input"], capture_output=True, text=True, encoding="utf-8", timeout=limit)
    except subprocess.TimeoutExpired:
        print(f"test {i}: TIMEOUT (limit {limit:.1f}s)")
        continue
    if r.returncode != 0:
        print(f"test {i}: ERROR\n{r.stderr[-1500:]}")
        continue
    if t["kind"] == "stdin":
        got = r.stdout
        ok = got.split() == t["expected"].split()
    else:
        lines = r.stdout.strip().splitlines()
        got = lines[-1] if lines else ""
        val, exp = as_json(got), as_json(t["expected"])
        ok = val == exp or [val] == exp
    if ok:
        passed += 1
        print(f"test {i}: PASS")
    else:
        print(f"test {i}: FAIL\ninput:\n{t['input'][:500]}\nexpected:\n{t['expected'][:500]}\ngot:\n{got[:500]}")
print(f"{passed}/{len(tests)} visible tests passed")
"#;
