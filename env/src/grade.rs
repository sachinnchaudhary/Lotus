//! Grading runs inside a fresh sandbox that holds only the task's template:
//! the model's files are copied in, then GRADER runs the hidden tests there,
//! jailed like any other command. GRADER reads its spec and a nonce and
//! deletes both before it runs any model code, so that code can't read the
//! expected outputs or forge the result line.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::time::Duration;

use anyhow::Result;
use serde_json::Value;

use crate::tools::Sandbox;

/// Run `spec` in `sb` (a fresh sandbox). Returns test id -> outcome ("passed",
/// "failed", "skipped", "error"). It is empty if the grader died, timed out or
/// printed no valid result, and then nothing counts as passed.
pub fn run(sb: &mut dyn Sandbox, spec: &Value, timeout: Duration) -> Result<HashMap<String, String>> {
    let nonce = format!("{:016x}", RandomState::new().build_hasher().finish());
    sb.write(".lotus/grade.py", GRADER.as_bytes())?;
    sb.write(".lotus/spec.json", spec.to_string().as_bytes())?;
    sb.write(".lotus/nonce", nonce.as_bytes())?;
    let (_, out) = sb.exec("python .lotus/grade.py", timeout)?;
    let tag = format!("LOTUS_RESULT {nonce} ");
    Ok(out.lines().rev().find_map(|l| l.strip_prefix(tag.as_str())).and_then(|j| serde_json::from_str(j).ok()).unwrap_or_default())
}

const GRADER: &str = r#"
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def take(name):
    path = os.path.join(HERE, name)
    with open(path, encoding="utf-8") as f:
        data = f.read()
    os.remove(path)
    return data


NONCE = take("nonce").strip()
SPEC = json.loads(take("spec.json"))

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


def coding(spec):
    """hidden tests on solution.py, in order, stopping at the first failure"""
    out = {}
    for i, t in enumerate(spec["tests"]):
        cmd = [sys.executable, "solution.py"] if t["kind"] == "stdin" else [sys.executable, "-c", CALL, t["func_name"]]
        try:
            r = subprocess.run(cmd, input=t["input"], capture_output=True, text=True, encoding="utf-8",
                               timeout=spec["time_limit"])
            if r.returncode != 0:
                ok = False
            elif t["kind"] == "stdin":
                ok = r.stdout.split() == t["expected"].split()
            else:
                lines = r.stdout.strip().splitlines()
                val, exp = as_json(lines[-1] if lines else ""), as_json(t["expected"])
                ok = val == exp or [val] == exp
        except subprocess.TimeoutExpired:
            ok = False
        out[str(i)] = "passed" if ok else "failed"
        if not ok:
            break
    return out


def repo(spec):
    """pytest on the given node ids; the process exits itself at the limit"""
    import faulthandler
    import pytest

    faulthandler.dump_traceback_later(spec["time_limit"], exit=True, file=open(os.devnull, "w"))
    results = {}

    class Report:
        def pytest_runtest_logreport(self, report):
            r = results.setdefault(report.nodeid, "passed")
            if report.failed:
                results[report.nodeid] = "failed"
            elif report.skipped and r == "passed":
                results[report.nodeid] = "skipped"

        def pytest_collectreport(self, report):
            if report.failed:
                results[report.nodeid or "<collection>"] = "error"

    pytest.main(["-q", "-p", "no:cacheprovider", *spec["tests"]], plugins=[Report()])
    return results


results = coding(SPEC) if SPEC["kind"] == "coding" else repo(SPEC)
print(f"\nLOTUS_RESULT {NONCE} {json.dumps(results)}", flush=True)
"#;