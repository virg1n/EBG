"""Sandboxed Python code extraction, unit-test grading, and unbiased pass@k."""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

_FENCE_CLOSED_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*)$", re.DOTALL | re.IGNORECASE)
_CODE_START_RE = re.compile(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+|class\s+\w+|@)", re.MULTILINE)

_RUNNER_SCRIPT = r"""
import json, math, sys

try:
    import resource
except Exception:
    resource = None

payload = json.load(sys.stdin)
mem_mb = int(payload.get("mem_mb") or 0)
cpu_sec = int(payload.get("cpu_sec") or 0)
if resource is not None:
    if mem_mb > 0 and hasattr(resource, "RLIMIT_AS"):
        try:
            lim = mem_mb * 1024 * 1024
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard > 0:
                lim = min(lim, hard)
            resource.setrlimit(resource.RLIMIT_AS, (lim, hard))
        except Exception:
            pass
    if cpu_sec > 0 and hasattr(resource, "RLIMIT_CPU"):
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
            lim = min(cpu_sec, hard) if hard > 0 else cpu_sec
            resource.setrlimit(resource.RLIMIT_CPU, (lim, hard))
        except Exception:
            pass

ns = {}
setup_code = payload.get("setup_code") or ""
code = payload["code"]
tests = payload["tests"]
entry_point = payload.get("entry_point")

n_passed = 0
n_total = len(tests)
first_err = ""

try:
    if setup_code.strip():
        exec(compile(setup_code, "<setup>", "exec"), ns)
    exec(compile(code, "<gen>", "exec"), ns)
except Exception as exc:
    print(json.dumps({"n_passed": 0, "n_total": n_total, "error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)

if entry_point and entry_point not in ns:
    print(json.dumps({"n_passed": 0, "n_total": n_total, "error": f"MissingEntryPoint: {entry_point}"}))
    sys.exit(0)

if entry_point and payload.get("bind_candidate"):
    ns["candidate"] = ns[entry_point]

for t in tests:
    try:
        exec(compile(t, "<test>", "exec"), ns)
        n_passed += 1
    except Exception as exc:
        if not first_err:
            msg = str(exc)
            first_err = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

print(json.dumps({"n_passed": n_passed, "n_total": n_total, "error": first_err}))
"""


def _attach_prompt_prefix(code: str, prompt_prefix: str) -> str:
    """Prepends prompt_prefix (handling unindented body-only completions)."""
    joined = f"{prompt_prefix.rstrip()}\n{code}"
    try:
        compile(joined, "<gen>", "exec")
        return joined
    except SyntaxError:
        indented = "\n".join(("    " + ln) if ln.strip() else "" for ln in code.splitlines())
        cand = f"{prompt_prefix.rstrip()}\n{indented}"
        try:
            compile(cand, "<gen>", "exec")
            return cand
        except SyntaxError:
            return joined


def extract_python_code(text: str, entry_point: str | None = None,
                        prompt_prefix: str | None = None) -> str:
    """Extracts Python solution code from model output (fenced or raw)."""
    s = (text or "").strip()
    if not s:
        return ""

    blocks = [m.group(1).strip("\r\n") for m in _FENCE_CLOSED_RE.finditer(s)]
    if not blocks:
        m_open = _FENCE_OPEN_RE.search(s)
        if m_open:
            blocks = [m_open.group(1).strip("\r\n")]

    if blocks:
        non_empty = [b for b in blocks if b.strip()]
        code = ""
        if non_empty:
            if entry_point:
                pat = re.compile(rf"\bdef\s+{re.escape(entry_point)}\b")
                matching = [b for b in non_empty if pat.search(b)]
                code = matching[-1] if matching else non_empty[-1]
            else:
                code = non_empty[-1]
    else:
        m_start = _CODE_START_RE.search(s)
        code = s[m_start.start():].strip() if m_start else s

    if entry_point and prompt_prefix:
        if not re.search(rf"\bdef\s+{re.escape(entry_point)}\b", code):
            code = _attach_prompt_prefix(code, prompt_prefix)
    return code


def _humaneval_header(prompt: str, entry_point: str) -> str:
    """Extracts imports/helpers appearing before `def entry_point` in HumanEval prompt."""
    m = re.search(rf"^def\s+{re.escape(entry_point)}\b", prompt, re.MULTILINE)
    if not m:
        return ""
    return prompt[:m.start()].strip()


def _split_humaneval_asserts(test_code: str) -> list[str] | None:
    """Splits HumanEval `def check(candidate):` into per-assert snippets when pure asserts."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return None
    check_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            check_fn = node
            break
    if check_fn is None:
        return None

    asserts: list[str] = []
    for stmt in check_fn.body:
        if isinstance(stmt, ast.Assert):
            seg = ast.get_source_segment(test_code, stmt)
            if not seg:
                return None
            asserts.append(seg.strip())
        elif isinstance(stmt, ast.Pass):
            continue
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        else:
            return None
    return asserts if asserts else None


def _build_tests_and_setup(row: dict) -> tuple[str, list[str], str | None, bool]:
    ds = row["dataset"]
    if ds == "mbpp":
        setup = str(row.get("test_setup_code") or "")
        tests = [str(t) for t in (row.get("test_list") or [])]
        return setup, tests, None, False
    if ds == "humaneval":
        entry = str(row["entry_point"])
        setup = _humaneval_header(str(row.get("prompt") or ""), entry)
        test_code = str(row["test"])
        split = _split_humaneval_asserts(test_code)
        if split is not None:
            return setup, split, entry, True
        return setup, [f"{test_code}\ncheck({entry})"], entry, False
    raise ValueError(f"Unsupported dataset {ds!r}")


def grade_code(row: dict, text: str, timeout: float = 2.0, mem_mb: int = 512) -> dict:
    """Executes extracted Python code against unit tests in an isolated subprocess."""
    entry_point = row.get("entry_point")
    prompt_prefix = row.get("prompt") if row["dataset"] == "humaneval" else None
    code = extract_python_code(text, entry_point=entry_point, prompt_prefix=prompt_prefix)
    setup_code, tests, ep, bind_cand = _build_tests_and_setup(row)
    n_total = len(tests)

    if not code.strip():
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": False, "error": "EmptyCode",
        }
    try:
        compile(code, "<gen>", "exec")
    except SyntaxError as exc:
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": False, "error": f"SyntaxError: {exc.msg}",
        }

    payload = {
        "setup_code": setup_code,
        "code": code,
        "tests": tests,
        "entry_point": ep,
        "bind_candidate": bind_cand,
        "mem_mb": int(mem_mb),
        "cpu_sec": max(1, int(math.ceil(timeout))),
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=float(timeout),
            cwd=tempfile.gettempdir(),
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": True, "error": "TimeoutError",
        }

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = err[-1][:200] if err else f"ExitCode:{proc.returncode}"
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": True, "error": msg,
        }

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": True, "error": "NoRunnerOutput",
        }
    try:
        res = json.loads(lines[-1])
    except json.JSONDecodeError:
        return {
            "passed": False, "pass_frac": 0.0, "n_passed": 0, "n_total": n_total,
            "syntax_ok": True, "error": "InvalidRunnerJSON",
        }

    n_passed = int(res.get("n_passed", 0))
    tot = max(1, int(res.get("n_total", n_total)))
    passed = (n_passed == tot) and (int(res.get("n_total", n_total)) > 0)
    return {
        "passed": passed,
        "pass_frac": float(n_passed / tot),
        "n_passed": n_passed,
        "n_total": int(res.get("n_total", n_total)),
        "syntax_ok": True,
        "error": str(res.get("error") or ""),
    }


def grade_batch(rows: list[dict], texts: list[str], timeout: float = 2.0,
                mem_mb: int = 512, max_workers: int | None = None) -> list[dict]:
    """Grades a list of (row, text) pairs in parallel via bounded threads."""
    assert len(rows) == len(texts)
    if not rows:
        return []
    workers = max_workers or min(8, len(rows))
    if workers <= 1:
        return [grade_code(r, t, timeout=timeout, mem_mb=mem_mb) for r, t in zip(rows, texts)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda rt: grade_code(rt[0], rt[1], timeout=timeout, mem_mb=mem_mb), zip(rows, texts)))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid pass@k arguments: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))
