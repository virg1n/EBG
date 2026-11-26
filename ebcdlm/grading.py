"""Answer extraction and grading for GSM8K / MATH.

Protocol of the Sigma paper (App. G.2): math tasks are graded by symbolic equivalence of the final
\\boxed{} answer; GSM8K also accepts the last number in the response.

Two graders run side by side and a response counts as correct if either accepts it:
  * a built-in one (Hendrycks-style string normalisation + exact numeric comparison), always available;
  * math_verify (HuggingFace), if importable. run_day1.sh tries to install it into .pylib/.
The report shows how often the two disagree, so a grader problem is visible.
"""
from __future__ import annotations

import re
import sys
from fractions import Fraction
from pathlib import Path

_PYLIB = Path(__file__).resolve().parents[1] / ".pylib"
if _PYLIB.is_dir() and str(_PYLIB) not in sys.path:
    sys.path.append(str(_PYLIB))        # appended: never shadows packages of the main environment

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAVE_MATH_VERIFY = True
except Exception:                       # noqa: BLE001 - any import problem means: not available
    HAVE_MATH_VERIFY = False


# ------------------------------------------------------------------ extraction
def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} / \\fbox{...} (brace-matched), or of `\\boxed 5`."""
    if not text:
        return None
    best = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*(\{)?", text):
        if m.group(1) is None:                       # \boxed 5
            rest = text[m.end():]
            tok = re.match(r"\s*([^\s$]+)", rest)
            if tok:
                best = tok.group(1)
            continue
        depth, i = 1, m.end()
        while i < len(text) and depth:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth == 0:
            best = text[m.end():i - 1]
    return best


_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def last_number(text: str) -> str | None:
    nums = _NUM.findall(text or "")
    return nums[-1].rstrip(",") if nums else None


def gsm8k_gold(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip()


# ------------------------------------------------------------------ normalisation
def _fix_fracs(s):
    subs = s.split("\\frac")
    out = subs[0]
    for sub in subs[1:]:
        out += "\\frac"
        if sub and sub[0] == "{":
            out += sub
            continue
        if len(sub) < 2:
            return s
        a, b = sub[0], sub[1]
        if b != "{":
            out += "{" + a + "}{" + b + "}" + sub[2:]
        else:
            out += "{" + a + "}" + b + sub[2:]
    return out


def _fix_a_slash_b(s):
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return "\\frac{" + m.group(1) + "}{" + m.group(2) + "}" if m else s


def _fix_sqrt(s):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def strip_string(s: str) -> str:
    """Hendrycks MATH normalisation (slightly extended)."""
    s = str(s).strip()
    s = s.replace("\n", "").replace("\\!", "")
    s = s.replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    s = _fix_sqrt(s)
    s = re.sub(r"(?<=\d)\s+(?=\d)", "_", s)          # "1 2" must not become "12"
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = s.rstrip(".")
    return s


_THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")


def _to_number(s: str):
    s = s.replace("\\$", "").replace("$", "").strip().rstrip(".")
    if _THOUSANDS.fullmatch(s):                      # only 1,234,567-style separators; "1,2" stays a list
        s = s.replace(",", "")
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"-?\d+(?:\.\d+)?|-?\.\d+", s)
    if m:
        return Fraction(s)
    return None


_LHS_VAR = re.compile(r"[A-Za-z](?:_\{?\w+\}?)?")


def builtin_equiv(pred: str | None, gold: str) -> bool:
    """Conservative: equal after normalisation, or the same exact number. False negatives are left to
    math_verify; this grader must not invent positives (its verdict becomes a reward)."""
    if pred is None:
        return False
    a, b = strip_string(pred), strip_string(gold)
    if a == b:
        return True
    # "x=5" against gold "5": drop a single-variable left side of the prediction only. A gold that is
    # itself an equation ("y=2") must match as a whole, so "x=2" is not "y=2".
    if a.count("=") == 1 and "=" not in b and _LHS_VAR.fullmatch(a.split("=")[0]):
        a = a.split("=")[1]
        if a == b:
            return True
    na, nb = _to_number(a), _to_number(b)
    if na is not None and nb is not None:
        return na == nb
    return False


def mv_equiv(pred: str | None, gold: str) -> bool | None:
    """math_verify verdict on two bare answers; None when math_verify is unavailable or fails."""
    if not HAVE_MATH_VERIFY or pred is None:
        return None
    return _mv_raw(pred, gold)


def _mv_raw(pred, gold):
    # signal-based timeouts on Linux (main thread only); Windows has no SIGALRM -> no timeout
    t = 5 if sys.platform.startswith("linux") else None
    try:
        g = _mv_parse("\\boxed{" + gold + "}", parsing_timeout=t)
        p = _mv_parse("\\boxed{" + pred + "}", parsing_timeout=t)
        if not g or not p:
            return False
        return bool(_mv_verify(g, p, timeout_seconds=t))
    except Exception:                    # noqa: BLE001
        return None


# math_verify self-test: an importable but broken install (e.g. an old antlr4 runtime shadowing the
# one it needs) would return None everywhere and silently leave only the built-in grader.
_MV_CASES = [(r"2\sqrt{2}", r"\sqrt{8}", True), ("(x+1)^2", "x^2+2x+1", True),
             (r"\frac{3}{6}", r"\frac{1}{2}", True), ("3", "4", False)]
MV_SELFTEST = {"ok": False, "reason": "math_verify not importable"}
if HAVE_MATH_VERIFY:
    try:
        got = [_mv_raw(p, g) for p, g, _ in _MV_CASES]
        MV_SELFTEST = {"ok": all(r is w for r, (_, _, w) in zip(got, _MV_CASES)), "got": got}
    except Exception as e:               # noqa: BLE001
        MV_SELFTEST = {"ok": False, "reason": repr(e)[:300]}
    if not MV_SELFTEST["ok"]:
        HAVE_MATH_VERIFY = False


# ------------------------------------------------------------------ public
def grade(dataset: str, text: str, gold: str) -> dict:
    """Returns {correct, boxed, pred, builtin, mv} for one response."""
    boxed = last_boxed(text)
    b_ok = builtin_equiv(boxed, gold)
    m_ok = mv_equiv(boxed, gold)
    correct = b_ok or bool(m_ok)
    pred = boxed
    if dataset == "gsm8k" and not correct:          # GSM8K also accepts the last number
        num = last_number(text)
        if num is not None and builtin_equiv(num, gold):
            correct, pred = True, num
    return {"correct": bool(correct), "boxed": boxed is not None, "pred": pred,
            "builtin": bool(b_ok), "mv": m_ok}
