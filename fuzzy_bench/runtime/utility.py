"""Work out the utility (the score) of a state, using `utility.yaml`.

How `utility.yaml` is set up:
- Each persona has a `formula`. This is the utility being scored.
- The `shared:` section holds named terms that formulas can use.
  Each shared term is worked out first. Then the persona formula can use it by name.

A shared term can be worked out in one of two ways:
1. With its own `formula`, written in the small formula language below.
2. With Python code. Then `computed_by` is written as "<module>:<function>",
   with the module relative to the environment folder (the loader fills in the rest).
   That function is called as `fn(state, trajectory, include_terminal=...)`.
   A term marked just `computed_by: code`, with no module and function, is skipped.

The formula language supports:
- numbers, and factor names (dotted names like `a.b` look inside dicts),
- + - * / and ** (powers),
- parentheses, and `A if test else B`,
- functions: sqrt, exp, mean, max, min, norm, log_norm, latest_priced_post_money.

Precedence follows normal math. See the notes above `_eval_formula` for details.
"""

from __future__ import annotations

import ast
import importlib
import math
from functools import lru_cache
from typing import Any, Callable, Dict, List


# ── Public reward entry point ──────────────────────────────────────

def compute_reward(
    state: Dict[str, Any],
    persona: Dict[str, Any],
    shared: Dict[str, Any] | None = None,
    state_cfg: Dict[str, Any] | None = None,
    *,
    trajectory: List[Dict[str, Any]],
    include_terminal: bool = True,
) -> float:
    """Work out the utility of the final state, using the persona's formula.

    Steps:
    1. Work out the shared terms that use Python code.
    2. Work out the shared terms that use a formula.
    3. Work out the persona's formula. It can use the shared terms by name.

    Args:
        state: The final state.
        persona: The persona's config. Its `formula` is the utility.
        shared: The `shared:` section of `utility.yaml`.
        trajectory: The states that came before. Some shared terms look at the
            whole episode, not just the final state.
            You must always pass this. That makes every caller decide on purpose.
            Pass `[]` if there is no trajectory, such as when checking one state
            on its own. Then those terms only see the final state.
        include_terminal: Does `state` still need to be added to the trajectory?
            - True (the default): `trajectory` holds only the states *before* `state`.
            - False: `trajectory` already ends with `state`.
              For example, `env.trajectory` right after `env.step`.
            Either way, each state is counted exactly once.
    """
    shared = shared or {}
    eval_state = dict(state)

    # Step 1: shared terms worked out by Python code.
    # These go first, so formula terms can use them.
    for name, defn in shared.items():
        fn = _code_term(defn)
        if fn is not None:
            eval_state[name] = fn(state, trajectory, include_terminal=include_terminal)

    # Step 2: shared terms worked out by a formula.
    # A term is skipped if it has no formula, or already has a value.
    for name, defn in shared.items():
        if (not isinstance(defn, dict) or "formula" not in defn
                or name in eval_state):
            continue
        # Skip terms marked `computed_by: code`.
        # Their formula is only a note for people. It cannot be run here.
        if defn.get("computed_by") == "code" and defn["formula"].startswith("sum_C("):
            continue
        if defn.get("computed_by") == "code":
            continue
        eval_state[name] = _eval_formula(defn["formula"], eval_state)

    # Step 3: the persona's own formula.
    return _eval_formula(persona.get("formula", "0"), eval_state)


def _code_term(defn: Any) -> Callable | None:
    """Find the Python function named by `computed_by: "<module>:<function>"`.

    Returns None if the term has no such setting.
    """
    spec = defn.get("computed_by") if isinstance(defn, dict) else None
    if not isinstance(spec, str) or ":" not in spec:
        return None
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module.strip()), attr.strip())


# ── Formula evaluator ──────────────────────────────────────────────
#
# A formula is a Python expression, read with Python's own parser and then
# checked against a short whitelist. Precedence is Python's:
#
#     A if test else B       loosest
#     +  -
#     *  /
#     -A  +A                 (a sign in front)
#     **                     tightest (and right to left: a ** b ** c = a ** (b ** c))
#
# Allowed: numbers, factor names (dotted names such as `finance.cash` look
# inside dicts), the functions in `_FUNCTIONS`, `latest_priced_post_money(factor)`,
# and one comparison (`>= <= > < == !=`) as the test of `A if test else B`.
# Anything else raises ValueError when the formula is compiled.
#
# Special rules:
# - Dividing by 0 (or a number extremely close to 0) gives 0.
# - A negative number raised to a power gives 0.
# - A missing factor, or one that is not a number, counts as 0.
# - In a test, `==` and `!=` allow a tiny rounding difference (1e-12).
#   A test with no comparison is true if its value is not 0 and not NaN.

# A compiled formula: give it a state, get back a number.
_Evaluator = Callable[[Dict[str, Any]], float]


def _eval_formula(formula: str, state: Dict[str, Any]) -> float:
    """Work out the value of a formula, using the values in `state`.

    An empty formula gives 0. Raises ValueError if the formula cannot be read.
    """
    return _compile(formula.strip())(state)


@lru_cache(maxsize=None)
def _compile(formula: str) -> _Evaluator:
    """Turn formula text into a function of the state. Each formula is compiled once."""
    if not formula:
        return lambda state: 0.0
    try:
        tree = ast.parse(formula, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"cannot read formula {formula!r}: {exc.msg}") from None
    return _build(tree, formula)


_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-15 else 0.0,
}

# The comparisons allowed in a test. `==` and `!=` allow a tiny rounding difference.
_COMPARISONS: Dict[type, Callable[[float, float], bool]] = {
    ast.GtE: lambda a, b: a >= b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.Lt: lambda a, b: a < b,
    ast.Eq: lambda a, b: abs(a - b) < 1e-12,
    ast.NotEq: lambda a, b: abs(a - b) >= 1e-12,
}


def _build(node: ast.AST, formula: str) -> _Evaluator:
    """Compile one node of a parsed formula. Raises ValueError for anything not allowed."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
        return lambda state: value
    name = _dotted_name(node)
    if name is not None:
        return lambda state: _resolve(name, state)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        # A negative base gives 0, and its exponent is then never worked out.
        base, exponent = _build(node.left, formula), _build(node.right, formula)

        def power(state):
            b = base(state)
            return b ** exponent(state) if b >= 0 else 0.0
        return power
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        op, left, right = _BINARY[type(node.op)], _build(node.left, formula), _build(node.right, formula)
        return lambda state: op(left(state), right(state))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _build(node.operand, formula)
        return (lambda state: -inner(state)) if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.IfExp):
        test = _build_test(node.test, formula)
        then, other = _build(node.body, formula), _build(node.orelse, formula)
        return lambda state: then(state) if test(state) else other(state)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fname = node.func.id
        if fname == "latest_priced_post_money":
            factor = _dotted_name(node.args[0]) if len(node.args) == 1 else None
            if factor is None:
                raise ValueError(f"cannot read formula {formula!r}: latest_priced_post_money needs a factor name")
            return lambda state: _latest_priced_post_money(_resolve_raw(factor, state))
        function = _FUNCTIONS.get(fname)
        if function is None:
            raise ValueError(f"cannot read formula {formula!r}: unknown function {fname!r}")
        args = [_build(arg, formula) for arg in node.args]
        return lambda state: function([arg(state) for arg in args])
    raise ValueError(f"cannot read formula {formula!r}: {ast.unparse(node)!r} is not allowed")


def _build_test(node: ast.AST, formula: str) -> Callable[[Dict[str, Any]], bool]:
    """Compile the test of `A if test else B`: one comparison, or a value (true if not 0 and not NaN)."""
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _COMPARISONS:
            raise ValueError(f"cannot read formula {formula!r}: use one of >= <= > < == != in a test")
        compare = _COMPARISONS[type(node.ops[0])]
        left, right = _build(node.left, formula), _build(node.comparators[0], formula)
        return lambda state: compare(left(state), right(state))
    value = _build(node, formula)
    return lambda state: _truthy(value(state))


def _dotted_name(node: ast.AST) -> str | None:
    """`a` or `a.b.c` as text, or None if the node is not a (dotted) name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _truthy(value: float) -> bool:
    """A test's result when it has no comparison: true if not 0 and not NaN."""
    return bool(value) and not math.isnan(value)


# --- The functions a formula can call. Each takes the list of argument values. ---

def _sqrt(args: List[float]) -> float:
    """`sqrt(x)`. The square root of a negative number counts as 0."""
    return math.sqrt(max(0, args[0])) if len(args) == 1 else 0.0


def _exp(args: List[float]) -> float:
    """`exp(x)`: e raised to the power x."""
    return math.exp(args[0]) if len(args) == 1 else 0.0


def _norm(args: List[float]) -> float:
    """`norm(x, low, high)`: a score from 0 to 1, on a straight-line scale.

    x at `low` gives 0. x at `high` gives 1. Values outside are held at 0 or 1.
    If low equals high, the result is 0.
    """
    if len(args) != 3:
        return 0.0
    val, lo, hi = args
    span = hi - lo
    return max(0.0, min(1.0, (val - lo) / span)) if span else 0.0


def _log_norm(args: List[float]) -> float:
    """`log_norm(x, floor, cap)`: a score from 0 to 1, on a log scale.

    - x at or below `floor`: 0.
    - x at or above `cap`: 1.
    - In between: how far x is from floor to cap, measured on a log scale.
    If floor is 0 or less, or cap is not above floor, the result is 0.
    """
    if len(args) != 3:
        return 0.0
    val, floor, cap = args
    if val <= floor or floor <= 0 or cap <= floor:
        return 0.0
    return 1.0 if val >= cap else math.log(val / floor) / math.log(cap / floor)


def _reducer(combine: Callable[[List[float]], float]) -> Callable[[List[float]], float]:
    """Wrap `mean`, `max`, or `min`, so that a call with no arguments gives 0."""
    return lambda args: combine(args) if args else 0.0


_FUNCTIONS: Dict[str, Callable[[List[float]], float]] = {
    "sqrt": _sqrt,
    "exp": _exp,
    "norm": _norm,
    "log_norm": _log_norm,
    "mean": _reducer(lambda vs: sum(vs) / len(vs)),
    "max": _reducer(max),
    "min": _reducer(min),
}


# Funding stages that count as a priced round, for `latest_priced_post_money`.
_PRICED_STAGES = {
    "pre_seed", "seed", "series_a", "series_b", "series_c",
    "series_d", "series_e", "series_f", "series_g", "series_h",
    "extension_or_bridge",
}


def _latest_priced_post_money(rounds: Any) -> float:
    """`latest_priced_post_money(rounds)`.

    `rounds` is a list of funding rounds. Walk it from newest to oldest.
    Return the post-money valuation of the newest priced round.
    Return 0 if there is none, or if `rounds` is not a list.
    """
    if not isinstance(rounds, list):
        return 0.0
    for row in reversed(rounds):
        if not isinstance(row, dict) or row.get("stage") not in _PRICED_STAGES:
            continue
        value = row.get("post_money")
        if isinstance(value, (int, float)) and math.isfinite(value):
            return max(0.0, float(value))
    return 0.0


# --- Looking up factor values ---

def _resolve(name: str, state: Dict[str, Any]) -> float:
    """Look up a factor's value as a number. A missing factor, or one that is not a number, gives 0."""
    v = _resolve_raw(name, state)
    return float(v) if isinstance(v, (int, float)) else 0.0


def _resolve_raw(name: str, state: Dict[str, Any]) -> Any:
    """Look up a factor's value, exactly as stored. It is not turned into a number.

    A dotted name looks inside dicts. For example, `finance.cash` means `state["finance"]["cash"]`.
    Returns None if any part of the name is missing.
    """
    value: Any = state
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value
