"""AST Triple Guardrail for LLM-generated quantitative alpha expressions.

Inspired by AlphaAgent (arXiv:2502.16789):
1. Anti-Leakage Guard: strictly whitelists causal columns & operators, enforces
   positive integer windows within [min_window, max_window], blocks arbitrary code.
2. Complexity Regularization Guard: caps AST depth, node count, and literal constants
   to curb expression overfitting.
3. Originality Guard: computes canonicalized AST subtree Jaccard similarity against
   all existing factors in the Factor Zoo to suppress homogeneous/crowded factors.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

ALLOWED_COLUMNS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_vol",
        "count",
        "taker_buy_vol",
        "taker_buy_quote_vol",
        "funding_rate",
        "mkt_ret",
    }
)

# Operator signature specs: name -> (n_expr_args, param_types)
# param_types entries: "window" (int in [min_window, max_window]), "power" (float in [0.1, 3.0]), "bound" (float)
OPERATOR_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    # Time-series (Polars native)
    "ts_mean": (1, ("window",)),
    "ts_std": (1, ("window",)),
    "ts_sum": (1, ("window",)),
    "ts_min": (1, ("window",)),
    "ts_max": (1, ("window",)),
    "ts_skew": (1, ("window",)),
    "ts_delta": (1, ("window",)),
    "ts_delay": (1, ("window",)),
    "ewm_mean": (1, ("window",)),
    # Time-series (Numba parallel accelerated)
    "ts_rank": (1, ("window",)),
    "ts_decay": (1, ("window",)),
    "ts_slope": (1, ("window",)),
    "ts_corr": (2, ("window",)),
    "ts_beta_resid": (2, ("window",)),
    # Cross-sectional
    "cs_rank": (1, ()),
    "cs_zscore": (1, ()),
    "cs_demean": (1, ()),
    "cs_neutralize": (2, ()),
    # Element-wise
    "abs": (1, ()),
    "sign": (1, ()),
    "log1p": (1, ()),
    "signed_power": (1, ("power",)),
    "clip": (1, ("bound", "bound")),
}

ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


@dataclass
class ASTGuardConfig:
    max_depth: int = 5
    max_nodes: int = 15
    max_constants: int = 3
    min_window: int = 2
    max_window: int = 288
    max_ast_jaccard: float = 0.75


@dataclass
class GuardResult:
    ok: bool
    reason_code: str = "OK"  # OK | SYNTAX_ERROR | LEAK_VIOLATION | TOO_COMPLEX | AST_DUPLICATE
    message: str = ""
    depth: int = 0
    node_count: int = 0
    constant_count: int = 0
    max_jaccard: float = 0.0
    most_similar_factor: str | None = None
    canonical_subtrees: frozenset[str] = field(default_factory=frozenset)


def _extract_numeric_literal(node: ast.AST) -> tuple[bool, float | int | None]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True, node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = node.operand.value
        return True, -val if isinstance(node.op, ast.USub) else val
    return False, None


def _window_bucket(w: int) -> str:
    if w <= 8:
        return "W_SHORT"
    if w <= 48:
        return "W_MED"
    return "W_LONG"


class ASTGuard:
    """Static validator enforcing anti-leakage, complexity caps, and AST originality."""

    def __init__(self, config: ASTGuardConfig | None = None) -> None:
        self.config = config or ASTGuardConfig()

    def _validate_and_measure(self, node: ast.AST) -> tuple[int, int, int, list[str], str]:
        """Recursively validate node and return (depth, node_count, const_count, errors, canon_repr)."""
        if isinstance(node, ast.Expression):
            return self._validate_and_measure(node.body)

        if isinstance(node, ast.Name):
            if node.id not in ALLOWED_COLUMNS:
                return (
                    1,
                    1,
                    0,
                    [f"LEAK_VIOLATION: Forbidden column or identifier '{node.id}'. Allowed: {sorted(ALLOWED_COLUMNS)}"],
                    f"COL:{node.id}",
                )
            return 1, 1, 0, [], f"COL:{node.id}"

        if isinstance(node, ast.Constant):
            ok, val = _extract_numeric_literal(node)
            if not ok:
                return 1, 1, 1, ["LEAK_VIOLATION: Only finite numeric literals are permitted."], "CONST"
            return 1, 1, 1, [], "CONST"

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ALLOWED_UNARYOPS):
                return 1, 1, 0, [f"LEAK_VIOLATION: Disallowed unary operator {type(node.op).__name__}."], "UNARY"
            ok_lit, _ = _extract_numeric_literal(node)
            if ok_lit:
                return 1, 1, 1, [], "CONST"
            d, nc, cc, errs, rep = self._validate_and_measure(node.operand)
            op_name = "NEG" if isinstance(node.op, ast.USub) else "POS"
            return d + 1, nc + 1, cc, errs, f"{op_name}({rep})"

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, ALLOWED_BINOPS):
                return 1, 1, 0, [f"LEAK_VIOLATION: Disallowed binary operator {type(node.op).__name__}."], "BINOP"
            ld, lnc, lcc, lerr, lrep = self._validate_and_measure(node.left)
            rd, rnc, rcc, rerr, rrep = self._validate_and_measure(node.right)
            op_map = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.Div: "DIV"}
            op_name = op_map[type(node.op)]
            if isinstance(node.op, (ast.Add, ast.Mult)):
                a, b = sorted([lrep, rrep])
                rep = f"{op_name}({a},{b})"
            else:
                rep = f"{op_name}({lrep},{rrep})"
            return max(ld, rd) + 1, lnc + rnc + 1, lcc + rcc, lerr + rerr, rep

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return 1, 1, 0, ["LEAK_VIOLATION: Attribute/dynamic calls are forbidden."], "CALL"
            fn = node.func.id
            if fn not in OPERATOR_SPECS:
                return (
                    1,
                    1,
                    0,
                    [f"LEAK_VIOLATION: Unknown or forbidden operator '{fn}'. Allowed: {sorted(OPERATOR_SPECS)}"],
                    f"BAD:{fn}",
                )
            if node.keywords:
                return 1, 1, 0, [f"SYNTAX_ERROR: Positional arguments only for '{fn}'."], f"CALL:{fn}"

            n_expr, param_types = OPERATOR_SPECS[fn]
            expected_argc = n_expr + len(param_types)
            if len(node.args) != expected_argc:
                return (
                    1,
                    1,
                    0,
                    [f"SYNTAX_ERROR: Operator '{fn}' expects {expected_argc} arguments, got {len(node.args)}."],
                    f"CALL:{fn}",
                )

            errors: list[str] = []
            max_d = 0
            total_nc = 1
            total_cc = 0
            arg_reps: list[str] = []

            for expr_arg in node.args[:n_expr]:
                d, nc, cc, errs, rep = self._validate_and_measure(expr_arg)
                max_d = max(max_d, d)
                total_nc += nc
                total_cc += cc
                errors.extend(errs)
                arg_reps.append(rep)

            # Validate literal hyperparameters (windows, powers, clip bounds)
            bound_vals: list[float] = []
            for param_node, ptype in zip(node.args[n_expr:], param_types):
                ok_lit, val = _extract_numeric_literal(param_node)
                if not ok_lit or val is None:
                    errors.append(f"LEAK_VIOLATION: Parameter '{ptype}' of '{fn}' must be a literal constant.")
                    arg_reps.append("BAD_PARAM")
                    continue
                if ptype == "window":
                    if not isinstance(val, int) or isinstance(val, bool):
                        errors.append(f"SYNTAX_ERROR: Window parameter of '{fn}' must be an integer, got {val}.")
                    elif val < 1:
                        errors.append(
                            f"LEAK_VIOLATION: Non-positive window/lag {val} in '{fn}' violates causality (look-ahead bias)."
                        )
                    elif fn not in ("ts_delta", "ts_delay") and val < self.config.min_window:
                        errors.append(
                            f"SYNTAX_ERROR: Window {val} in '{fn}' below minimum {self.config.min_window}."
                        )
                    elif val > self.config.max_window:
                        errors.append(
                            f"TOO_COMPLEX: Window {val} in '{fn}' exceeds max_window {self.config.max_window}."
                        )
                    else:
                        arg_reps.append(_window_bucket(int(val)))
                elif ptype == "power":
                    fval = float(val)
                    if not (0.1 <= fval <= 3.0):
                        errors.append(f"TOO_COMPLEX: Power {fval} in '{fn}' must lie in [0.1, 3.0].")
                    arg_reps.append("PWR")
                elif ptype == "bound":
                    bound_vals.append(float(val))
                    arg_reps.append("BND")

            if fn == "clip" and len(bound_vals) == 2 and bound_vals[0] >= bound_vals[1]:
                errors.append(f"SYNTAX_ERROR: clip(x, lo, hi) requires lo < hi, got {bound_vals}.")

            if fn == "ts_corr" and len(arg_reps) >= 2:
                a, b = sorted(arg_reps[:2])
                arg_reps[:2] = [a, b]

            return max_d + 1, total_nc, total_cc, errors, f"{fn}({','.join(arg_reps)})"

        return 1, 1, 0, [f"LEAK_VIOLATION: Forbidden AST syntax '{type(node).__name__}'."], "FORBIDDEN"

    def _collect_subtrees(self, node: ast.AST, out: set[str]) -> str:
        if isinstance(node, ast.Expression):
            return self._collect_subtrees(node.body, out)
        if isinstance(node, ast.Name):
            rep = f"COL:{node.id}"
            out.add(rep)
            return rep
        if isinstance(node, ast.Constant):
            return "CONST"
        if isinstance(node, ast.UnaryOp):
            ok_lit, _ = _extract_numeric_literal(node)
            if ok_lit:
                return "CONST"
            child = self._collect_subtrees(node.operand, out)
            op_name = "NEG" if isinstance(node.op, ast.USub) else "POS"
            rep = f"{op_name}({child})"
            out.add(rep)
            return rep
        if isinstance(node, ast.BinOp):
            lrep = self._collect_subtrees(node.left, out)
            rrep = self._collect_subtrees(node.right, out)
            op_map = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.Div: "DIV"}
            op_name = op_map[type(node.op)]
            if isinstance(node.op, (ast.Add, ast.Mult)):
                a, b = sorted([lrep, rrep])
                rep = f"{op_name}({a},{b})"
            else:
                rep = f"{op_name}({lrep},{rrep})"
            out.add(rep)
            return rep
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            n_expr, param_types = OPERATOR_SPECS[fn]
            parts = [self._collect_subtrees(a, out) for a in node.args[:n_expr]]
            for p_node, ptype in zip(node.args[n_expr:], param_types):
                _, val = _extract_numeric_literal(p_node)
                if ptype == "window" and val is not None:
                    parts.append(_window_bucket(int(val)))
                else:
                    parts.append(ptype.upper())
            if fn == "ts_corr" and len(parts) >= 2:
                parts[:2] = sorted(parts[:2])
            rep = f"{fn}({','.join(parts)})"
            out.add(rep)
            return rep
        return "OTHER"

    @staticmethod
    def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
        if not a and not b:
            return 1.0
        union = len(a | b)
        return len(a & b) / union if union > 0 else 0.0

    def extract_subtrees(self, expr: str) -> frozenset[str]:
        tree = ast.parse(expr.strip(), mode="eval")
        subtrees: set[str] = set()
        self._collect_subtrees(tree, subtrees)
        return frozenset(subtrees)

    def validate(
        self,
        expr: str,
        existing_subtrees: dict[str, frozenset[str]] | None = None,
        enforce_complexity: bool = True,
        enforce_originality: bool = True,
    ) -> GuardResult:
        """Run full AST Guard checks and return detailed GuardResult."""
        if not isinstance(expr, str) or not expr.strip():
            return GuardResult(ok=False, reason_code="SYNTAX_ERROR", message="Empty expression.")
        try:
            tree = ast.parse(expr.strip(), mode="eval")
        except SyntaxError as exc:
            return GuardResult(ok=False, reason_code="SYNTAX_ERROR", message=f"Python syntax error: {exc.msg}")

        depth, nodes, consts, errors, _ = self._validate_and_measure(tree)
        if errors:
            first_code = errors[0].split(":", 1)[0]
            return GuardResult(
                ok=False,
                reason_code=first_code if first_code in {"LEAK_VIOLATION", "SYNTAX_ERROR", "TOO_COMPLEX"} else "LEAK_VIOLATION",
                message="; ".join(errors[:3]),
                depth=depth,
                node_count=nodes,
                constant_count=consts,
            )

        if enforce_complexity:
            comp_errs: list[str] = []
            if depth > self.config.max_depth:
                comp_errs.append(f"AST depth {depth} > max_depth {self.config.max_depth}")
            if nodes > self.config.max_nodes:
                comp_errs.append(f"AST node_count {nodes} > max_nodes {self.config.max_nodes}")
            if consts > self.config.max_constants:
                comp_errs.append(f"AST constant_count {consts} > max_constants {self.config.max_constants}")
            if comp_errs:
                return GuardResult(
                    ok=False,
                    reason_code="TOO_COMPLEX",
                    message="; ".join(comp_errs),
                    depth=depth,
                    node_count=nodes,
                    constant_count=consts,
                )

        subtrees: set[str] = set()
        self._collect_subtrees(tree, subtrees)
        frozen_subtrees = frozenset(subtrees)

        max_j = 0.0
        most_sim: str | None = None
        if existing_subtrees:
            for fname, fsubs in existing_subtrees.items():
                j = self.jaccard(frozen_subtrees, fsubs)
                if j > max_j:
                    max_j = j
                    most_sim = fname

        if enforce_originality and max_j >= self.config.max_ast_jaccard:
            return GuardResult(
                ok=False,
                reason_code="AST_DUPLICATE",
                message=(
                    f"AST Jaccard similarity {max_j:.3f} >= {self.config.max_ast_jaccard:.2f} "
                    f"against existing factor '{most_sim}'. Propose a structurally distinct alpha."
                ),
                depth=depth,
                node_count=nodes,
                constant_count=consts,
                max_jaccard=max_j,
                most_similar_factor=most_sim,
                canonical_subtrees=frozen_subtrees,
            )

        return GuardResult(
            ok=True,
            reason_code="OK",
            message="Passed AST guardrails.",
            depth=depth,
            node_count=nodes,
            constant_count=consts,
            max_jaccard=max_j,
            most_similar_factor=most_sim,
            canonical_subtrees=frozen_subtrees,
        )
