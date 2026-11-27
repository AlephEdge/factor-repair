"""Small numeric DSL. Never executes Python supplied by a proposer."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import sympy as sp


class ExpressionError(ValueError):
    pass


@dataclass(frozen=True)
class Budget:
    nodes: int = 31
    depth: int = 6
    constants: int = 5


ARITY = {"log": 1, "abs": 1, "exp": 1, "gt": 2, "lt": 2}
BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


def group_expression(names: list[str]) -> str:
    """Balanced sum of the entire fixed group; order must not consume depth budget."""
    if not names:
        raise ExpressionError("Empty factor group")
    if len(names) == 1:
        return names[0]
    middle = len(names) // 2
    return f"({group_expression(names[:middle])} + {group_expression(names[middle:])})"


def parse(source: str) -> ast.AST:
    if not isinstance(source, str) or not source or len(source) > 16000:
        raise ExpressionError("Expression must contain 1–16000 characters")
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ExpressionError("Invalid expression syntax") from exc
    # Cap the tree before any recursive walk or symbolic computation.
    if sum(1 for _ in ast.walk(tree)) > 512:
        raise ExpressionError("Expression is too large")
    return tree


def children(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and type(node.op) in BINOPS:
        return [node.left, node.right]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return [node.operand]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ARITY and len(node.args) == ARITY[node.func.id] and not node.keywords:
            return node.args
    if isinstance(node, ast.Name):
        return []
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return []
    raise ExpressionError(f"Unsupported syntax: {type(node).__name__}")


def inspect(source: str, names: set[str], budget: Budget, constants: list[float]) -> dict:
    refs: set[str] = set()

    def visit(node: ast.AST) -> tuple[int, int, int]:
        subs = children(node)
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ExpressionError(f"Unknown symbol: {node.id}")
            refs.add(node.id)
        if isinstance(node, ast.Constant):
            if not np.isfinite(node.value) or node.value not in constants:
                raise ExpressionError(f"Constant outside configured grid: {node.value}")
        costs = [visit(n) for n in subs]
        return (1 + sum(c[0] for c in costs), 1 + max([c[1] for c in costs], default=0),
                int(isinstance(node, ast.Constant)) + sum(c[2] for c in costs))

    n, d, c = visit(parse(source))
    if n > budget.nodes or d > budget.depth or c > budget.constants:
        raise ExpressionError(f"Complexity exceeded: nodes={n}, depth={d}, constants={c}; budget={budget}")
    return {"nodes": n, "depth": d, "constants": c, "references": sorted(refs)}


def expand(source: str, definitions: Mapping[str, str]) -> str:
    """Expand aliases before accounting; a module name never resets complexity."""
    count = 0

    def visit(node: ast.AST, path: tuple[str, ...]) -> ast.AST:
        nonlocal count
        count += 1
        if count > 512 or len(path) > 12:
            raise ExpressionError("Expanded expression is too large")
        children(node)
        if isinstance(node, ast.Name) and node.id in definitions:
            if node.id in path:
                raise ExpressionError("Cyclic definition")
            return visit(parse(definitions[node.id]), path + (node.id,))
        if isinstance(node, ast.BinOp):
            return ast.BinOp(visit(node.left, path), node.op, visit(node.right, path))
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(node.op, visit(node.operand, path))
        if isinstance(node, ast.Call):
            return ast.Call(node.func, [visit(x, path) for x in node.args], [])
        return node

    return ast.unparse(ast.fix_missing_locations(visit(parse(source), ())))


def evaluate(source: str, env: Mapping[str, np.ndarray]) -> np.ndarray:
    size = len(next(iter(env.values())))

    def run(node: ast.AST):
        args = children(node)
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.Constant):
            return float(node.value)
        vals = [run(x) for x in args]
        if isinstance(node, ast.UnaryOp):
            return -vals[0]
        if isinstance(node, ast.BinOp):
            a, b = vals
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            # Protected division is part of the DSL, including at zero.
            den = np.where(np.asarray(b) >= 0, 1, -1) * np.maximum(np.abs(b), 1e-6)
            return a / den
        op = node.func.id
        if op == "log":
            return np.log1p(np.abs(vals[0]))
        if op == "abs":
            return np.abs(vals[0])
        if op == "exp":
            # Unprotected: an overflow that reaches the result is rejected below.
            return np.exp(vals[0])
        if op == "gt":
            return np.asarray(vals[0] > vals[1], dtype=float)
        return np.asarray(vals[0] < vals[1], dtype=float)

    with np.errstate(all="ignore"):
        values = np.broadcast_to(run(parse(source)), (size,)).astype(float).copy()
    if not np.all(np.isfinite(values)) or np.max(np.abs(values), initial=0) > 1e12:
        raise ExpressionError("Expression produced nonfinite or extreme values")
    return values


def canonical(source: str) -> str:
    """Polynomial identities, keeping protected division/log/gates opaque."""
    def convert(node: ast.AST):
        args = children(node)
        if isinstance(node, ast.Name):
            return sp.Symbol(node.id, real=True)
        if isinstance(node, ast.Constant):
            return sp.Rational(str(node.value))
        vals = [convert(x) for x in args]
        if isinstance(node, ast.UnaryOp):
            return -vals[0]
        if isinstance(node, ast.Call):
            return sp.Function(node.func.id)(*vals)
        if isinstance(node.op, ast.Add):
            return vals[0] + vals[1]
        if isinstance(node.op, ast.Sub):
            return vals[0] - vals[1]
        if isinstance(node.op, ast.Mult):
            return vals[0] * vals[1]
        return sp.Function("protected_div")(*vals)

    return sp.srepr(sp.expand(convert(parse(source))))
