"""Minimal candidate record and validator for the fixed GP repair grammar."""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field

from .config import Config
from .expressions import ExpressionError, canonical, children, inspect, parse


RELATIONS = {"internal", "add", "subtract", "interaction", "condition", "scale", "condition_add", "condition_subtract"}
CONDITION_RELATIONS = {"condition", "condition_add", "condition_subtract"}


def relation_matches(relation: str, formula: str, prediction: dict | None) -> bool:
    root = parse(formula)
    calls = {node.func.id for node in ast.walk(root)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    if relation == "internal":
        return isinstance(root, ast.Name) and root.id.startswith("IR_")
    if relation == "add":
        return isinstance(root, ast.BinOp) and isinstance(root.op, ast.Add)
    if relation == "subtract":
        return isinstance(root, ast.BinOp) and isinstance(root.op, ast.Sub)
    if relation == "interaction":
        return isinstance(root, ast.BinOp) and isinstance(root.op, ast.Mult)
    if relation == "scale":
        return isinstance(root, ast.BinOp) and isinstance(root.op, ast.Div)
    if relation == "condition":
        return bool(calls & {"gt", "lt"}) and prediction is not None
    if relation in {'condition_add', 'condition_subtract'}:
        op = ast.Add if relation == 'condition_add' else ast.Sub
        return (isinstance(root, ast.BinOp) and isinstance(root.op, op)
                and bool(calls & {'gt', 'lt'}) and prediction is not None)
    return False


@dataclass
class Candidate:
    id: str
    expression: str
    expanded: str
    definitions: dict
    complexity: dict
    metrics: dict
    fitness: float
    hypothesis: str
    parent_ids: list[str] = field(default_factory=list)
    operation: str = "initial"
    prediction: dict | None = None
    slot_factor: str | None = None
    lineage: list[str] = field(default_factory=list)
    relation: str | None = None

    def as_dict(self):
        return asdict(self)


def validate(raw: dict, population: list[Candidate], cfg: Config,
             restructure: bool = False) -> dict:
    """Validate one GP-compiled expression; no free-form modules or definitions."""
    del restructure
    if not isinstance(raw, dict):
        raise ExpressionError("proposal must be an object")
    required = {"operation", "parents", "expression", "hypothesis",
                "target_metric", "relation"}
    if not required <= raw.keys():
        raise ExpressionError(f"missing proposal fields: {sorted(required - raw.keys())}")
    relation = raw["relation"]
    expected_operation = "condition" if relation in CONDITION_RELATIONS else "mutate"
    if relation not in RELATIONS or raw["operation"] != expected_operation:
        raise ExpressionError("operation and relation do not match the GP grammar")
    if not isinstance(raw["hypothesis"], str) or not raw["hypothesis"].strip():
        raise ExpressionError("supply a nonempty hypothesis")
    if raw["target_metric"] != cfg.primary_metric:
        raise ExpressionError("candidate must use the frozen primary metric")
    parents = raw["parents"]
    if (not isinstance(parents, list) or len(parents) != 1
            or not isinstance(parents[0], str)):
        raise ExpressionError("one parent ID is required")
    by_id = {item.id: item for item in population}
    if parents[0] not in by_id:
        raise ExpressionError("parent must be the assigned current factor")
    if raw.get("supplements") not in (None, []):
        raise ExpressionError("GP repairs cannot introduce free-form supplements")

    expression = raw["expression"]
    if not isinstance(expression, str):
        raise ExpressionError("expression must be a string")
    repair_steps = raw.get("repair_steps", 1)
    if (type(repair_steps) is not int or repair_steps < 0
            or repair_steps > cfg.max_repair_steps):
        raise ExpressionError("repair step count exceeds the configured limit")
    complexity = inspect(
        expression, {*cfg.factors, *cfg.features, *cfg.internal_terminal_names},
        cfg.total_budget, cfg.constants)
    parent = by_id[parents[0]]
    parent_tree = ast.dump(parse(parent.expanded), include_attributes=False)
    parent_occurrences = sum(
        ast.dump(node, include_attributes=False) == parent_tree
        for node in ast.walk(parse(expression)))
    if parent_occurrences != 1:
        raise ExpressionError("repair must preserve exactly one current expression")

    def repair_path_length(node: ast.AST) -> int | None:
        if ast.dump(node, include_attributes=False) == parent_tree:
            return 0
        for child in children(node):
            length = repair_path_length(child)
            if length is not None:
                return length + 1
        return None

    inferred_steps = repair_path_length(parse(expression))
    if inferred_steps != repair_steps:
        raise ExpressionError("declared repair step count does not match the expression")
    parent_factor_refs = {
        node.id for node in ast.walk(parse(parent.expanded))
        if isinstance(node, ast.Name) and node.id in cfg.factors}
    factor_refs = set(complexity["references"]) & set(cfg.factors)
    added_factor_refs = factor_refs - parent_factor_refs
    if len(added_factor_refs) > cfg.max_support_factors_per_repair:
        raise ExpressionError("repair exceeds the support-factor limit")
    gate_count = sum(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in {'gt', 'lt'}
        for node in ast.walk(parse(expression)))
    if gate_count > 1:
        raise ExpressionError("repair may contain at most one condition gate")
    if gate_count and relation not in CONDITION_RELATIONS:
        raise ExpressionError("the single condition gate must be the outer repair step")
    prediction = raw.get("prediction")
    if relation in CONDITION_RELATIONS:
        required_prediction = {"factor", "feature", "threshold", "direction"}
        if (not isinstance(prediction, dict)
                or not required_prediction <= prediction.keys()):
            raise ExpressionError("condition requires a complete prediction")
    if not relation_matches(relation, expression, prediction):
        raise ExpressionError("declared relation does not match expression root")
    if not set(complexity["references"]) & (
            set(cfg.factors) | cfg.internal_terminal_names):
        raise ExpressionError("repair must contain a base factor")
    if relation in CONDITION_RELATIONS:
        if prediction["factor"] != parent.slot_factor:
            raise ExpressionError("prediction must concern the assigned original factor")
        if prediction["feature"] not in cfg.features:
            raise ExpressionError("prediction feature is not available")
        if prediction["threshold"] not in cfg.condition_thresholds.get(prediction['feature'], cfg.constants):
            raise ExpressionError("prediction threshold is outside the constant grid")
        if prediction["direction"] not in {"higher", "lower"}:
            raise ExpressionError("prediction direction must be higher or lower")
    elif prediction is not None:
        raise ExpressionError("only condition repairs may declare a prediction")
    return {
        "expression": expression,
        "expanded": expression,
        "definitions": {},
        "complexity": complexity,
        "prediction": prediction,
        "canonical": canonical(expression),
    }
