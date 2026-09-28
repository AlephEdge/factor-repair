"""Protected residual genetic programming for market-state factor repairs.

The validated four-operation policy is an immutable base program::

    R0 = A * (1 + 0.5 * C0)

GP may only append a small residual multiplier::

    R = R0 * (1 + c * G)

where ``c`` is one of 0.0625, 0.125, or 0.25 and ``G`` is either the
protected condition ``C0`` itself or ``AND(C0, H)`` for one interpretable
atom ``H``.  The identity residual (``c=0``) compiles exactly to ``R0``.

Programs are *relative*: they never store ``C0``.  The runner binds the same
relative program to the protected condition that was actually available in
each historical quarter.  This prevents a candidate from replacing the
validated repair and makes fallback an exact structural invariant.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Callable, Iterable, Mapping

from factor_repair.expressions import Budget, inspect as inspect_expression

from .market_operator_gp import OperatorFitness
from .typed_repair_gp import DIRECTIONS, DEFAULT_FEATURES, DEFAULT_THRESHOLDS, GateAtom


RESIDUAL_MODES = ("identity", "incumbent", "and")
DEFAULT_RESIDUAL_INTENSITIES = (0.0625, 0.125, 0.25)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _number(value: float) -> str:
    if value == 0:
        return "0"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.12g}"


@dataclass(frozen=True)
class ResidualRepairProgram:
    """A relative residual AST that cannot alter the protected base."""

    mode: str
    intensity: float = 0.0
    companion: GateAtom | None = None
    source: str = "residual_typed_gp"
    lineage: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in RESIDUAL_MODES:
            raise ValueError(f"mode must be one of {RESIDUAL_MODES}")
        intensity = _finite(self.intensity, "intensity")
        if self.mode == "identity":
            if intensity != 0 or self.companion is not None:
                raise ValueError("identity residual requires c=0 and no companion")
        elif self.mode == "incumbent":
            if intensity <= 0 or self.companion is not None:
                raise ValueError("incumbent residual requires c>0 and no companion")
        elif intensity <= 0 or not isinstance(self.companion, GateAtom):
            raise ValueError("AND residual requires c>0 and one GateAtom companion")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        if (not isinstance(self.lineage, tuple)
                or any(not isinstance(item, str) for item in self.lineage)):
            raise ValueError("lineage must be a tuple of strings")
        object.__setattr__(self, "intensity", intensity)

    @classmethod
    def identity(cls, source: str = "protected_residual_identity") \
            -> "ResidualRepairProgram":
        return cls("identity", 0.0, None, source, ("identity:c0",))

    @property
    def canonical_key(self) -> tuple[Any, ...]:
        companion = (
            None if self.companion is None else self.companion.canonical_key)
        return ("residual_repair", self.mode, companion, self.intensity)

    @property
    def residual_atom_count(self) -> int:
        return 0 if self.mode == "identity" else (1 if self.mode == "incumbent" else 2)

    @property
    def node_count(self) -> int:
        return self.compiled_complexity(
            GateAtom("_protected_C0", "higher", 0))["nodes"]

    @property
    def depth(self) -> int:
        return self.compiled_complexity(
            GateAtom("_protected_C0", "higher", 0))["depth"]

    def compiled_complexity(self, incumbent: GateAtom) -> dict[str, int]:
        """Measure the bound formula with the production DSL parser.

        This deliberately does not infer cost from program shape.  In Python's
        AST, ``-0.5`` is a unary-minus node around a positive constant, and the
        expression budget must charge that real node and depth.
        """
        if not isinstance(incumbent, GateAtom):
            raise TypeError("incumbent must be one protected GateAtom")
        names = {"A", incumbent.feature}
        constants = [0.0, 0.5, 1.0, self.intensity]
        if self.companion is not None:
            names.add(self.companion.feature)
            constants.append(abs(self.companion.threshold))
        measured = inspect_expression(
            self.compile(incumbent, "A"), names,
            Budget(nodes=64, depth=16, constants=16),
            list(dict.fromkeys(constants)),
        )
        return {
            "nodes": int(measured["nodes"]),
            "depth": int(measured["depth"]),
            "constants": int(measured["constants"]),
        }

    @property
    def complexity(self) -> dict[str, int]:
        return {
            "nodes": self.node_count,
            "depth": self.depth,
            "residual_atoms": self.residual_atom_count,
            "extra_nodes_vs_protected": self.node_count - 9,
        }

    def residual_gate(self, incumbent: GateAtom) -> str:
        if not isinstance(incumbent, GateAtom):
            raise TypeError("incumbent must be one protected GateAtom")
        if self.mode == "identity":
            raise ValueError("identity residual has no residual gate")
        if self.mode == "incumbent":
            return incumbent.compile()
        assert self.companion is not None
        return f"({incumbent.compile()}) * ({self.companion.compile()})"

    def compile(self, incumbent: GateAtom, base: str = "A") -> str:
        if not isinstance(incumbent, GateAtom):
            raise TypeError("incumbent must be one protected GateAtom")
        if not isinstance(base, str) or not base.isidentifier():
            raise ValueError("base must be one immutable factor terminal")
        protected = f"({base}) * (1 + 0.5 * ({incumbent.compile()}))"
        if self.mode == "identity":
            return protected
        return (
            f"({protected}) * (1 + {_number(self.intensity)} * "
            f"({self.residual_gate(incumbent)}))"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "mode": self.mode,
            "intensity": self.intensity,
            "companion": (
                None if self.companion is None else self.companion.as_dict()),
            "source": self.source,
            "lineage": list(self.lineage),
            "complexity": self.complexity,
            "semantics": "relative_to_protected_quarter_condition",
        }


def deduplicate_programs(
    programs: Iterable[ResidualRepairProgram],
) -> list[ResidualRepairProgram]:
    result: list[ResidualRepairProgram] = []
    seen: set[tuple[Any, ...]] = set()
    for program in programs:
        if program.canonical_key not in seen:
            seen.add(program.canonical_key)
            result.append(program)
    return result


@dataclass(frozen=True)
class ResidualTypedSpace:
    features: tuple[str, ...] = DEFAULT_FEATURES
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    intensities: tuple[float, ...] = DEFAULT_RESIDUAL_INTENSITIES
    max_nodes: int = 22
    max_depth: int = 7
    max_residual_atoms: int = 2

    def __post_init__(self) -> None:
        features = tuple(dict.fromkeys(self.features))
        thresholds = tuple(sorted(dict.fromkeys(
            _finite(value, "threshold") for value in self.thresholds)))
        intensities = tuple(sorted(dict.fromkeys(
            _finite(value, "intensity") for value in self.intensities)))
        if (not features or any(not name.isidentifier() for name in features)
                or any(name not in features for name in DEFAULT_FEATURES)):
            raise ValueError("features must retain liquidity and volatility")
        if not thresholds or 0 not in thresholds:
            raise ValueError("thresholds must retain zero")
        if intensities != DEFAULT_RESIDUAL_INTENSITIES:
            raise ValueError(
                "the frozen first protocol uses c in {0.0625, 0.125, 0.25}")
        if self.max_nodes != 22 or self.max_depth != 7 \
                or self.max_residual_atoms != 2:
            raise ValueError("the frozen first protocol fixes the complexity caps")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "intensities", intensities)

    @staticmethod
    def identity() -> ResidualRepairProgram:
        return ResidualRepairProgram.identity()

    def atom_valid(self, atom: GateAtom) -> bool:
        return (atom.feature in self.features
                and atom.direction in DIRECTIONS
                and atom.threshold in self.thresholds)

    @staticmethod
    def _and_meaningful(incumbent: GateAtom, companion: GateAtom) -> bool:
        if companion == incumbent:
            return False
        if incumbent.feature != companion.feature:
            return True
        if incumbent.direction == companion.direction:
            # In the residual gate, a stricter same-direction H selects a
            # proper subset of C0 and is therefore meaningful.  A broader H
            # collapses AND(C0, H) back to C0 and only adds fake complexity.
            if incumbent.direction == "higher":
                return companion.threshold > incumbent.threshold
            return companion.threshold < incumbent.threshold
        higher = incumbent if incumbent.direction == "higher" else companion
        lower = incumbent if incumbent.direction == "lower" else companion
        return higher.threshold < lower.threshold

    def program_valid(self, program: ResidualRepairProgram,
                      incumbent: GateAtom) -> bool:
        if not isinstance(incumbent, GateAtom):
            return False
        if program.mode == "identity":
            return True
        if program.intensity not in self.intensities:
            return False
        if program.mode == "incumbent":
            measured = program.compiled_complexity(incumbent)
            return (measured["nodes"] <= self.max_nodes
                    and measured["depth"] <= self.max_depth)
        assert program.companion is not None
        measured = program.compiled_complexity(incumbent)
        return (
            self.atom_valid(program.companion)
            and self._and_meaningful(incumbent, program.companion)
            and measured["nodes"] <= self.max_nodes
            and measured["depth"] <= self.max_depth
            and program.residual_atom_count <= self.max_residual_atoms
        )

    def assert_program(self, program: ResidualRepairProgram,
                       incumbent: GateAtom) -> None:
        if not self.program_valid(program, incumbent):
            raise ValueError("program violates the protected residual grammar")

    def fixed_seeds(self) -> tuple[ResidualRepairProgram, ...]:
        return (
            self.identity(),
            *(ResidualRepairProgram(
                "incumbent", value, source="residual_fixed_seed",
                lineage=(f"seed:incumbent:c{value:g}",))
              for value in self.intensities),
        )

    def random_atom(self, incumbent: GateAtom,
                    rng: random.Random) -> GateAtom:
        atoms = [
            GateAtom(feature, direction, threshold)
            for feature in self.features
            for direction in DIRECTIONS
            for threshold in self.thresholds
        ]
        valid = [atom for atom in atoms if self._and_meaningful(incumbent, atom)]
        if not valid:
            raise ValueError("no valid AND companion exists")
        return rng.choice(valid)

    def _adjacent_intensity(self, value: float,
                            rng: random.Random) -> float:
        index = self.intensities.index(value)
        positions = [item for item in (index - 1, index + 1)
                     if 0 <= item < len(self.intensities)]
        return self.intensities[rng.choice(positions)] if positions else value

    def _mutate_companion(self, incumbent: GateAtom, companion: GateAtom,
                          rng: random.Random) -> GateAtom:
        atoms = [
            GateAtom(feature, direction, threshold)
            for feature in self.features
            for direction in DIRECTIONS
            for threshold in self.thresholds
        ]
        valid = [atom for atom in atoms
                 if atom != companion and self._and_meaningful(incumbent, atom)]
        return rng.choice(valid) if valid else companion

    def mutate(self, program: ResidualRepairProgram, incumbent: GateAtom,
               rng: random.Random) -> ResidualRepairProgram:
        self.assert_program(program, incumbent)
        if program.mode == "identity":
            return ResidualRepairProgram(
                "incumbent", rng.choice(self.intensities),
                source="residual_gp_mutation",
                lineage=program.lineage + ("mutation:activate_incumbent",))
        actions = ["intensity", "grow"] if program.mode == "incumbent" \
            else ["intensity", "companion", "prune"]
        rng.shuffle(actions)
        for action in actions:
            if action == "intensity":
                value = self._adjacent_intensity(program.intensity, rng)
                child = ResidualRepairProgram(
                    program.mode, value, program.companion,
                    "residual_gp_mutation",
                    program.lineage + (
                        f"mutation:intensity:{program.intensity:g}->{value:g}",))
            elif action == "grow":
                atom = self.random_atom(incumbent, rng)
                child = ResidualRepairProgram(
                    "and", program.intensity, atom,
                    "residual_gp_mutation",
                    program.lineage + (f"mutation:grow:{atom.canonical_key}",))
            elif action == "prune":
                child = ResidualRepairProgram(
                    "incumbent", program.intensity, None,
                    "residual_gp_mutation",
                    program.lineage + ("mutation:prune_to_incumbent",))
            else:
                assert program.companion is not None
                atom = self._mutate_companion(
                    incumbent, program.companion, rng)
                child = ResidualRepairProgram(
                    "and", program.intensity, atom,
                    "residual_gp_mutation",
                    program.lineage + (
                        f"mutation:companion:{atom.canonical_key}",))
            if (self.program_valid(child, incumbent)
                    and child.canonical_key != program.canonical_key):
                return child
        return program

    def crossover(self, left: ResidualRepairProgram,
                  right: ResidualRepairProgram,
                  incumbent: GateAtom,
                  rng: random.Random) -> ResidualRepairProgram:
        self.assert_program(left, incumbent)
        self.assert_program(right, incumbent)
        if left.mode == "identity" and right.mode == "identity":
            return left
        active = [item for item in (left, right) if item.mode != "identity"]
        structural = rng.choice(active)
        intensity = rng.choice(active).intensity
        companion = structural.companion
        if structural.mode == "and":
            donors = [item.companion for item in active
                      if item.mode == "and" and item.companion is not None]
            if donors:
                companion = rng.choice(donors)
        child = ResidualRepairProgram(
            structural.mode, intensity, companion,
            source="residual_gp_crossover",
            lineage=(
                *left.lineage[-2:], *right.lineage[-2:],
                "crossover:typed_residual_subtree",
            ),
        )
        return child if self.program_valid(child, incumbent) else left

    def reachable_program_count(self, incumbent: GateAtom) -> int:
        atoms = [
            GateAtom(feature, direction, threshold)
            for feature in self.features
            for direction in DIRECTIONS
            for threshold in self.thresholds
        ]
        companions = sum(
            self._and_meaningful(incumbent, atom) for atom in atoms)
        return 1 + len(self.intensities) * (1 + companions)


@dataclass(frozen=True)
class ResidualTypedGPConfig:
    population_size: int = 6
    generations: int = 5
    tournament_size: int = 3
    elite_size: int = 2
    crossover_probability: float = 0.8
    mutation_probability: float = 1.0
    complexity_penalty_per_extra_node: float = 0.0001
    min_raw_predicted_gain: float = 0.001
    min_win_rate: float = 2 / 3
    max_unique_evaluations: int = 12
    seed: int = 7

    def __post_init__(self) -> None:
        for name in ("population_size", "generations", "tournament_size",
                     "elite_size", "max_unique_evaluations", "seed"):
            if isinstance(getattr(self, name), bool) \
                    or not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if self.population_size < 4:
            raise ValueError("population must retain identity and three strengths")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament size must be within population")
        if not 1 <= self.elite_size < self.population_size:
            raise ValueError("elite size must be within population")
        if self.max_unique_evaluations < 4:
            raise ValueError("evaluation budget must cover the four fixed seeds")
        for name in ("crossover_probability", "mutation_probability",
                     "complexity_penalty_per_extra_node",
                     "min_raw_predicted_gain", "min_win_rate"):
            value = _finite(getattr(self, name), name)
            object.__setattr__(self, name, value)
        if not 0 <= self.crossover_probability <= 1 \
                or not 0 <= self.mutation_probability <= 1:
            raise ValueError("evolution probabilities must be in [0, 1]")
        if self.complexity_penalty_per_extra_node < 0:
            raise ValueError("complexity penalty must be nonnegative")
        if self.min_raw_predicted_gain != 0.001:
            raise ValueError("the frozen deployment gate is exactly 10bp")
        if not math.isclose(self.min_win_rate, 2 / 3):
            raise ValueError("the frozen deployment gate requires at least 2/3 wins")


@dataclass(frozen=True)
class ResidualScore:
    raw: OperatorFitness
    adjusted_objective: float
    complexity_charge: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw.as_dict(),
            "adjusted_objective": self.adjusted_objective,
            "complexity_charge": self.complexity_charge,
        }


@dataclass(frozen=True)
class ResidualEvaluationLog:
    generation: int
    program: ResidualRepairProgram
    status: str
    score: ResidualScore | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "program": self.program.as_dict(),
            "status": self.status,
            "score": None if self.score is None else self.score.as_dict(),
            "error": self.error,
        }


@dataclass(frozen=True)
class ResidualGenerationLog:
    generation: int
    population_size: int
    valid_count: int
    failed_count: int
    unevaluated_count: int
    attempted_unique_count: int
    identity_retained: bool
    best_program: ResidualRepairProgram | None
    best_adjusted_objective: float | None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["best_program"] = (
            None if self.best_program is None else self.best_program.as_dict())
        return result


@dataclass(frozen=True)
class ResidualSearchResult:
    selected: ResidualRepairProgram
    selected_score: ResidualScore | None
    improved: bool
    fallback_reason: str | None
    reachable_programs: int
    attempted_unique_count: int
    generations: tuple[ResidualGenerationLog, ...]
    evaluations: tuple[ResidualEvaluationLog, ...]


ProgramEvaluator = Callable[[ResidualRepairProgram], float | OperatorFitness]


class ProtectedResidualTypedGP:
    """Non-enumerative GP whose identity is the protected four-op formula."""

    def __init__(self, config: ResidualTypedGPConfig | None = None,
                 space: ResidualTypedSpace | None = None):
        self.config = config or ResidualTypedGPConfig()
        self.space = space or ResidualTypedSpace()

    @staticmethod
    def _fitness(value: float | OperatorFitness) -> OperatorFitness:
        return value if isinstance(value, OperatorFitness) \
            else OperatorFitness(_finite(value, "objective"))

    def _score(self, program: ResidualRepairProgram,
               incumbent: GateAtom,
               value: float | OperatorFitness) -> ResidualScore:
        raw = self._fitness(value)
        measured = program.compiled_complexity(incumbent)
        charge = (self.config.complexity_penalty_per_extra_node
                  * max(0, measured["nodes"] - 9))
        return ResidualScore(raw, raw.objective - charge, charge)

    def _initial_population(self) -> list[ResidualRepairProgram]:
        # No AND tree is injected.  Every AND in the log must be created by a
        # typed mutation/crossover after generation zero.
        return list(self.space.fixed_seeds())

    @staticmethod
    def _rank_key(program: ResidualRepairProgram,
                  scores: Mapping[tuple[Any, ...], ResidualScore]) \
            -> tuple[float, int, float]:
        score = scores[program.canonical_key]
        return (score.adjusted_objective, -program.node_count,
                score.raw.objective)

    def _tournament(self, population: list[ResidualRepairProgram],
                    scores: Mapping[tuple[Any, ...], ResidualScore],
                    rng: random.Random) -> ResidualRepairProgram:
        valid = [item for item in population if item.canonical_key in scores]
        choices = [rng.choice(valid) for _ in range(self.config.tournament_size)]
        return max(choices, key=lambda item: self._rank_key(item, scores))

    def _next_population(
        self,
        population: list[ResidualRepairProgram],
        incumbent: GateAtom,
        scores: Mapping[tuple[Any, ...], ResidualScore],
        rng: random.Random,
    ) -> list[ResidualRepairProgram]:
        identity = self.space.identity()
        valid = [item for item in population if item.canonical_key in scores]
        ranked = sorted(valid,
                        key=lambda item: self._rank_key(item, scores),
                        reverse=True)
        result = deduplicate_programs([
            identity, *ranked[:self.config.elite_size]])
        attempts = 0
        while len(result) < self.config.population_size and valid \
                and attempts < self.config.population_size * 80:
            attempts += 1
            left = self._tournament(population, scores, rng)
            child = left
            if rng.random() < self.config.crossover_probability:
                child = self.space.crossover(
                    left, self._tournament(population, scores, rng),
                    incumbent, rng)
            if rng.random() < self.config.mutation_probability:
                child = self.space.mutate(child, incumbent, rng)
            result = deduplicate_programs([*result, child])
        return result

    def search(self, incumbent: GateAtom,
               evaluator: ProgramEvaluator) -> ResidualSearchResult:
        if not isinstance(incumbent, GateAtom):
            raise TypeError("protected incumbent must be one GateAtom")
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        reachable = self.space.reachable_program_count(incumbent)
        if self.config.max_unique_evaluations >= reachable:
            raise ValueError(
                "evaluation budget must be smaller than reachable space")
        rng = random.Random(self.config.seed)
        population = self._initial_population()
        scores: dict[tuple[Any, ...], ResidualScore] = {}
        failures: dict[tuple[Any, ...], str] = {}
        evaluations: list[ResidualEvaluationLog] = []
        generations: list[ResidualGenerationLog] = []

        def evaluate_generation(generation: int) -> None:
            for program in population:
                key = program.canonical_key
                if key in scores or key in failures:
                    continue
                if len(scores) + len(failures) >= \
                        self.config.max_unique_evaluations:
                    break
                try:
                    score = self._score(program, incumbent, evaluator(program))
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    failures[key] = message
                    evaluations.append(ResidualEvaluationLog(
                        generation, program, "failed", error=message))
                else:
                    scores[key] = score
                    evaluations.append(ResidualEvaluationLog(
                        generation, program, "valid", score=score))
            valid = [item for item in population
                     if item.canonical_key in scores]
            best = max(valid,
                       key=lambda item: self._rank_key(item, scores),
                       default=None)
            generations.append(ResidualGenerationLog(
                generation, len(population), len(valid),
                sum(item.canonical_key in failures for item in population),
                sum(item.canonical_key not in scores
                    and item.canonical_key not in failures
                    for item in population),
                len(scores) + len(failures),
                any(item.mode == "identity" for item in population),
                best,
                None if best is None
                else scores[best.canonical_key].adjusted_objective,
            ))

        evaluate_generation(0)
        for generation in range(1, self.config.generations + 1):
            if len(scores) + len(failures) >= \
                    self.config.max_unique_evaluations:
                break
            population = self._next_population(
                population, incumbent, scores, rng)
            evaluate_generation(generation)

        identity = self.space.identity()
        identity_score = scores.get(identity.canonical_key)
        if identity_score is None:
            return ResidualSearchResult(
                identity, None, False, "identity_evaluation_failed",
                reachable, len(scores) + len(failures),
                tuple(generations), tuple(evaluations))

        qualified: list[tuple[ResidualRepairProgram, ResidualScore]] = []
        for item in evaluations:
            if item.status != "valid" or item.program.mode == "identity" \
                    or item.score is None:
                continue
            metrics = item.score.raw.metrics
            raw_mean = float(metrics.get(
                "recent_mean_paired_delta", item.score.raw.objective))
            win_rate = float(metrics.get("win_rate", 0.0))
            if (raw_mean >= self.config.min_raw_predicted_gain
                    and win_rate >= self.config.min_win_rate
                    and item.score.raw.objective > 0
                    and item.score.adjusted_objective > 0):
                qualified.append((item.program, item.score))
        if not qualified:
            return ResidualSearchResult(
                identity, identity_score, False, "no_robust_residual_gain",
                reachable, len(scores) + len(failures),
                tuple(generations), tuple(evaluations))
        best, score = max(
            qualified,
            key=lambda pair: (
                pair[1].adjusted_objective,
                -pair[0].node_count,
                pair[1].raw.objective,
            ),
        )
        return ResidualSearchResult(
            best, score, True, None, reachable,
            len(scores) + len(failures), tuple(generations),
            tuple(evaluations))
