"""Strongly typed GP for small, protected market-repair programs.

This is genetic *programming*, rather than a grid or genetic algorithm over a
fixed parameter vector.  Program shape evolves between a single Boolean gate
and a two-atom Boolean tree.  The factor itself is an immutable typed terminal
and appears exactly once in the fixed outer skeleton::

    A * (1 + c * Condition)

``Condition`` is one of::

    Atom
    AND(Atom, Atom)
    OR(Atom, Atom)

Every binary condition must retain the current incumbent atom.  GP can thus
extend a validated repair with one additional interpretable condition, but it
cannot invent factor arithmetic, replace the factor, or grow an unconstrained
alpha expression.  The current program is retained in every generation and is
returned unchanged after evaluation failure or insufficient improvement.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from numbers import Real
from typing import Any, Callable, Iterable, Mapping, TypeAlias

from .market_operator_gp import OperatorFitness


DIRECTIONS = ("higher", "lower")
BOOLEAN_OPERATORS = ("and", "or")
DEFAULT_FEATURES = ("liquidity", "volatility")
DEFAULT_THRESHOLDS = (-0.5, 0.0, 0.5)
DEFAULT_INTENSITIES = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)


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
class GateAtom:
    """A typed Boolean terminal over one observable market feature."""

    feature: str
    direction: str
    threshold: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.feature, str) or not self.feature.isidentifier():
            raise ValueError("feature must be a valid symbol")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        object.__setattr__(
            self, "threshold", _finite(self.threshold, "threshold"))

    @property
    def canonical_key(self) -> tuple[Any, ...]:
        return ("atom", self.feature, self.direction, self.threshold)

    @property
    def node_count(self) -> int:
        return 3  # gt/lt call, feature terminal, threshold terminal

    @property
    def depth(self) -> int:
        return 2

    def compile(self) -> str:
        gate = "gt" if self.direction == "higher" else "lt"
        return f"{gate}({self.feature}, {_number(self.threshold)})"

    def as_dict(self) -> dict[str, Any]:
        return {"type": "atom", **asdict(self)}


@dataclass(frozen=True)
class BinaryGate:
    """A Boolean root whose two children are gate atoms."""

    operator: str
    left: GateAtom
    right: GateAtom

    def __post_init__(self) -> None:
        if self.operator not in BOOLEAN_OPERATORS:
            raise ValueError(f"operator must be one of {BOOLEAN_OPERATORS}")
        if not isinstance(self.left, GateAtom) or not isinstance(self.right, GateAtom):
            raise TypeError("binary gate children must be GateAtom terminals")
        if self.left == self.right:
            raise ValueError("binary gate requires two distinct atoms")
        if self.right.canonical_key < self.left.canonical_key:
            left, right = self.right, self.left
            object.__setattr__(self, "left", left)
            object.__setattr__(self, "right", right)

    @property
    def canonical_key(self) -> tuple[Any, ...]:
        return (self.operator, self.left.canonical_key, self.right.canonical_key)

    @property
    def atoms(self) -> tuple[GateAtom, GateAtom]:
        return (self.left, self.right)

    @property
    def node_count(self) -> int:
        # AND compiles to g1*g2. OR compiles to gt(g1+g2, 0).
        return 7 if self.operator == "and" else 9

    @property
    def depth(self) -> int:
        return 3 if self.operator == "and" else 4

    def compile(self) -> str:
        left, right = self.left.compile(), self.right.compile()
        if self.operator == "and":
            return f"({left}) * ({right})"
        return f"gt(({left}) + ({right}), 0)"

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.operator,
            "left": self.left.as_dict(),
            "right": self.right.as_dict(),
        }


Condition: TypeAlias = GateAtom | BinaryGate


def condition_atoms(condition: Condition) -> tuple[GateAtom, ...]:
    return (condition,) if isinstance(condition, GateAtom) else condition.atoms


@dataclass(frozen=True)
class SoftRepairProgram:
    """A bounded repair AST with immutable factor skeleton."""

    condition: Condition
    intensity: float
    source: str = "typed_gp"
    lineage: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.condition, (GateAtom, BinaryGate)):
            raise TypeError("condition must be GateAtom or BinaryGate")
        intensity = _finite(self.intensity, "intensity")
        if intensity <= 0:
            raise ValueError("intensity must be positive")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        if (not isinstance(self.lineage, tuple)
                or any(not isinstance(item, str) for item in self.lineage)):
            raise ValueError("lineage must be a tuple of strings")
        object.__setattr__(self, "intensity", intensity)

    @property
    def canonical_key(self) -> tuple[Any, ...]:
        return ("soft_repair", self.condition.canonical_key, self.intensity)

    @property
    def atom_count(self) -> int:
        return len(condition_atoms(self.condition))

    @property
    def node_count(self) -> int:
        # mul(A, add(1, mul(c, Condition))) adds six nodes.
        return 6 + self.condition.node_count

    @property
    def depth(self) -> int:
        # Condition begins three levels below the outer multiplication.
        return 3 + self.condition.depth

    @property
    def complexity(self) -> dict[str, int]:
        return {
            "nodes": self.node_count,
            "depth": self.depth,
            "atoms": self.atom_count,
        }

    def compile(self, base: str = "A") -> str:
        if not isinstance(base, str) or not base.isidentifier():
            raise ValueError(
                "base must be one immutable factor terminal, not an expression")
        return (
            f"({base}) * (1 + {_number(self.intensity)} * "
            f"({self.condition.compile()}))"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "condition": self.condition.as_dict(),
            "intensity": self.intensity,
            "source": self.source,
            "lineage": list(self.lineage),
            "complexity": self.complexity,
            "expression": self.compile(),
        }


def deduplicate_programs(
    programs: Iterable[SoftRepairProgram],
) -> list[SoftRepairProgram]:
    result: list[SoftRepairProgram] = []
    seen: set[tuple[Any, ...]] = set()
    for program in programs:
        if program.canonical_key not in seen:
            seen.add(program.canonical_key)
            result.append(program)
    return result


@dataclass(frozen=True)
class TypedRepairSpace:
    features: tuple[str, ...] = DEFAULT_FEATURES
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    intensities: tuple[float, ...] = DEFAULT_INTENSITIES
    max_nodes: int = 15
    max_depth: int = 7
    max_atoms: int = 2

    def __post_init__(self) -> None:
        features = tuple(dict.fromkeys(self.features))
        thresholds = tuple(sorted(dict.fromkeys(
            _finite(value, "threshold") for value in self.thresholds)))
        intensities = tuple(sorted(dict.fromkeys(
            _finite(value, "intensity") for value in self.intensities)))
        if (not features or any(not name.isidentifier() for name in features)
                or any(name not in features for name in DEFAULT_FEATURES)):
            raise ValueError(
                "features must be valid and retain liquidity and volatility")
        if not thresholds or 0 not in thresholds:
            raise ValueError("thresholds must retain zero")
        if (not intensities or any(value <= 0 for value in intensities)
                or 0.5 not in intensities):
            raise ValueError("intensities must be positive and retain 0.5")
        if self.max_atoms != 2:
            raise ValueError("the first protocol fixes max_atoms at two")
        if self.max_nodes < 15 or self.max_depth < 7:
            raise ValueError("budgets must admit one OR repair program")
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "thresholds", thresholds)
        object.__setattr__(self, "intensities", intensities)

    def fixed_seeds(self) -> tuple[SoftRepairProgram, ...]:
        return tuple(
            SoftRepairProgram(
                GateAtom(feature, direction, 0), 0.5,
                source="protected_seed",
                lineage=(f"seed:{feature}:{direction}:t0:c0.5",),
            )
            for feature in DEFAULT_FEATURES
            for direction in DIRECTIONS
        )

    def atom_valid(self, atom: GateAtom) -> bool:
        return (atom.feature in self.features
                and atom.direction in DIRECTIONS
                and atom.threshold in self.thresholds)

    @staticmethod
    def _binary_meaningful(binary: BinaryGate) -> bool:
        left, right = binary.atoms
        if left.feature != right.feature:
            return True
        # Same-direction bounds reduce exactly to one atom and are therefore
        # rejected rather than charging for fake complexity.
        if left.direction == right.direction:
            return False
        higher = left if left.direction == "higher" else right
        lower = left if left.direction == "lower" else right
        if binary.operator == "and":
            # x > high AND x < low must define a nonempty interval.
            return higher.threshold < lower.threshold
        # x > high OR x < low is tautological when the intervals overlap.
        return higher.threshold >= lower.threshold

    def condition_valid(self, condition: Condition,
                        incumbent_atom: GateAtom | None = None) -> bool:
        atoms = condition_atoms(condition)
        if len(atoms) > self.max_atoms or not all(
                self.atom_valid(atom) for atom in atoms):
            return False
        if isinstance(condition, BinaryGate):
            if incumbent_atom is None or incumbent_atom not in atoms:
                return False
            if not self._binary_meaningful(condition):
                return False
        return True

    def program_valid(self, program: SoftRepairProgram,
                      incumbent_atom: GateAtom | None = None) -> bool:
        return (
            program.intensity in self.intensities
            and self.condition_valid(program.condition, incumbent_atom)
            and program.node_count <= self.max_nodes
            and program.depth <= self.max_depth
            and program.atom_count <= self.max_atoms
        )

    def assert_program(self, program: SoftRepairProgram,
                       incumbent_atom: GateAtom | None = None) -> None:
        if not self.program_valid(program, incumbent_atom):
            raise ValueError("program violates typed grammar or complexity budget")

    def random_atom(self, rng: random.Random) -> GateAtom:
        return GateAtom(
            rng.choice(self.features), rng.choice(DIRECTIONS),
            rng.choice(self.thresholds))

    def random_single(self, rng: random.Random,
                      source: str = "typed_random_single") -> SoftRepairProgram:
        return SoftRepairProgram(
            self.random_atom(rng), rng.choice(self.intensities), source,
            ("initialization:random_single",))

    def incumbent_local_seeds(
        self, incumbent: SoftRepairProgram,
    ) -> tuple[SoftRepairProgram, ...]:
        """Deterministic one-gene neighbors of the validated simple gate.

        Thresholds are absolute condition thresholds.  Consequently, for a
        ``higher`` gate a larger threshold is narrower, while for a ``lower``
        gate a smaller threshold is narrower.  Both adjacent raw thresholds
        are included, so the initialization covers narrower and wider
        selectivity without encoding direction incorrectly.
        """
        if not isinstance(incumbent.condition, GateAtom):
            raise ValueError("local seeds require one incumbent atom")
        atom = incumbent.condition
        if incumbent.intensity not in self.intensities \
                or atom.threshold not in self.thresholds:
            raise ValueError("incumbent is outside the configured local grid")
        programs: list[SoftRepairProgram] = []
        intensity_index = self.intensities.index(incumbent.intensity)
        for position in (intensity_index - 1, intensity_index + 1):
            if 0 <= position < len(self.intensities):
                value = self.intensities[position]
                programs.append(SoftRepairProgram(
                    atom, value, source="typed_local_seed",
                    lineage=incumbent.lineage + (
                        f"local_seed:intensity:{incumbent.intensity}->{value}",),
                ))
        threshold_index = self.thresholds.index(atom.threshold)
        for position in (threshold_index - 1, threshold_index + 1):
            if 0 <= position < len(self.thresholds):
                value = self.thresholds[position]
                changed = GateAtom(atom.feature, atom.direction, value)
                selectivity = (
                    "narrower"
                    if ((atom.direction == "higher" and value > atom.threshold)
                        or (atom.direction == "lower" and value < atom.threshold))
                    else "wider"
                )
                programs.append(SoftRepairProgram(
                    changed, incumbent.intensity,
                    source="typed_local_seed",
                    lineage=incumbent.lineage + (
                        f"local_seed:threshold:{atom.threshold}->{value}:"
                        f"{selectivity}",),
                ))
        return tuple(programs)

    def _adjacent_intensity(self, value: float,
                            rng: random.Random) -> float:
        index = self.intensities.index(value)
        choices = [position for position in (index - 1, index + 1)
                   if 0 <= position < len(self.intensities)]
        return self.intensities[rng.choice(choices)] if choices else value

    def _mutate_atom(self, atom: GateAtom,
                     rng: random.Random) -> tuple[GateAtom, str]:
        fields = ["direction"]
        if len(self.features) > 1:
            fields.append("feature")
        if len(self.thresholds) > 1:
            fields.append("threshold")
        field_name = rng.choice(fields)
        if field_name == "direction":
            child = GateAtom(
                atom.feature,
                "lower" if atom.direction == "higher" else "higher",
                atom.threshold)
        elif field_name == "feature":
            child = GateAtom(
                rng.choice([name for name in self.features
                            if name != atom.feature]),
                atom.direction, atom.threshold)
        else:
            index = self.thresholds.index(atom.threshold)
            neighbors = [position for position in (index - 1, index + 1)
                         if 0 <= position < len(self.thresholds)]
            child = GateAtom(
                atom.feature, atom.direction,
                self.thresholds[rng.choice(neighbors)])
        return child, f"atom_{field_name}:{atom.canonical_key}->{child.canonical_key}"

    def _grow(self, program: SoftRepairProgram,
              incumbent_atom: GateAtom,
              rng: random.Random) -> SoftRepairProgram | None:
        # When a useful non-incumbent single gate is selected, structural
        # mutation first tries to attach that exact subtree to the incumbent.
        # Random companions are only subsequent diversity attempts.
        preferred = (
            [program.condition]
            if isinstance(program.condition, GateAtom)
            and program.condition != incumbent_atom else [])
        companions = [*preferred, *(self.random_atom(rng) for _ in range(40))]
        for companion in companions:
            if companion == incumbent_atom:
                continue
            try:
                condition = BinaryGate(
                    rng.choice(BOOLEAN_OPERATORS), incumbent_atom, companion)
            except ValueError:
                continue
            child = SoftRepairProgram(
                condition, program.intensity, source="typed_gp_mutation",
                lineage=program.lineage + (
                    f"mutation:grow:{condition.canonical_key}",),
            )
            if self.program_valid(child, incumbent_atom):
                return child
        return None

    def mutate(self, program: SoftRepairProgram,
               incumbent_atom: GateAtom,
               rng: random.Random) -> SoftRepairProgram:
        self.assert_program(program, incumbent_atom)
        actions = ["intensity"]
        if isinstance(program.condition, GateAtom):
            actions.extend(("atom", "grow"))
        else:
            actions.extend(("companion", "operator", "prune"))

        # Try alternative mutation types when one creates a redundant,
        # contradictory, or over-budget tree.
        rng.shuffle(actions)
        for action in actions:
            if action == "intensity":
                value = self._adjacent_intensity(program.intensity, rng)
                child = SoftRepairProgram(
                    program.condition, value, "typed_gp_mutation",
                    program.lineage + (
                        f"mutation:intensity:{program.intensity}->{value}",),
                )
            elif action == "atom":
                atom, detail = self._mutate_atom(program.condition, rng)
                child = SoftRepairProgram(
                    atom, program.intensity, "typed_gp_mutation",
                    program.lineage + (f"mutation:{detail}",))
            elif action == "grow":
                grown = self._grow(program, incumbent_atom, rng)
                if grown is None:
                    continue
                child = grown
            elif action == "operator":
                condition = BinaryGate(
                    "or" if program.condition.operator == "and" else "and",
                    *program.condition.atoms)
                child = SoftRepairProgram(
                    condition, program.intensity, "typed_gp_mutation",
                    program.lineage + (
                        f"mutation:boolean_operator:{condition.operator}",),
                )
            elif action == "prune":
                atom = rng.choice(program.condition.atoms)
                child = SoftRepairProgram(
                    atom, program.intensity, "typed_gp_mutation",
                    program.lineage + (
                        f"mutation:prune:{atom.canonical_key}",),
                )
            else:
                companion = next(
                    atom for atom in program.condition.atoms
                    if atom != incumbent_atom)
                replacement, detail = self._mutate_atom(companion, rng)
                try:
                    condition = BinaryGate(
                        program.condition.operator,
                        incumbent_atom, replacement)
                except ValueError:
                    continue
                child = SoftRepairProgram(
                    condition, program.intensity, "typed_gp_mutation",
                    program.lineage + (f"mutation:companion:{detail}",),
                )
            if self.program_valid(child, incumbent_atom) \
                    and child.canonical_key != program.canonical_key:
                return child
        return program

    @staticmethod
    def _companion(condition: Condition,
                   incumbent_atom: GateAtom) -> GateAtom | None:
        if isinstance(condition, GateAtom):
            return None if condition == incumbent_atom else condition
        return next((atom for atom in condition.atoms
                     if atom != incumbent_atom), None)

    def crossover(self, left: SoftRepairProgram,
                  right: SoftRepairProgram,
                  incumbent_atom: GateAtom,
                  rng: random.Random) -> SoftRepairProgram:
        """Typed subtree crossover; the immutable A terminal is unreachable."""
        self.assert_program(left, incumbent_atom)
        self.assert_program(right, incumbent_atom)
        modes = ["scalar", "condition_root", "condition_atom"]
        rng.shuffle(modes)
        for mode in modes:
            if mode == "scalar":
                condition, intensity = left.condition, right.intensity
            elif mode == "condition_root":
                condition, intensity = right.condition, left.intensity
            else:
                donors = [
                    atom for atom in condition_atoms(right.condition)
                    if atom != incumbent_atom
                ]
                if not donors:
                    continue
                donor = rng.choice(donors)
                operator = (
                    left.condition.operator
                    if isinstance(left.condition, BinaryGate)
                    else rng.choice(BOOLEAN_OPERATORS))
                try:
                    condition = BinaryGate(operator, incumbent_atom, donor)
                except ValueError:
                    continue
                intensity = left.intensity
            child = SoftRepairProgram(
                condition, intensity, source="typed_gp_crossover",
                lineage=(
                    *left.lineage[-2:], *right.lineage[-2:],
                    f"crossover:{mode}",
                ),
            )
            if self.program_valid(child, incumbent_atom):
                return child
        return left

    def reachable_program_count(self, incumbent_atom: GateAtom) -> int:
        """Count for audit only; search never materializes this space."""
        atoms = [
            GateAtom(feature, direction, threshold)
            for feature in self.features
            for direction in DIRECTIONS
            for threshold in self.thresholds
        ]
        single = len(atoms) * len(self.intensities)
        binary_conditions = 0
        for atom in atoms:
            if atom == incumbent_atom:
                continue
            for operator in BOOLEAN_OPERATORS:
                try:
                    condition = BinaryGate(operator, incumbent_atom, atom)
                except ValueError:
                    continue
                if self.condition_valid(condition, incumbent_atom):
                    binary_conditions += 1
        return single + binary_conditions * len(self.intensities)


@dataclass(frozen=True)
class TypedRepairGPConfig:
    population_size: int = 10
    generations: int = 5
    tournament_size: int = 3
    elite_size: int = 2
    crossover_probability: float = 0.8
    mutation_probability: float = 0.8
    complexity_penalty_per_node: float = 0.0001
    min_improvement: float = 0.0
    max_unique_evaluations: int = 24
    seed: int = 7

    def __post_init__(self) -> None:
        for name in ("population_size", "generations", "tournament_size",
                     "elite_size", "max_unique_evaluations", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.population_size < 5:
            raise ValueError("population must fit the four seeds and incumbent")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be within population")
        if not 1 <= self.elite_size < self.population_size:
            raise ValueError("elite_size must be in [1, population_size)")
        if self.max_unique_evaluations < self.population_size:
            raise ValueError("evaluation budget must cover initial population")
        for name in ("crossover_probability", "mutation_probability"):
            value = _finite(getattr(self, name), name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        penalty = _finite(
            self.complexity_penalty_per_node,
            "complexity_penalty_per_node")
        improvement = _finite(self.min_improvement, "min_improvement")
        if penalty < 0 or improvement < 0:
            raise ValueError("penalty and minimum improvement must be nonnegative")
        object.__setattr__(self, "complexity_penalty_per_node", penalty)
        object.__setattr__(self, "min_improvement", improvement)


@dataclass(frozen=True)
class TypedScore:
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
class TypedEvaluationLog:
    generation: int
    program: SoftRepairProgram
    status: str
    score: TypedScore | None = None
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
class TypedGenerationLog:
    generation: int
    population_size: int
    valid_count: int
    failed_count: int
    unevaluated_count: int
    attempted_unique_count: int
    incumbent_retained: bool
    best_program: SoftRepairProgram | None
    best_adjusted_objective: float | None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["best_program"] = (
            None if self.best_program is None else self.best_program.as_dict())
        return result


@dataclass(frozen=True)
class TypedRepairSearchResult:
    incumbent: SoftRepairProgram | None
    selected: SoftRepairProgram | None
    incumbent_score: TypedScore | None
    selected_score: TypedScore | None
    improved: bool
    fallback_reason: str | None
    reachable_programs: int
    attempted_unique_count: int
    generations: tuple[TypedGenerationLog, ...]
    evaluations: tuple[TypedEvaluationLog, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "incumbent": (
                None if self.incumbent is None else self.incumbent.as_dict()),
            "selected": (
                None if self.selected is None else self.selected.as_dict()),
            "incumbent_score": (
                None if self.incumbent_score is None
                else self.incumbent_score.as_dict()),
            "selected_score": (
                None if self.selected_score is None
                else self.selected_score.as_dict()),
            "improved": self.improved,
            "fallback_reason": self.fallback_reason,
            "reachable_programs": self.reachable_programs,
            "attempted_unique_count": self.attempted_unique_count,
            "generations": [item.as_dict() for item in self.generations],
            "evaluations": [item.as_dict() for item in self.evaluations],
        }


ProgramEvaluator = Callable[[SoftRepairProgram], float | OperatorFitness]


class ProtectedTypedRepairGP:
    """Non-enumerative, protected GP over small repair ASTs."""

    def __init__(self, config: TypedRepairGPConfig | None = None,
                 space: TypedRepairSpace | None = None):
        self.config = config or TypedRepairGPConfig()
        self.space = space or TypedRepairSpace()

    @staticmethod
    def _fitness(value: float | OperatorFitness) -> OperatorFitness:
        if isinstance(value, OperatorFitness):
            return value
        return OperatorFitness(_finite(value, "objective"))

    def _score(self, program: SoftRepairProgram,
               incumbent: SoftRepairProgram,
               value: float | OperatorFitness) -> TypedScore:
        raw = self._fitness(value)
        extra_nodes = max(0, program.node_count - incumbent.node_count)
        charge = self.config.complexity_penalty_per_node * extra_nodes
        return TypedScore(raw, raw.objective - charge, charge)

    def _initial_population(
        self, incumbent: SoftRepairProgram,
        rng: random.Random,
    ) -> list[SoftRepairProgram]:
        # Only single-gate programs are initialized.  Every binary tree seen in
        # later logs was therefore produced by GP structure operations.
        population = deduplicate_programs([
            incumbent,
            *self.space.fixed_seeds(),
            *self.space.incumbent_local_seeds(incumbent),
        ])
        attempts = 0
        while len(population) < self.config.population_size \
                and attempts < self.config.population_size * 40:
            attempts += 1
            population = deduplicate_programs([
                *population, self.space.random_single(rng)])
        return population

    @staticmethod
    def _rank_key(program: SoftRepairProgram,
                  scores: Mapping[tuple[Any, ...], TypedScore]) \
            -> tuple[float, int, int, float]:
        score = scores[program.canonical_key]
        # Adjusted payoff first; exact ties prefer fewer nodes and shallower AST.
        return (
            score.adjusted_objective,
            -program.node_count,
            -program.depth,
            score.raw.objective,
        )

    def _tournament(
        self, population: list[SoftRepairProgram],
        scores: Mapping[tuple[Any, ...], TypedScore],
        rng: random.Random,
    ) -> SoftRepairProgram:
        valid = [item for item in population if item.canonical_key in scores]
        if not valid:
            raise ValueError("no valid tournament candidates")
        choices = [rng.choice(valid) for _ in range(self.config.tournament_size)]
        return max(choices, key=lambda item: self._rank_key(item, scores))

    def _next_population(
        self, population: list[SoftRepairProgram],
        incumbent: SoftRepairProgram,
        scores: Mapping[tuple[Any, ...], TypedScore],
        rng: random.Random,
    ) -> list[SoftRepairProgram]:
        incumbent_atom = incumbent.condition
        assert isinstance(incumbent_atom, GateAtom)
        valid = [item for item in population if item.canonical_key in scores]
        ranked = sorted(
            valid, key=lambda item: self._rank_key(item, scores), reverse=True)
        result = deduplicate_programs([
            incumbent, *ranked[:self.config.elite_size]])
        attempts = 0
        while len(result) < self.config.population_size and valid \
                and attempts < self.config.population_size * 60:
            attempts += 1
            parent = self._tournament(population, scores, rng)
            child = parent
            if rng.random() < self.config.crossover_probability:
                child = self.space.crossover(
                    parent, self._tournament(population, scores, rng),
                    incumbent_atom, rng)
            if rng.random() < self.config.mutation_probability:
                child = self.space.mutate(child, incumbent_atom, rng)
            result = deduplicate_programs([*result, child])
        # Stochastic diversity adds only single gates.  It cannot bypass GP and
        # inject a binary structure directly.
        attempts = 0
        while len(result) < self.config.population_size \
                and attempts < self.config.population_size * 40:
            attempts += 1
            result = deduplicate_programs([
                *result, self.space.random_single(rng,
                    source="typed_random_diversity")])
        return result

    def search(self, incumbent: SoftRepairProgram | None,
               evaluator: ProgramEvaluator) -> TypedRepairSearchResult:
        if incumbent is None:
            return TypedRepairSearchResult(
                None, None, None, None, False, "identity_has_no_gate",
                0, 0, (), ())
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        if not isinstance(incumbent.condition, GateAtom):
            raise ValueError("protected incumbent must be one simple gate")
        protected_keys = {
            seed.canonical_key for seed in self.space.fixed_seeds()}
        if incumbent.canonical_key not in protected_keys:
            raise ValueError("incumbent must be one of the four frozen pilot seeds")
        incumbent_atom = incumbent.condition
        self.space.assert_program(incumbent, incumbent_atom)
        reachable = self.space.reachable_program_count(incumbent_atom)
        if self.config.max_unique_evaluations >= reachable:
            raise ValueError(
                "evaluation budget must be smaller than the reachable program space")

        rng = random.Random(self.config.seed)
        population = self._initial_population(incumbent, rng)
        scores: dict[tuple[Any, ...], TypedScore] = {}
        failures: dict[tuple[Any, ...], str] = {}
        evaluations: list[TypedEvaluationLog] = []
        generations: list[TypedGenerationLog] = []

        def evaluate_generation(generation: int) -> None:
            for program in population:
                key = program.canonical_key
                if key in scores or key in failures:
                    continue
                if len(scores) + len(failures) >= \
                        self.config.max_unique_evaluations:
                    break
                try:
                    score = self._score(
                        program, incumbent, evaluator(program))
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    failures[key] = message
                    evaluations.append(TypedEvaluationLog(
                        generation, program, "failed", error=message))
                else:
                    scores[key] = score
                    evaluations.append(TypedEvaluationLog(
                        generation, program, "valid", score=score))
            valid = [item for item in population
                     if item.canonical_key in scores]
            best = max(
                valid,
                key=lambda item: self._rank_key(item, scores),
                default=None,
            )
            generations.append(TypedGenerationLog(
                generation=generation,
                population_size=len(population),
                valid_count=len(valid),
                failed_count=sum(item.canonical_key in failures
                                 for item in population),
                unevaluated_count=sum(
                    item.canonical_key not in scores
                    and item.canonical_key not in failures
                    for item in population),
                attempted_unique_count=len(scores) + len(failures),
                incumbent_retained=any(
                    item.canonical_key == incumbent.canonical_key
                    for item in population),
                best_program=best,
                best_adjusted_objective=(
                    None if best is None
                    else scores[best.canonical_key].adjusted_objective),
            ))

        evaluate_generation(0)
        incumbent_score = scores.get(incumbent.canonical_key)
        if incumbent_score is None:
            return TypedRepairSearchResult(
                incumbent, incumbent, None, None, False,
                "incumbent_evaluation_failed", reachable,
                len(scores) + len(failures), tuple(generations),
                tuple(evaluations))

        for generation in range(1, self.config.generations + 1):
            population = self._next_population(
                population, incumbent, scores, rng)
            evaluate_generation(generation)
            if len(scores) + len(failures) >= \
                    self.config.max_unique_evaluations:
                break

        qualified = [
            (key, score) for key, score in scores.items()
            if key != incumbent.canonical_key
            # A protected overlay may never deploy a forecast loss merely
            # because it is less bad than another loss.  Raw gain and the
            # complexity-adjusted gain must both clear zero.
            and score.raw.objective > 0
            and score.adjusted_objective > 0
            and score.raw.objective > (
                incumbent_score.raw.objective + self.config.min_improvement)
            and score.adjusted_objective > incumbent_score.adjusted_objective
        ]
        attempted = len(scores) + len(failures)
        if not qualified:
            return TypedRepairSearchResult(
                incumbent, incumbent, incumbent_score, incumbent_score,
                False, "no_material_improvement", reachable, attempted,
                tuple(generations), tuple(evaluations))
        best_key, best_score = max(
            qualified,
            key=lambda item: (
                item[1].adjusted_objective,
                -next(log.program.node_count for log in evaluations
                      if log.program.canonical_key == item[0]),
            ),
        )
        best = next(log.program for log in evaluations
                    if log.program.canonical_key == best_key)
        return TypedRepairSearchResult(
            incumbent, best, incumbent_score, best_score, True, None,
            reachable, attempted, tuple(generations), tuple(evaluations))


__all__ = [
    "BOOLEAN_OPERATORS",
    "DEFAULT_FEATURES",
    "DEFAULT_INTENSITIES",
    "DEFAULT_THRESHOLDS",
    "BinaryGate",
    "Condition",
    "GateAtom",
    "ProtectedTypedRepairGP",
    "SoftRepairProgram",
    "TypedEvaluationLog",
    "TypedGenerationLog",
    "TypedRepairGPConfig",
    "TypedRepairSearchResult",
    "TypedRepairSpace",
    "TypedScore",
    "condition_atoms",
    "deduplicate_programs",
]
