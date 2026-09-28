"""Protected local GP for one market-level factor-repair operator.

This module deliberately does not reuse the older per-factor GP grammar.  Its
genome is one small, auditable edit applied to an arbitrary base factor ``A``::

    A * (1 + intensity * indicator(feature direction threshold))

The four operations used by the market-state pilot are always present in the
initial population.  The caller supplies the operation selected by that pilot
as the protected incumbent.  GP is therefore an optional overlay: it can
replace the incumbent only after a material score improvement, and any search
or evaluation failure returns the incumbent unchanged.

There is no model or LLM integration in this module.  An experiment owns the
causal data split and passes a deterministic evaluator into :meth:`search`.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from typing import Any, Callable, Iterable, Mapping


DIRECTIONS = ("higher", "lower")
PROTECTED_FEATURES = ("liquidity", "volatility")


def _number(value: float) -> str:
    """Render a configured number without adding expression complexity."""
    value = float(value)
    if value == 0:
        return "0"
    if value.is_integer():
        return str(int(value))
    return f"{value:.12g}"


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class SoftConditionGenome:
    """One external soft condition, or the untouched factor for fallback.

    ``feature=None`` is the unique identity genome.  It exists so the previous
    market-state policy may legitimately choose ``original`` as its protected
    incumbent.  Identity is never generated as a challenger by mutation or
    crossover.
    """

    feature: str | None
    direction: str = "higher"
    threshold: float = 0.0
    intensity: float = 0.5
    source: str = "gp"

    def __post_init__(self) -> None:
        threshold = _finite_number(self.threshold, "threshold")
        intensity = _finite_number(self.intensity, "intensity")
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "intensity", intensity)
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        if self.feature is None:
            if threshold != 0 or intensity != 0:
                raise ValueError("identity requires threshold=0 and intensity=0")
            return
        if not isinstance(self.feature, str) or not self.feature.isidentifier():
            raise ValueError("feature must be a valid symbol")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        if intensity <= 0:
            raise ValueError("soft-condition intensity must be positive")

    @classmethod
    def identity(cls, source: str = "incumbent") -> "SoftConditionGenome":
        return cls(None, threshold=0, intensity=0, source=source)

    @property
    def is_identity(self) -> bool:
        return self.feature is None

    @property
    def semantic_key(self) -> tuple[Any, ...]:
        """Expression identity; provenance is intentionally excluded."""
        if self.is_identity:
            return ("identity",)
        return (self.feature, self.direction, self.threshold, self.intensity)

    @property
    def operation_id(self) -> str:
        if self.is_identity:
            return "original"
        if (self.feature in PROTECTED_FEATURES and self.threshold == 0
                and self.intensity == 0.5):
            return f"{self.feature}_{'high' if self.direction == 'higher' else 'low'}_soft"

        def token(value: float) -> str:
            return _number(value).replace("-", "m").replace(".", "p")

        side = "high" if self.direction == "higher" else "low"
        return (
            f"{self.feature}_{side}_t{token(self.threshold)}_"
            f"c{token(self.intensity)}_soft"
        )

    def expression(self, base: str = "A") -> str:
        """Compile to the repository's numeric expression DSL."""
        if not isinstance(base, str) or not base:
            raise ValueError("base must be a nonempty expression")
        if self.is_identity:
            return base
        gate = "gt" if self.direction == "higher" else "lt"
        return (
            f"({base}) * (1 + {_number(self.intensity)} * "
            f"{gate}({self.feature}, {_number(self.threshold)}))"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "operation_id": self.operation_id,
            "expression": self.expression(),
            "is_identity": self.is_identity,
        }


def deduplicate(
    genomes: Iterable[SoftConditionGenome],
) -> list[SoftConditionGenome]:
    """Keep the first genome for every executable expression."""
    result: list[SoftConditionGenome] = []
    seen: set[tuple[Any, ...]] = set()
    for genome in genomes:
        if genome.semantic_key not in seen:
            seen.add(genome.semantic_key)
            result.append(genome)
    return result


@dataclass(frozen=True)
class MarketOperatorSpace:
    """Finite grammar searched by the market-level GP.

    The space must contain the current four formulas.  That invariant makes
    every run comparable with the existing market-state result.
    """

    features: tuple[str, ...] = PROTECTED_FEATURES
    thresholds: Mapping[str, tuple[float, ...]] = field(default_factory=lambda: {
        "liquidity": (0.0,), "volatility": (0.0,),
    })
    intensities: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)

    def __post_init__(self) -> None:
        features = tuple(self.features)
        if (not features or len(features) != len(set(features))
                or any(not isinstance(name, str) or not name.isidentifier()
                       for name in features)):
            raise ValueError("features must be unique valid symbols")
        if any(name not in features for name in PROTECTED_FEATURES):
            raise ValueError(
                "space must retain liquidity and volatility protected seeds")

        normalized_thresholds: dict[str, tuple[float, ...]] = {}
        if set(self.thresholds) != set(features):
            raise ValueError("thresholds must define exactly the configured features")
        for name in features:
            values = tuple(dict.fromkeys(
                _finite_number(value, f"threshold[{name}]")
                for value in self.thresholds[name]
            ))
            if not values:
                raise ValueError(f"threshold[{name}] cannot be empty")
            normalized_thresholds[name] = values

        intensities = tuple(dict.fromkeys(
            _finite_number(value, "intensity") for value in self.intensities
        ))
        if not intensities or any(value <= 0 for value in intensities):
            raise ValueError("intensities must be nonempty and positive")
        if 0 not in normalized_thresholds["liquidity"] \
                or 0 not in normalized_thresholds["volatility"] \
                or 0.5 not in intensities:
            raise ValueError(
                "space must contain threshold=0 and intensity=0.5 protected seeds")

        object.__setattr__(self, "features", features)
        object.__setattr__(self, "thresholds", normalized_thresholds)
        object.__setattr__(self, "intensities", intensities)

    def fixed_seeds(self) -> tuple[SoftConditionGenome, ...]:
        return tuple(
            SoftConditionGenome(
                feature, direction, 0, 0.5, source="protected_seed")
            for feature in PROTECTED_FEATURES
            for direction in DIRECTIONS
        )

    def contains(self, genome: SoftConditionGenome) -> bool:
        if genome.is_identity:
            return True
        return (
            genome.feature in self.features
            and genome.direction in DIRECTIONS
            and genome.threshold in self.thresholds[genome.feature]
            and genome.intensity in self.intensities
        )

    def enumerate_genomes(self, source: str = "gp_enumeration") \
            -> tuple[SoftConditionGenome, ...]:
        return tuple(
            SoftConditionGenome(feature, direction, threshold, intensity, source)
            for feature in self.features
            for direction in DIRECTIONS
            for threshold in self.thresholds[feature]
            for intensity in self.intensities
        )

    def random_genome(self, rng: random.Random) -> SoftConditionGenome:
        feature = rng.choice(self.features)
        return SoftConditionGenome(
            feature=feature,
            direction=rng.choice(DIRECTIONS),
            threshold=rng.choice(self.thresholds[feature]),
            intensity=rng.choice(self.intensities),
            source="gp_random",
        )

    def mutate(self, genome: SoftConditionGenome,
               rng: random.Random) -> SoftConditionGenome:
        """Change one gene, keeping feature/threshold pairs valid."""
        if genome.is_identity:
            return self.random_genome(rng)
        if not self.contains(genome):
            raise ValueError("cannot mutate a genome outside the search space")

        mutable: list[str] = ["direction"]
        if len(self.features) > 1:
            mutable.append("feature")
        if len(self.thresholds[genome.feature]) > 1:
            mutable.append("threshold")
        if len(self.intensities) > 1:
            mutable.append("intensity")
        field_name = rng.choice(mutable)
        values: dict[str, Any] = {
            "feature": genome.feature,
            "direction": genome.direction,
            "threshold": genome.threshold,
            "intensity": genome.intensity,
        }
        if field_name == "direction":
            values["direction"] = (
                "lower" if genome.direction == "higher" else "higher")
        elif field_name == "feature":
            choices = [name for name in self.features if name != genome.feature]
            values["feature"] = rng.choice(choices)
            values["threshold"] = rng.choice(self.thresholds[values["feature"]])
        elif field_name == "threshold":
            choices = [value for value in self.thresholds[genome.feature]
                       if value != genome.threshold]
            values["threshold"] = rng.choice(choices)
        else:
            choices = [value for value in self.intensities
                       if value != genome.intensity]
            values["intensity"] = rng.choice(choices)
        return SoftConditionGenome(**values, source="gp_mutation")

    def crossover(self, left: SoftConditionGenome,
                  right: SoftConditionGenome,
                  rng: random.Random) -> SoftConditionGenome:
        """Typed uniform crossover over the four auditable genes."""
        if left.is_identity:
            return replace(right, source="gp_crossover")
        if right.is_identity:
            return replace(left, source="gp_crossover")
        if not self.contains(left) or not self.contains(right):
            raise ValueError("cannot cross a genome outside the search space")

        feature_parent = rng.choice((left, right))
        feature = feature_parent.feature
        valid_thresholds = self.thresholds[feature]
        inherited = [parent.threshold for parent in (left, right)
                     if parent.feature == feature
                     and parent.threshold in valid_thresholds]
        threshold = rng.choice(inherited or valid_thresholds)
        child = SoftConditionGenome(
            feature=feature,
            direction=rng.choice((left.direction, right.direction)),
            threshold=threshold,
            intensity=rng.choice((left.intensity, right.intensity)),
            source="gp_crossover",
        )
        if not self.contains(child):  # Defensive assertion at the grammar boundary.
            raise AssertionError("crossover produced an invalid genome")
        return child


@dataclass(frozen=True)
class OperatorFitness:
    objective: float
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "objective", _finite_number(self.objective, "objective"))
        object.__setattr__(self, "metrics", dict(self.metrics))

    def as_dict(self) -> dict[str, Any]:
        return {"objective": self.objective, "metrics": dict(self.metrics)}


@dataclass(frozen=True)
class MarketOperatorGPConfig:
    population_size: int = 12
    generations: int = 4
    tournament_size: int = 3
    elite_size: int = 2
    crossover_probability: float = 0.7
    mutation_probability: float = 0.8
    min_improvement: float = 0.0
    seed: int = 7

    def __post_init__(self) -> None:
        for name in ("population_size", "generations", "tournament_size",
                     "elite_size", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.population_size < 5:
            raise ValueError(
                "population_size must fit the incumbent and four protected seeds")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be within the population")
        if not 1 <= self.elite_size < self.population_size:
            raise ValueError("elite_size must be in [1, population_size)")
        for name in ("crossover_probability", "mutation_probability"):
            value = _finite_number(getattr(self, name), name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        improvement = _finite_number(self.min_improvement, "min_improvement")
        if improvement < 0:
            raise ValueError("min_improvement must be nonnegative")
        object.__setattr__(self, "min_improvement", improvement)


@dataclass(frozen=True)
class EvaluationLog:
    generation: int
    genome: SoftConditionGenome
    status: str
    fitness: OperatorFitness | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "genome": self.genome.as_dict(),
            "status": self.status,
            "fitness": None if self.fitness is None else self.fitness.as_dict(),
            "error": self.error,
        }


@dataclass(frozen=True)
class GenerationLog:
    generation: int
    population_size: int
    valid_count: int
    failed_count: int
    unique_count: int
    incumbent_retained: bool
    best: SoftConditionGenome | None
    best_score: float | None

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["best"] = None if self.best is None else self.best.as_dict()
        return result


@dataclass(frozen=True)
class OperatorSearchResult:
    incumbent: SoftConditionGenome
    selected: SoftConditionGenome
    incumbent_score: float | None
    selected_score: float | None
    improved: bool
    fallback_reason: str | None
    generations: tuple[GenerationLog, ...]
    evaluations: tuple[EvaluationLog, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "incumbent": self.incumbent.as_dict(),
            "selected": self.selected.as_dict(),
            "incumbent_score": self.incumbent_score,
            "selected_score": self.selected_score,
            "improved": self.improved,
            "fallback_reason": self.fallback_reason,
            "generations": [item.as_dict() for item in self.generations],
            "evaluations": [item.as_dict() for item in self.evaluations],
        }


Evaluator = Callable[[SoftConditionGenome], float | OperatorFitness]


class ProtectedMarketOperatorGP:
    """Evolve local challengers without risking the supplied incumbent."""

    def __init__(self, config: MarketOperatorGPConfig | None = None,
                 space: MarketOperatorSpace | None = None):
        self.config = config or MarketOperatorGPConfig()
        self.space = space or MarketOperatorSpace()

    @staticmethod
    def _normalize_fitness(value: float | OperatorFitness) -> OperatorFitness:
        if isinstance(value, OperatorFitness):
            return value
        return OperatorFitness(_finite_number(value, "objective"))

    def _initial_population(
        self, incumbent: SoftConditionGenome, rng: random.Random,
    ) -> list[SoftConditionGenome]:
        population = deduplicate([incumbent, *self.space.fixed_seeds()])
        remainder = list(self.space.enumerate_genomes())
        rng.shuffle(remainder)
        population = deduplicate([*population, *remainder])
        return population[:self.config.population_size]

    def _tournament(
        self, population: list[SoftConditionGenome],
        fitness: Mapping[tuple[Any, ...], OperatorFitness], rng: random.Random,
    ) -> SoftConditionGenome:
        valid = [item for item in population if item.semantic_key in fitness]
        if not valid:
            raise ValueError("no valid tournament candidates")
        choices = [rng.choice(valid) for _ in range(self.config.tournament_size)]
        return max(
            choices,
            key=lambda item: (fitness[item.semantic_key].objective,
                              item.semantic_key == population[0].semantic_key),
        )

    def _next_population(
        self, population: list[SoftConditionGenome], incumbent: SoftConditionGenome,
        fitness: Mapping[tuple[Any, ...], OperatorFitness], rng: random.Random,
    ) -> list[SoftConditionGenome]:
        valid = [item for item in population if item.semantic_key in fitness]
        ranked = sorted(
            valid,
            key=lambda item: (
                fitness[item.semantic_key].objective,
                item.semantic_key == incumbent.semantic_key,
            ),
            reverse=True,
        )
        # The incumbent is inserted first and can never be removed by truncation.
        next_population = deduplicate([
            incumbent,
            *ranked[:self.config.elite_size],
        ])
        attempts = 0
        attempt_limit = self.config.population_size * 50
        while len(next_population) < self.config.population_size \
                and valid and attempts < attempt_limit:
            attempts += 1
            left = self._tournament(population, fitness, rng)
            child = left
            if rng.random() < self.config.crossover_probability:
                right = self._tournament(population, fitness, rng)
                child = self.space.crossover(left, right, rng)
            if rng.random() < self.config.mutation_probability:
                child = self.space.mutate(child, rng)
            next_population = deduplicate([*next_population, child])

        # A small finite space can exhaust unique offspring.  Fill it without
        # looping, while preserving every expression at most once.
        remainder = list(self.space.enumerate_genomes())
        rng.shuffle(remainder)
        next_population = deduplicate([*next_population, *remainder])
        return next_population[:self.config.population_size]

    def search(self, incumbent: SoftConditionGenome,
               evaluator: Evaluator) -> OperatorSearchResult:
        if not isinstance(incumbent, SoftConditionGenome):
            raise TypeError("incumbent must be a SoftConditionGenome")
        if not self.space.contains(incumbent):
            raise ValueError("incumbent is outside the configured grammar")
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")

        rng = random.Random(self.config.seed)
        population = self._initial_population(incumbent, rng)
        fitness: dict[tuple[Any, ...], OperatorFitness] = {}
        failures: dict[tuple[Any, ...], str] = {}
        evaluations: list[EvaluationLog] = []
        generations: list[GenerationLog] = []

        def evaluate_generation(generation: int) -> None:
            for genome in population:
                key = genome.semantic_key
                if key in fitness or key in failures:
                    continue
                try:
                    value = self._normalize_fitness(evaluator(genome))
                except Exception as exc:  # Evaluation failure is a safe fallback.
                    message = f"{type(exc).__name__}: {exc}"
                    failures[key] = message
                    evaluations.append(EvaluationLog(
                        generation, genome, "failed", error=message))
                else:
                    fitness[key] = value
                    evaluations.append(EvaluationLog(
                        generation, genome, "valid", fitness=value))
            valid_population = [item for item in population
                                if item.semantic_key in fitness]
            best = max(
                valid_population,
                key=lambda item: fitness[item.semantic_key].objective,
                default=None,
            )
            generations.append(GenerationLog(
                generation=generation,
                population_size=len(population),
                valid_count=len(valid_population),
                failed_count=sum(item.semantic_key in failures
                                 for item in population),
                unique_count=len({item.semantic_key for item in population}),
                incumbent_retained=any(
                    item.semantic_key == incumbent.semantic_key
                    for item in population),
                best=best,
                best_score=(None if best is None
                            else fitness[best.semantic_key].objective),
            ))

        evaluate_generation(0)
        incumbent_fitness = fitness.get(incumbent.semantic_key)
        if incumbent_fitness is None:
            return OperatorSearchResult(
                incumbent, incumbent, None, None, False,
                "incumbent_evaluation_failed", tuple(generations),
                tuple(evaluations),
            )

        for generation in range(1, self.config.generations + 1):
            population = self._next_population(
                population, incumbent, fitness, rng)
            evaluate_generation(generation)

        challengers = [
            (key, value) for key, value in fitness.items()
            if key != incumbent.semantic_key
        ]
        if not challengers:
            return OperatorSearchResult(
                incumbent, incumbent, incumbent_fitness.objective,
                incumbent_fitness.objective, False, "no_valid_challenger",
                tuple(generations), tuple(evaluations),
            )

        best_key, best_fitness = max(
            challengers, key=lambda item: item[1].objective)
        # Recover the first logged instance to retain useful provenance.
        best = next(item.genome for item in evaluations
                    if item.genome.semantic_key == best_key)
        if best_fitness.objective <= (
                incumbent_fitness.objective + self.config.min_improvement):
            return OperatorSearchResult(
                incumbent, incumbent, incumbent_fitness.objective,
                incumbent_fitness.objective, False, "no_material_improvement",
                tuple(generations), tuple(evaluations),
            )
        return OperatorSearchResult(
            incumbent, best, incumbent_fitness.objective,
            best_fitness.objective, True, None,
            tuple(generations), tuple(evaluations),
        )


# This relative grammar is intentionally separate from SoftConditionGenome.
# Its gene has no feature, direction, or threshold: those always come from the
# market-state incumbent for the quarter being evaluated.  In particular, a
# historical evaluator must apply one candidate intensity to *each historical
# quarter's own incumbent*, not copy the current quarter's gate backwards.
LOCAL_INTENSITIES = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class LocalIntensityGenome:
    """A relative edit that changes only an incumbent gate's intensity."""

    intensity: float
    source: str = "local_intensity_gp"

    def __post_init__(self) -> None:
        intensity = _finite_number(self.intensity, "intensity")
        if intensity <= 0:
            raise ValueError("local intensity must be positive")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a nonempty string")
        object.__setattr__(self, "intensity", intensity)

    @property
    def semantic_key(self) -> tuple[float]:
        return (self.intensity,)

    def apply_to(self, incumbent: SoftConditionGenome,
                 source: str = "gp_local_intensity") -> SoftConditionGenome:
        """Compile against one context while preserving its complete gate."""
        if not isinstance(incumbent, SoftConditionGenome):
            raise TypeError("incumbent must be a SoftConditionGenome")
        if incumbent.is_identity:
            raise ValueError("identity has no gate whose intensity can change")
        return SoftConditionGenome(
            feature=incumbent.feature,
            direction=incumbent.direction,
            threshold=incumbent.threshold,
            intensity=self.intensity,
            source=source,
        )

    def expression(self, incumbent: SoftConditionGenome,
                   base: str = "A") -> str:
        return self.apply_to(incumbent).expression(base)

    def as_dict(self) -> dict[str, Any]:
        return {"intensity": self.intensity, "source": self.source}


def deduplicate_local_intensities(
    genomes: Iterable[LocalIntensityGenome],
) -> list[LocalIntensityGenome]:
    result: list[LocalIntensityGenome] = []
    seen: set[tuple[float]] = set()
    for genome in genomes:
        if genome.semantic_key not in seen:
            seen.add(genome.semantic_key)
            result.append(genome)
    return result


@dataclass(frozen=True)
class LocalIntensitySpace:
    """The one-dimensional local neighborhood around a selected gate."""

    intensities: tuple[float, ...] = LOCAL_INTENSITIES

    def __post_init__(self) -> None:
        intensities = tuple(dict.fromkeys(
            _finite_number(value, "intensity") for value in self.intensities
        ))
        if not intensities or any(value <= 0 for value in intensities):
            raise ValueError("intensities must be nonempty and positive")
        if 0.5 not in intensities:
            raise ValueError("local space must retain the 0.5 pilot intensity")
        object.__setattr__(self, "intensities", tuple(sorted(intensities)))

    def contains(self, genome: LocalIntensityGenome) -> bool:
        return genome.intensity in self.intensities

    def enumerate_genomes(self, source: str = "local_intensity_enumeration") \
            -> tuple[LocalIntensityGenome, ...]:
        return tuple(LocalIntensityGenome(value, source)
                     for value in self.intensities)

    def incumbent_gene(self, incumbent: SoftConditionGenome) \
            -> LocalIntensityGenome:
        if incumbent.is_identity:
            raise ValueError("identity has no local intensity gene")
        gene = LocalIntensityGenome(
            incumbent.intensity, source="protected_incumbent_intensity")
        if not self.contains(gene):
            raise ValueError("incumbent intensity is outside the local grid")
        return gene

    def mutate(self, genome: LocalIntensityGenome,
               rng: random.Random) -> LocalIntensityGenome:
        """Move one grid step; this is local rather than a random reset."""
        if not self.contains(genome):
            raise ValueError("cannot mutate an intensity outside the grid")
        index = self.intensities.index(genome.intensity)
        neighbors = [position for position in (index - 1, index + 1)
                     if 0 <= position < len(self.intensities)]
        if not neighbors:
            return replace(genome, source="local_intensity_mutation")
        return LocalIntensityGenome(
            self.intensities[rng.choice(neighbors)],
            source="local_intensity_mutation",
        )

    def crossover(self, left: LocalIntensityGenome,
                  right: LocalIntensityGenome,
                  rng: random.Random) -> LocalIntensityGenome:
        """Interpolate two strengths and snap to the configured grid."""
        if not self.contains(left) or not self.contains(right):
            raise ValueError("cannot cross an intensity outside the grid")
        if left.intensity == right.intensity:
            return replace(left, source="local_intensity_crossover")
        target = (left.intensity + right.intensity) / 2
        distance = min(abs(value - target) for value in self.intensities)
        nearest = [value for value in self.intensities
                   if abs(value - target) == distance]
        return LocalIntensityGenome(
            rng.choice(nearest), source="local_intensity_crossover")


@dataclass(frozen=True)
class LocalIntensityGPConfig:
    population_size: int = 4
    generations: int = 3
    tournament_size: int = 2
    elite_size: int = 1
    crossover_probability: float = 0.7
    mutation_probability: float = 0.8
    min_improvement: float = 0.0
    seed: int = 7

    def __post_init__(self) -> None:
        for name in ("population_size", "generations", "tournament_size",
                     "elite_size", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.population_size < 2:
            raise ValueError("population_size must be at least two")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be within the population")
        if not 1 <= self.elite_size < self.population_size:
            raise ValueError("elite_size must be in [1, population_size)")
        for name in ("crossover_probability", "mutation_probability"):
            value = _finite_number(getattr(self, name), name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
            object.__setattr__(self, name, value)
        improvement = _finite_number(self.min_improvement, "min_improvement")
        if improvement < 0:
            raise ValueError("min_improvement must be nonnegative")
        object.__setattr__(self, "min_improvement", improvement)


@dataclass(frozen=True)
class LocalIntensityEvaluationLog:
    generation: int
    genome: LocalIntensityGenome
    status: str
    fitness: OperatorFitness | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "genome": self.genome.as_dict(),
            "status": self.status,
            "fitness": None if self.fitness is None else self.fitness.as_dict(),
            "error": self.error,
        }


@dataclass(frozen=True)
class LocalIntensityGenerationLog:
    generation: int
    population_size: int
    valid_count: int
    failed_count: int
    unique_count: int
    incumbent_retained: bool
    best_intensity: float | None
    best_score: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalIntensitySearchResult:
    incumbent_operator: SoftConditionGenome
    selected_operator: SoftConditionGenome
    incumbent_gene: LocalIntensityGenome | None
    selected_gene: LocalIntensityGenome | None
    incumbent_score: float | None
    selected_score: float | None
    improved: bool
    fallback_reason: str | None
    generations: tuple[LocalIntensityGenerationLog, ...]
    evaluations: tuple[LocalIntensityEvaluationLog, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "incumbent_operator": self.incumbent_operator.as_dict(),
            "selected_operator": self.selected_operator.as_dict(),
            "incumbent_gene": (
                None if self.incumbent_gene is None
                else self.incumbent_gene.as_dict()),
            "selected_gene": (
                None if self.selected_gene is None
                else self.selected_gene.as_dict()),
            "incumbent_score": self.incumbent_score,
            "selected_score": self.selected_score,
            "improved": self.improved,
            "fallback_reason": self.fallback_reason,
            "generations": [item.as_dict() for item in self.generations],
            "evaluations": [item.as_dict() for item in self.evaluations],
        }


LocalIntensityEvaluator = Callable[
    [LocalIntensityGenome], float | OperatorFitness]


class ProtectedLocalIntensityGP:
    """Tune only ``c`` while every quarter keeps its own incumbent gate.

    ``contextual_evaluator`` owns the historical replay.  For candidate ``c``
    it should evaluate ``historical_incumbent[q]`` with intensity ``c`` in
    every historical quarter ``q``.  The current incumbent is passed here only
    to compile the current-quarter deployment expression and protect fallback.
    """

    def __init__(self, config: LocalIntensityGPConfig | None = None,
                 space: LocalIntensitySpace | None = None):
        self.config = config or LocalIntensityGPConfig()
        self.space = space or LocalIntensitySpace()

    def _initial_population(
        self, incumbent: LocalIntensityGenome, rng: random.Random,
    ) -> list[LocalIntensityGenome]:
        candidates = [incumbent]
        lower = [value for value in self.space.intensities
                 if value < incumbent.intensity]
        higher = [value for value in self.space.intensities
                  if value > incumbent.intensity]
        if lower:
            candidates.append(LocalIntensityGenome(
                lower[-1], source="local_neighbor_seed"))
        if higher:
            candidates.append(LocalIntensityGenome(
                higher[0], source="local_neighbor_seed"))
        remainder = list(self.space.enumerate_genomes())
        rng.shuffle(remainder)
        return deduplicate_local_intensities([
            *candidates, *remainder])[:self.config.population_size]

    def _tournament(
        self, population: list[LocalIntensityGenome],
        fitness: Mapping[tuple[float], OperatorFitness], rng: random.Random,
    ) -> LocalIntensityGenome:
        valid = [item for item in population if item.semantic_key in fitness]
        if not valid:
            raise ValueError("no valid tournament candidates")
        choices = [rng.choice(valid) for _ in range(self.config.tournament_size)]
        return max(choices, key=lambda item: fitness[item.semantic_key].objective)

    def _next_population(
        self, population: list[LocalIntensityGenome],
        incumbent: LocalIntensityGenome,
        fitness: Mapping[tuple[float], OperatorFitness], rng: random.Random,
    ) -> list[LocalIntensityGenome]:
        valid = [item for item in population if item.semantic_key in fitness]
        ranked = sorted(
            valid,
            key=lambda item: fitness[item.semantic_key].objective,
            reverse=True,
        )
        result = deduplicate_local_intensities([
            incumbent, *ranked[:self.config.elite_size]])
        attempts = 0
        while len(result) < self.config.population_size and valid \
                and attempts < self.config.population_size * 30:
            attempts += 1
            child = self._tournament(population, fitness, rng)
            if rng.random() < self.config.crossover_probability:
                child = self.space.crossover(
                    child, self._tournament(population, fitness, rng), rng)
            if rng.random() < self.config.mutation_probability:
                child = self.space.mutate(child, rng)
            result = deduplicate_local_intensities([*result, child])
        remainder = list(self.space.enumerate_genomes())
        rng.shuffle(remainder)
        return deduplicate_local_intensities([
            *result, *remainder])[:self.config.population_size]

    def search(self, current_incumbent: SoftConditionGenome,
               contextual_evaluator: LocalIntensityEvaluator) \
            -> LocalIntensitySearchResult:
        if not isinstance(current_incumbent, SoftConditionGenome):
            raise TypeError("current_incumbent must be a SoftConditionGenome")
        if not callable(contextual_evaluator):
            raise TypeError("contextual_evaluator must be callable")
        if current_incumbent.is_identity:
            return LocalIntensitySearchResult(
                current_incumbent, current_incumbent, None, None,
                None, None, False, "identity_has_no_gate", (), ())

        incumbent = self.space.incumbent_gene(current_incumbent)
        rng = random.Random(self.config.seed)
        population = self._initial_population(incumbent, rng)
        fitness: dict[tuple[float], OperatorFitness] = {}
        failures: dict[tuple[float], str] = {}
        evaluations: list[LocalIntensityEvaluationLog] = []
        generations: list[LocalIntensityGenerationLog] = []

        def evaluate_generation(generation: int) -> None:
            for genome in population:
                key = genome.semantic_key
                if key in fitness or key in failures:
                    continue
                try:
                    value = ProtectedMarketOperatorGP._normalize_fitness(
                        contextual_evaluator(genome))
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    failures[key] = message
                    evaluations.append(LocalIntensityEvaluationLog(
                        generation, genome, "failed", error=message))
                else:
                    fitness[key] = value
                    evaluations.append(LocalIntensityEvaluationLog(
                        generation, genome, "valid", fitness=value))
            valid = [item for item in population
                     if item.semantic_key in fitness]
            best = max(
                valid,
                key=lambda item: fitness[item.semantic_key].objective,
                default=None,
            )
            generations.append(LocalIntensityGenerationLog(
                generation=generation,
                population_size=len(population),
                valid_count=len(valid),
                failed_count=sum(item.semantic_key in failures
                                 for item in population),
                unique_count=len({item.semantic_key for item in population}),
                incumbent_retained=any(
                    item.semantic_key == incumbent.semantic_key
                    for item in population),
                best_intensity=None if best is None else best.intensity,
                best_score=(None if best is None
                            else fitness[best.semantic_key].objective),
            ))

        evaluate_generation(0)
        incumbent_fitness = fitness.get(incumbent.semantic_key)
        if incumbent_fitness is None:
            return LocalIntensitySearchResult(
                current_incumbent, current_incumbent, incumbent, incumbent,
                None, None, False, "incumbent_evaluation_failed",
                tuple(generations), tuple(evaluations))

        for generation in range(1, self.config.generations + 1):
            population = self._next_population(
                population, incumbent, fitness, rng)
            evaluate_generation(generation)

        challengers = [
            (key, value) for key, value in fitness.items()
            if key != incumbent.semantic_key
        ]
        if not challengers:
            return LocalIntensitySearchResult(
                current_incumbent, current_incumbent, incumbent, incumbent,
                incumbent_fitness.objective, incumbent_fitness.objective,
                False, "no_valid_challenger", tuple(generations),
                tuple(evaluations))
        best_key, best_fitness = max(
            challengers, key=lambda item: item[1].objective)
        best = next(item.genome for item in evaluations
                    if item.genome.semantic_key == best_key)
        if best_fitness.objective <= (
                incumbent_fitness.objective + self.config.min_improvement):
            return LocalIntensitySearchResult(
                current_incumbent, current_incumbent, incumbent, incumbent,
                incumbent_fitness.objective, incumbent_fitness.objective,
                False, "no_material_improvement", tuple(generations),
                tuple(evaluations))
        selected_operator = best.apply_to(current_incumbent)
        return LocalIntensitySearchResult(
            current_incumbent, selected_operator, incumbent, best,
            incumbent_fitness.objective, best_fitness.objective,
            True, None, tuple(generations), tuple(evaluations))


__all__ = [
    "DIRECTIONS",
    "LOCAL_INTENSITIES",
    "PROTECTED_FEATURES",
    "EvaluationLog",
    "GenerationLog",
    "MarketOperatorGPConfig",
    "MarketOperatorSpace",
    "LocalIntensityEvaluationLog",
    "LocalIntensityGenerationLog",
    "LocalIntensityGenome",
    "LocalIntensityGPConfig",
    "LocalIntensitySearchResult",
    "LocalIntensitySpace",
    "OperatorFitness",
    "OperatorSearchResult",
    "ProtectedMarketOperatorGP",
    "ProtectedLocalIntensityGP",
    "SoftConditionGenome",
    "deduplicate",
    "deduplicate_local_intensities",
]
