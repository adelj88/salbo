"""Parameter definitions and search spaces for salbo."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


Config = dict[str, Any]
Predicate = Callable[[Config], bool]


def canonical_value(value: Any) -> Any:
    """Convert nested mappings/sequences into deterministic hashable keys."""
    if isinstance(value, dict):
        return tuple((k, canonical_value(value[k])) for k in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(canonical_value(v) for v in value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical_key(config: Config, context: dict[str, Any] | None = None) -> tuple[Any, ...]:
    """Return a deterministic hashable key for a config (and optional context)."""
    config_key = tuple((k, canonical_value(config[k])) for k in sorted(config))
    if context is None:
        return config_key
    context_key = tuple((k, canonical_value(context[k])) for k in sorted(context))
    return (config_key, context_key)


class Parameter:
    """Base interface for one search-space dimension."""

    name: str

    def sample(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    def discrete_values(self) -> Sequence[Any] | None:
        """Return all finite values if discrete, else None."""
        return None


@dataclass(frozen=True)
class IntParam(Parameter):
    """Integer parameter over either an explicit list of values or an inclusive range."""

    name: str
    values: tuple[int, ...]
    log: bool = False

    def __init__(
        self,
        name: str,
        values: Sequence[int] | None = None,
        *,
        low: int | None = None,
        high: int | None = None,
        step: int = 1,
        log: bool = False,
    ) -> None:
        if values is not None:
            resolved = tuple(int(v) for v in values)
        elif low is not None and high is not None:
            if step <= 0:
                raise ValueError("step must be positive")
            resolved = tuple(range(int(low), int(high) + 1, int(step)))
        else:
            raise ValueError("IntParam requires either values or (low, high)")
        if not resolved:
            raise ValueError(f"IntParam '{name}' has no values")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "values", resolved)
        object.__setattr__(self, "log", bool(log))

    def sample(self, rng: np.random.Generator) -> int:
        return self.values[int(rng.integers(len(self.values)))]

    def mutate(self, value: Any, rng: np.random.Generator) -> int:
        if len(self.values) == 1:
            return self.values[0]
        idx = self.values.index(int(value))
        if rng.random() < 0.6:
            delta = -1 if rng.random() < 0.5 else 1
            nxt = max(0, min(len(self.values) - 1, idx + delta))
            if nxt != idx:
                return self.values[nxt]
        choices = [i for i in range(len(self.values)) if i != idx]
        return self.values[choices[int(rng.integers(len(choices)))]]

    def discrete_values(self) -> Sequence[int]:
        return self.values


@dataclass(frozen=True)
class FloatParam(Parameter):
    """Continuous (or discrete-grid) floating-point parameter."""

    name: str
    low: float
    high: float
    log: bool = False
    values: tuple[float, ...] | None = None

    def __init__(
        self,
        name: str,
        low: float | None = None,
        high: float | None = None,
        *,
        values: Sequence[float] | None = None,
        log: bool = False,
    ) -> None:
        if values is not None:
            resolved = tuple(float(v) for v in values)
            if not resolved:
                raise ValueError(f"FloatParam '{name}' has no values")
            lo, hi = min(resolved), max(resolved)
        elif low is not None and high is not None:
            lo, hi = float(low), float(high)
            if lo > hi:
                raise ValueError(f"FloatParam '{name}': low > high")
            resolved = None
        else:
            raise ValueError("FloatParam requires either (low, high) or values")
        if log and lo <= 0.0:
            raise ValueError(f"FloatParam '{name}' with log=True requires positive values")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)
        object.__setattr__(self, "log", bool(log))
        object.__setattr__(self, "values", resolved)

    def sample(self, rng: np.random.Generator) -> float:
        if self.values is not None:
            return self.values[int(rng.integers(len(self.values)))]
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def mutate(self, value: Any, rng: np.random.Generator) -> float:
        if self.values is not None:
            if len(self.values) == 1:
                return self.values[0]
            idx = self.values.index(float(value))
            choices = [i for i in range(len(self.values)) if i != idx]
            return self.values[choices[int(rng.integers(len(choices)))]]
        if self.low == self.high:
            return self.low
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            cur = math.log(float(value))
            nxt = float(np.clip(cur + rng.normal(0.0, 0.15 * (hi - lo)), lo, hi))
            return float(math.exp(nxt))
        cur = float(value)
        return float(np.clip(cur + rng.normal(0.0, 0.15 * (self.high - self.low)), self.low, self.high))

    def discrete_values(self) -> Sequence[float] | None:
        return self.values


@dataclass(frozen=True)
class ChoiceParam(Parameter):
    """Unordered categorical parameter (strings, bools, enums, etc.)."""

    name: str
    choices: tuple[Any, ...]

    def __init__(self, name: str, choices: Sequence[Any]) -> None:
        resolved = tuple(choices)
        if not resolved:
            raise ValueError(f"ChoiceParam '{name}' has no choices")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "choices", resolved)

    def sample(self, rng: np.random.Generator) -> Any:
        return self.choices[int(rng.integers(len(self.choices)))]

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        if len(self.choices) == 1:
            return self.choices[0]
        idx = self.choices.index(value)
        choices = [i for i in range(len(self.choices)) if i != idx]
        return self.choices[choices[int(rng.integers(len(choices)))]]

    def discrete_values(self) -> Sequence[Any]:
        return self.choices


@dataclass(frozen=True)
class CompoundParam(Parameter):
    """Atomic choice over structured dicts (e.g., coupled tile/instruction bundles).

    Search operators sample and mutate the bundle atomically so coupled constraints remain
    intact, while MixedEncoder unpacks every sub-field into surrogate features.
    """

    name: str
    bundles: tuple[dict[str, Any], ...]

    def __init__(self, name: str, bundles: Sequence[dict[str, Any]]) -> None:
        resolved = tuple(dict(b) for b in bundles)
        if not resolved:
            raise ValueError(f"CompoundParam '{name}' has no bundles")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "bundles", resolved)

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        return dict(self.bundles[int(rng.integers(len(self.bundles)))])

    def mutate(self, value: Any, rng: np.random.Generator) -> dict[str, Any]:
        if len(self.bundles) == 1:
            return dict(self.bundles[0])
        target_key = canonical_value(value)
        other = [i for i, b in enumerate(self.bundles) if canonical_value(b) != target_key]
        if not other:
            return dict(self.bundles[0])
        return dict(self.bundles[other[int(rng.integers(len(other)))]])

    def discrete_values(self) -> Sequence[dict[str, Any]]:
        return self.bundles


def _param_from_spec(name: str, spec: Any) -> Parameter:
    """Build a Parameter from either a plain value list or a JSON-friendly dict spec."""
    if isinstance(spec, Parameter):
        return spec
    if isinstance(spec, Mapping):
        kind = str(spec.get("type", "")).lower()
        if kind == "int":
            if "values" in spec:
                return IntParam(name, spec["values"], log=bool(spec.get("log", False)))
            return IntParam(
                name,
                low=int(spec["low"]),
                high=int(spec["high"]),
                step=int(spec.get("step", 1)),
                log=bool(spec.get("log", False)),
            )
        if kind == "float":
            if "values" in spec:
                return FloatParam(name, values=spec["values"], log=bool(spec.get("log", False)))
            return FloatParam(
                name,
                low=float(spec["low"]),
                high=float(spec["high"]),
                log=bool(spec.get("log", False)),
            )
        if kind == "choice":
            return ChoiceParam(name, spec["choices"])
        if kind == "compound":
            return CompoundParam(name, spec["bundles"])
        raise ValueError(f"Parameter '{name}': unsupported dict spec type {kind!r}")
    if isinstance(spec, (list, tuple)):
        vals = list(spec)
        if not vals:
            raise ValueError(f"Parameter '{name}' has an empty value list")
        if all(isinstance(v, dict) for v in vals):
            return CompoundParam(name, vals)
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in vals):
            uniq = sorted({int(v) for v in vals})
            is_log_like = len(uniq) >= 3 and uniq[0] > 0 and (uniq[-1] / uniq[0] >= 8)
            return IntParam(name, uniq, log=is_log_like)
        if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in vals):
            uniq_f = sorted({float(v) for v in vals})
            return FloatParam(name, values=uniq_f)
        return ChoiceParam(name, vals)
    raise TypeError(f"Parameter '{name}': expected list, dict spec, or Parameter, got {type(spec).__name__}")


class SearchSpace:
    """Cartesian parameter space with optional cheap pre_filter and lazy validator."""

    def __init__(
        self,
        params: Sequence[Parameter],
        *,
        pre_filter: Predicate | None = None,
        validator: Predicate | None = None,
    ) -> None:
        if not params:
            raise ValueError("SearchSpace requires at least one parameter")
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate parameter names in SearchSpace")
        self.params: tuple[Parameter, ...] = tuple(params)
        self._by_name: dict[str, Parameter] = {p.name: p for p in self.params}
        self.pre_filter = pre_filter
        self.validator = validator

    @classmethod
    def from_dict(
        cls,
        spec: Mapping[str, Any],
        *,
        pre_filter: Predicate | None = None,
        validator: Predicate | None = None,
    ) -> "SearchSpace":
        """Construct a SearchSpace from a plain dict or JSON-loaded parameter mapping.

        Each entry may be:
          - A plain list of ints, floats, strings/bools, or dicts (auto-inferred), OR
          - An explicit dict spec: `{"type": "int"|"float"|"choice"|"compound", ...}`.
        """
        params = [_param_from_spec(name, val) for name, val in spec.items()]
        return cls(params, pre_filter=pre_filter, validator=validator)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)

    def __getitem__(self, name: str) -> Parameter:
        return self._by_name[name]

    def total_cardinality(self) -> int | None:
        """Return total Cartesian size if all parameters are discrete, else None."""
        total = 1
        for p in self.params:
            vals = p.discrete_values()
            if vals is None:
                return None
            total *= len(vals)
        return total

    def passes_pre_filter(self, config: Config) -> bool:
        return True if self.pre_filter is None else bool(self.pre_filter(config))

    def is_valid(self, config: Config) -> bool:
        if not self.passes_pre_filter(config):
            return False
        return True if self.validator is None else bool(self.validator(config))

    def enumerate(self, max_size: int | None = None) -> list[Config] | None:
        """Enumerate all pre-filtered configs if cardinality <= max_size, else return None."""
        total = self.total_cardinality()
        if total is None or (max_size is not None and total > max_size):
            return None
        value_lists = [p.discrete_values() for p in self.params]
        names = self.names
        out: list[Config] = []
        for combo in product(*value_lists):  # type: ignore[arg-type]
            cfg = {
                name: (dict(val) if isinstance(val, dict) else val)
                for name, val in zip(names, combo)
            }
            if self.passes_pre_filter(cfg):
                out.append(cfg)
        return out

    def sample_raw(self, rng: np.random.Generator) -> Config:
        return {p.name: p.sample(rng) for p in self.params}

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        exclude: set[tuple[Any, ...]] | None = None,
        validate: bool = True,
        max_attempts: int | None = None,
    ) -> list[Config]:
        """Draw up to n distinct configs passing pre_filter (and optionally validator)."""
        seen = set(exclude) if exclude is not None else set()
        limit = max_attempts if max_attempts is not None else max(n * 200, 2000)
        out: list[Config] = []
        for _ in range(limit):
            if len(out) >= n:
                break
            cfg = self.sample_raw(rng)
            key = canonical_key(cfg)
            if key in seen:
                continue
            if not self.passes_pre_filter(cfg):
                continue
            if validate and not self.is_valid(cfg):
                continue
            seen.add(key)
            out.append(cfg)
        return out

    def crossover(self, a: Config, b: Config, rng: np.random.Generator) -> Config:
        """Uniform crossover across parameters."""
        child: Config = {}
        for p in self.params:
            src = a if rng.random() < 0.5 else b
            val = src[p.name]
            child[p.name] = dict(val) if isinstance(val, dict) else val
        return child

    def mutate(self, config: Config, rng: np.random.Generator, mut_rate: float) -> Config:
        """Mutate each parameter independently with probability mut_rate (at least one)."""
        child = {k: (dict(v) if isinstance(v, dict) else v) for k, v in config.items()}
        mutated = False
        for p in self.params:
            if rng.random() < mut_rate:
                child[p.name] = p.mutate(child[p.name], rng)
                mutated = True
        if not mutated:
            pick = self.params[int(rng.integers(len(self.params)))]
            child[pick.name] = pick.mutate(child[pick.name], rng)
        return child


def _infer_params_from_candidates(candidates: Sequence[Config]) -> list[Parameter]:
    """Infer Parameter specs from an explicit list of candidate config dicts."""
    keys = sorted({k for c in candidates for k in c})
    params: list[Parameter] = []
    for k in keys:
        seen_keys: dict[Any, Any] = {}
        for c in candidates:
            if k in c:
                val = c[k]
                ck = canonical_value(val)
                if ck not in seen_keys:
                    seen_keys[ck] = val
        vals = list(seen_keys.values())
        if all(isinstance(v, dict) for v in vals):
            params.append(CompoundParam(k, vals))
        elif all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in vals):
            sorted_vals = sorted(int(v) for v in vals)
            params.append(IntParam(k, sorted_vals))
        elif all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in vals):
            sorted_vals = sorted(float(v) for v in vals)
            params.append(FloatParam(k, values=sorted_vals))
        else:
            params.append(ChoiceParam(k, vals))
    return params


class FinitePool(SearchSpace):
    """SearchSpace over an explicit finite pool of candidate dicts (e.g. pre-compiled configs)."""

    def __init__(
        self,
        candidates: Iterable[Config],
        *,
        params: Sequence[Parameter] | None = None,
        pre_filter: Predicate | None = None,
        validator: Predicate | None = None,
    ) -> None:
        pool_list = [dict(c) for c in candidates]
        if not pool_list:
            raise ValueError("FinitePool requires at least one candidate")
        inferred = list(params) if params is not None else _infer_params_from_candidates(pool_list)
        super().__init__(inferred, pre_filter=pre_filter, validator=validator)
        deduped: list[Config] = []
        seen: set[tuple[Any, ...]] = set()
        for c in pool_list:
            ck = canonical_key(c)
            if ck not in seen and self.passes_pre_filter(c):
                seen.add(ck)
                deduped.append(c)
        self._pool: list[Config] = deduped

    def total_cardinality(self) -> int:
        return len(self._pool)

    def enumerate(self, max_size: int | None = None) -> list[Config] | None:
        if max_size is not None and len(self._pool) > max_size:
            return None
        return [dict(c) for c in self._pool]

    def sample_raw(self, rng: np.random.Generator) -> Config:
        return dict(self._pool[int(rng.integers(len(self._pool)))])

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        exclude: set[tuple[Any, ...]] | None = None,
        validate: bool = True,
        max_attempts: int | None = None,
    ) -> list[Config]:
        seen = set(exclude) if exclude is not None else set()
        order = rng.permutation(len(self._pool))
        out: list[Config] = []
        for idx in order:
            if len(out) >= n:
                break
            cfg = self._pool[int(idx)]
            ck = canonical_key(cfg)
            if ck in seen:
                continue
            if validate and not self.is_valid(cfg):
                continue
            seen.add(ck)
            out.append(dict(cfg))
        return out
