"""Parameter definitions and search spaces for salbo."""

from __future__ import annotations

from dataclasses import dataclass, field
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


def _build_numeric_vector_neighbors(choices: tuple[Any, ...]) -> tuple[tuple[int, ...], ...] | None:
    """Precompute 1-coordinate / nearest-L1 neighbors when choices are equal-length numeric vectors."""
    n = len(choices)
    if n <= 2:
        return None
    if not all(isinstance(v, (list, tuple)) for v in choices):
        return None
    length = len(choices[0])
    if length == 0 or any(len(v) != length for v in choices):
        return None
    if not all(
        isinstance(el, (int, float, np.number)) and not isinstance(el, bool)
        for v in choices
        for el in v
    ):
        return None

    arr = np.asarray(choices, dtype=np.float64)
    # Normalize each varying coordinate so L1 distance treats all axes comparably.
    span = np.ptp(arr, axis=0)
    varying = span > 1e-12
    if not np.any(varying):
        return None
    norm = (arr[:, varying] - np.min(arr[:, varying], axis=0)) / span[varying]
    raw_var = arr[:, varying]

    neighbors: list[tuple[int, ...]] = []
    for i in range(n):
        diff_mask = np.abs(raw_var - raw_var[i]) > 1e-12
        hamming = np.sum(diff_mask, axis=1)
        l1 = np.sum(np.abs(norm - norm[i]), axis=1)
        # Prefer choices differing in exactly 1 varying coordinate; keep the closest on each axis.
        one_coord = np.where(hamming == 1)[0]
        if one_coord.size > 0:
            picked: set[int] = set()
            for col in range(raw_var.shape[1]):
                axis_idx = one_coord[diff_mask[one_coord, col]]
                if axis_idx.size == 0:
                    continue
                deltas = raw_var[axis_idx, col] - raw_var[i, col]
                neg = axis_idx[deltas < 0]
                pos = axis_idx[deltas > 0]
                if neg.size > 0:
                    picked.add(int(neg[int(np.argmax(raw_var[neg, col]))]))
                if pos.size > 0:
                    picked.add(int(pos[int(np.argmin(raw_var[pos, col]))]))
            if picked:
                neighbors.append(tuple(sorted(picked)))
                continue
        # Fallback when no 1-coordinate neighbors exist: up to 4 nearest by normalized L1.
        order = np.argsort(l1)
        nearest = [int(j) for j in order if int(j) != i][:4]
        neighbors.append(tuple(nearest))
    return tuple(neighbors)


@dataclass(frozen=True)
class ChoiceParam(Parameter):
    """Categorical or structured-vector discrete parameter (strings, bools, numeric tuples, etc.)."""

    name: str
    choices: tuple[Any, ...]
    _neighbors: tuple[tuple[int, ...], ...] | None = field(default=None, repr=False, compare=False)

    def __init__(self, name: str, choices: Sequence[Any]) -> None:
        resolved = tuple(choices)
        if not resolved:
            raise ValueError(f"ChoiceParam '{name}' has no choices")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "choices", resolved)
        object.__setattr__(self, "_neighbors", _build_numeric_vector_neighbors(resolved))

    def sample(self, rng: np.random.Generator) -> Any:
        return self.choices[int(rng.integers(len(self.choices)))]

    def neighbor_values(self, value: Any) -> list[Any] | None:
        """Return immediate coordinate neighbors when choices are numeric vectors, else None."""
        if self._neighbors is None:
            return None
        try:
            idx = self.choices.index(value)
        except ValueError:
            return None
        return [self.choices[j] for j in self._neighbors[idx]]

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        if len(self.choices) == 1:
            return self.choices[0]
        idx = self.choices.index(value)
        if self._neighbors is not None and self._neighbors[idx] and rng.random() < 0.6:
            nbs = self._neighbors[idx]
            return self.choices[nbs[int(rng.integers(len(nbs)))]]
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
        if self.pre_filter is None:
            return True
        try:
            return bool(self.pre_filter(config))
        except Exception:
            return False

    def is_valid(self, config: Config) -> bool:
        if not self.passes_pre_filter(config):
            return False
        if self.validator is None:
            return True
        try:
            return bool(self.validator(config))
        except Exception:
            return False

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

    def _stratified_block(self, block_n: int, rng: np.random.Generator) -> list[Config]:
        """Generate `block_n` rows with exact marginal stratification |count_j - block_n/k| <= 1."""
        columns: dict[str, list[Any]] = {}
        for p in self.params:
            dvals = p.discrete_values()
            if dvals is not None:
                k = len(dvals)
                col: list[Any] = []
                full_reps, rem = divmod(block_n, k)
                for _ in range(full_reps):
                    for idx in rng.permutation(k):
                        val = dvals[int(idx)]
                        col.append(dict(val) if isinstance(val, dict) else val)
                if rem > 0:
                    for idx in rng.permutation(k)[:rem]:
                        val = dvals[int(idx)]
                        col.append(dict(val) if isinstance(val, dict) else val)
                rng.shuffle(col)
                columns[p.name] = col
            elif isinstance(p, IntParam) and p.low is not None and p.high is not None:
                edges = np.linspace(0.0, 1.0, block_n + 1)
                u = edges[:-1] + rng.random(block_n) * (1.0 / block_n)
                rng.shuffle(u)
                if p.log and p.low > 0:
                    vals_f = np.exp(
                        math.log(p.low) + u * (math.log(p.high) - math.log(p.low))
                    )
                    col = [int(np.clip(round(v), p.low, p.high)) for v in vals_f]
                else:
                    col = [
                        int(np.clip(round(p.low + ui * (p.high - p.low)), p.low, p.high))
                        for ui in u
                    ]
                columns[p.name] = col
            elif isinstance(p, FloatParam) and p.low is not None and p.high is not None:
                edges = np.linspace(0.0, 1.0, block_n + 1)
                u = edges[:-1] + rng.random(block_n) * (1.0 / block_n)
                rng.shuffle(u)
                if p.log and p.low > 0:
                    col = [
                        float(math.exp(math.log(p.low) + ui * (math.log(p.high) - math.log(p.low))))
                        for ui in u
                    ]
                else:
                    col = [float(p.low + ui * (p.high - p.low)) for ui in u]
                columns[p.name] = col
            else:
                columns[p.name] = [p.sample(rng) for _ in range(block_n)]

        return [{p.name: columns[p.name][row_idx] for p in self.params} for row_idx in range(block_n)]

    def sample_stratified(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        exclude: set[tuple[Any, ...]] | None = None,
        validate: bool = True,
    ) -> list[Config]:
        """Draw up to n space-filling (Latin-Hypercube / stratified) distinct valid configs."""
        if n <= 0:
            return []
        seen = set(exclude) if exclude is not None else set()
        # Keep the primary n-row stratified block intact before touching overflow rows so
        # unconstrained spaces satisfy exact discrepancy |count_j - n/k| <= 1 on every column.
        rows = self._stratified_block(n, rng) + self._stratified_block(max(n, 8), rng)
        out: list[Config] = []
        for cfg in rows:
            if len(out) >= n:
                break
            key = canonical_key(cfg)
            if key in seen or not self.passes_pre_filter(cfg):
                continue
            if validate and not self.is_valid(cfg):
                continue
            seen.add(key)
            out.append(cfg)

        if len(out) < n:
            out.extend(self.sample(n - len(out), rng, exclude=seen, validate=validate))
        return out

    def local_neighbors(
        self,
        config: Config,
        rng: np.random.Generator,
        *,
        max_per_param: int = 8,
    ) -> list[Config]:
        """Return valid 1-coordinate neighbors of `config` (SMAC3 local search operator)."""
        neighbors: list[Config] = []
        for p in self.params:
            cur_val = config[p.name]
            dvals = p.discrete_values()
            alts: list[Any] = []
            if dvals is not None:
                cur_key = canonical_value(cur_val)
                nbs = p.neighbor_values(cur_val) if isinstance(p, ChoiceParam) else None
                if nbs is not None:
                    others = [v for v in nbs if canonical_value(v) != cur_key]
                else:
                    others = [v for v in dvals if canonical_value(v) != cur_key]
                if len(others) > max_per_param:
                    pick_idx = rng.choice(len(others), size=max_per_param, replace=False)
                    others = [others[int(i)] for i in pick_idx]
                alts = [dict(v) if isinstance(v, dict) else v for v in others]
            elif isinstance(p, IntParam) and p.low is not None and p.high is not None:
                step = max(1, int(round(0.1 * (p.high - p.low))))
                cands = {
                    int(np.clip(int(cur_val) + delta, p.low, p.high))
                    for delta in (-step, -1, 1, step)
                }
                cands.discard(int(cur_val))
                alts = sorted(cands)
            elif isinstance(p, FloatParam) and p.low is not None and p.high is not None:
                if p.log and p.low > 0:
                    lo, hi = math.log(p.low), math.log(p.high)
                    cur_l = math.log(float(cur_val))
                    step = 0.1 * (hi - lo)
                    alts = [
                        float(math.exp(np.clip(cur_l + d, lo, hi)))
                        for d in (-step, step)
                    ]
                else:
                    step = 0.1 * (p.high - p.low)
                    alts = [
                        float(np.clip(float(cur_val) + d, p.low, p.high))
                        for d in (-step, step)
                    ]
            for alt in alts:
                nb = {
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in config.items()
                }
                nb[p.name] = alt
                if self.passes_pre_filter(nb):
                    neighbors.append(nb)
        return neighbors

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
        self._pool_keys: set[tuple[Any, ...]] = seen

    def passes_pre_filter(self, config: Config) -> bool:
        if hasattr(self, "_pool_keys") and canonical_key(config) not in self._pool_keys:
            return False
        return super().passes_pre_filter(config)

    def total_cardinality(self) -> int:
        return len(self._pool)

    def enumerate(self, max_size: int | None = None) -> list[Config] | None:
        if max_size is not None and len(self._pool) > max_size:
            return None
        return [dict(c) for c in self._pool]

    def sample_raw(self, rng: np.random.Generator) -> Config:
        return dict(self._pool[int(rng.integers(len(self._pool)))])

    def sample_stratified(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        exclude: set[tuple[Any, ...]] | None = None,
        validate: bool = True,
    ) -> list[Config]:
        """Draw up to n configs from the finite pool maximizing marginal level coverage."""
        if n <= 0:
            return []
        seen = set(exclude) if exclude is not None else set()
        # Evaluate marginal coverage over a shuffled candidate window to stay O(n * window) fast.
        window = min(len(self._pool), max(n * 32, 512))
        perm = rng.permutation(len(self._pool))
        cands: list[Config] = []
        for idx in perm:
            if len(cands) >= window:
                break
            cfg = self._pool[int(idx)]
            ck = canonical_key(cfg)
            if ck in seen:
                continue
            if validate and not self.is_valid(cfg):
                continue
            cands.append(cfg)
        if not cands:
            return []
        if len(cands) <= n:
            return [dict(c) for c in cands]

        names = self.names
        counts: list[dict[Any, int]] = [{} for _ in names]
        cand_vals = [[canonical_value(c[name]) for name in names] for c in cands]
        used = [False] * len(cands)
        out: list[Config] = []

        for _ in range(n):
            best_i = -1
            best_score = -1.0
            for i, vals in enumerate(cand_vals):
                if used[i]:
                    continue
                # Score favors covering least-seen values across all parameter dimensions.
                score = sum(1.0 / (1.0 + counts[j].get(v, 0)) for j, v in enumerate(vals))
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i < 0:
                break
            used[best_i] = True
            for j, v in enumerate(cand_vals[best_i]):
                counts[j][v] = counts[j].get(v, 0) + 1
            out.append(dict(cands[best_i]))
        return out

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
