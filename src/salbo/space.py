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


def _build_numeric_vector_structure(
    choices: tuple[Any, ...],
) -> tuple[
    tuple[tuple[int, ...], ...] | None,
    np.ndarray | None,
    tuple[int, ...] | None,
    dict[tuple[int, ...], int] | None,
    np.ndarray | None,
]:
    """Precompute coordinate codes and 1-coord / iso-product neighbors for numeric-vector choices."""
    n = len(choices)
    if n <= 2:
        return None, None, None, None, None
    if not all(isinstance(v, (list, tuple)) for v in choices):
        return None, None, None, None, None
    length = len(choices[0])
    if length == 0 or any(len(v) != length for v in choices):
        return None, None, None, None, None
    if not all(
        isinstance(el, (int, float, np.number)) and not isinstance(el, bool)
        for v in choices
        for el in v
    ):
        return None, None, None, None, None

    arr = np.asarray(choices, dtype=np.float64)
    # Normalize each varying coordinate so L1 distance treats all axes comparably.
    span = np.ptp(arr, axis=0)
    varying = span > 1e-12
    if not np.any(varying):
        return None, None, None, None, None
    norm = (arr[:, varying] - np.min(arr[:, varying], axis=0)) / span[varying]
    raw_var = arr[:, varying]

    # Build integer coordinate codes along each varying axis when >= 2 varying axes exist.
    n_var = raw_var.shape[1]
    coord_codes: np.ndarray | None = None
    coord_cards: tuple[int, ...] | None = None
    coord_lookup: dict[tuple[int, ...], int] | None = None
    coord_norm: np.ndarray | None = None
    if n_var >= 2:
        codes = np.empty((n, n_var), dtype=np.int32)
        cards: list[int] = []
        for col in range(n_var):
            uniq, inv = np.unique(raw_var[:, col], return_inverse=True)
            codes[:, col] = inv.astype(np.int32)
            cards.append(int(uniq.size))
        coord_codes = codes
        coord_cards = tuple(cards)
        coord_lookup = {tuple(int(x) for x in codes[i]): i for i in range(n)}
        coord_norm = norm

    neighbors: list[tuple[int, ...]] = []
    for i in range(n):
        diff_mask = np.abs(raw_var - raw_var[i]) > 1e-12
        hamming = np.sum(diff_mask, axis=1)
        l1 = np.sum(np.abs(norm - norm[i]), axis=1)
        # Prefer choices differing in 1 varying coordinate (closest +/-1 on each axis) PLUS
        # iso-product 2-coordinate swaps (v[a]*v[b] == cur[a]*cur[b], e.g. tile/wave trade-offs).
        one_coord = np.where(hamming == 1)[0]
        picked: set[int] = set()
        if one_coord.size > 0:
            for col in range(n_var):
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
        two_coord = np.where(hamming == 2)[0]
        if two_coord.size > 0 and n_var >= 2:
            best_iso: dict[tuple[int, int], tuple[float, int]] = {}
            for j in two_coord:
                cols = np.where(diff_mask[j])[0]
                c0, c1 = int(cols[0]), int(cols[1])
                if raw_var[i, c0] > 0.0 and raw_var[i, c1] > 0.0:
                    if abs(raw_var[j, c0] * raw_var[j, c1] - raw_var[i, c0] * raw_var[i, c1]) <= 1e-9:
                        dist = float(l1[j])
                        pair_key = (c0, c1)
                        if pair_key not in best_iso or dist < best_iso[pair_key][0]:
                            best_iso[pair_key] = (dist, int(j))
            for _, j_idx in best_iso.values():
                picked.add(j_idx)
        if picked:
            neighbors.append(tuple(sorted(picked)))
            continue
        # Fallback when no 1-coordinate neighbors exist: up to 4 nearest by normalized L1.
        order = np.argsort(l1)
        nearest = [int(j) for j in order if int(j) != i][:4]
        neighbors.append(tuple(nearest))
    return tuple(neighbors), coord_codes, coord_cards, coord_lookup, coord_norm


@dataclass(frozen=True)
class ChoiceParam(Parameter):
    """Categorical or structured-vector discrete parameter (strings, bools, numeric tuples, etc.)."""

    name: str
    choices: tuple[Any, ...]
    _neighbors: tuple[tuple[int, ...], ...] | None = field(default=None, repr=False, compare=False)
    _coord_codes: np.ndarray | None = field(default=None, repr=False, compare=False)
    _coord_cards: tuple[int, ...] | None = field(default=None, repr=False, compare=False)
    _coord_lookup: dict[tuple[int, ...], int] | None = field(default=None, repr=False, compare=False)
    _coord_norm: np.ndarray | None = field(default=None, repr=False, compare=False)
    _choice_to_idx: dict[Any, int] = field(default_factory=dict, repr=False, compare=False)

    def __init__(self, name: str, choices: Sequence[Any]) -> None:
        resolved = tuple(choices)
        if not resolved:
            raise ValueError(f"ChoiceParam '{name}' has no choices")
        nbs, codes, cards, lookup, norm = _build_numeric_vector_structure(resolved)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "choices", resolved)
        object.__setattr__(self, "_neighbors", nbs)
        object.__setattr__(self, "_coord_codes", codes)
        object.__setattr__(self, "_coord_cards", cards)
        object.__setattr__(self, "_coord_lookup", lookup)
        object.__setattr__(self, "_coord_norm", norm)
        object.__setattr__(
            self,
            "_choice_to_idx",
            {canonical_value(v): i for i, v in enumerate(resolved)},
        )

    def sample(self, rng: np.random.Generator) -> Any:
        return self.choices[int(rng.integers(len(self.choices)))]

    def neighbor_values(self, value: Any) -> list[Any] | None:
        """Return immediate coordinate neighbors when choices are numeric vectors, else None."""
        if self._neighbors is None:
            return None
        idx = self._choice_to_idx.get(canonical_value(value))
        if idx is None:
            return None
        return [self.choices[j] for j in self._neighbors[idx]]

    def crossover_values(self, va: Any, vb: Any, rng: np.random.Generator) -> Any:
        """Recombine two numeric-vector choices within their valid coordinate box."""
        if self._coord_codes is None or self._coord_lookup is None or self._coord_norm is None:
            return va if rng.random() < 0.5 else vb
        ia = self._choice_to_idx.get(canonical_value(va))
        ib = self._choice_to_idx.get(canonical_value(vb))
        if ia is None or ib is None or ia == ib:
            return va
        ca = self._coord_codes[ia]
        cb = self._coord_codes[ib]
        diff = np.where(ca != cb)[0]
        if diff.size < 2:
            return va if rng.random() < 0.5 else vb

        # Draw a non-trivial mask over differing coordinates (at least 1 from a and 1 from b).
        mask = rng.random(diff.size) < 0.5
        if np.all(mask) or not np.any(mask):
            flip = int(rng.integers(diff.size))
            mask[flip] = not mask[flip]
        ct = ca.copy()
        ct[diff[mask]] = cb[diff[mask]]
        hit = self._coord_lookup.get(tuple(int(x) for x in ct))
        if hit is not None:
            return self.choices[hit]

        # Valid-box projection: keep valid choices strictly inside the parent coordinate box.
        in_box = np.all((self._coord_codes == ca) | (self._coord_codes == cb), axis=1)
        in_box[ia] = False
        in_box[ib] = False
        valid_idx = np.where(in_box)[0]
        if valid_idx.size > 0:
            # Target normalized vector mixes parent normalized coordinates along the same mask.
            target_norm = self._coord_norm[ia].copy()
            target_norm[diff[mask]] = self._coord_norm[ib, diff[mask]]
            dists = np.sum(np.abs(self._coord_norm[valid_idx] - target_norm), axis=1)
            min_d = float(np.min(dists))
            tied = valid_idx[dists <= min_d + 1e-12]
            return self.choices[int(tied[int(rng.integers(tied.size))])]
        return va if rng.random() < 0.5 else vb

    def mutate(self, value: Any, rng: np.random.Generator) -> Any:
        if len(self.choices) == 1:
            return self.choices[0]
        idx = self._choice_to_idx.get(canonical_value(value))
        if idx is None:
            return self.sample(rng)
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
        defaults: Mapping[str, Any] | None = None,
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
        self.defaults: Config | None = None
        if defaults:
            resolved_defaults: Config = {}
            for p in self.params:
                if p.name not in defaults:
                    continue
                val = defaults[p.name]
                dvals = p.discrete_values()
                if dvals is not None:
                    vkey = canonical_value(val)
                    matched = next((dv for dv in dvals if canonical_value(dv) == vkey), None)
                    if matched is not None:
                        resolved_defaults[p.name] = dict(matched) if isinstance(matched, dict) else matched
                else:
                    resolved_defaults[p.name] = val
            if resolved_defaults:
                self.defaults = resolved_defaults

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

    def _sparse_default_block(self, block_n: int, rng: np.random.Generator) -> list[Config]:
        """Generate `block_n` default-anchored sparse perturbations for high-dimensional spaces.

        In spaces with >15 knobs, flipping many knobs simultaneously degrades baseline quality
        and causes incompatible collisions. The first `pure_rows` rows establish unpoisoned
        baselines at pure `defaults` (exploring unanchored knobs like tile geometry), while the
        remaining rows deal ALL anchored parameters evenly across sparse rows so 100% of knobs
        receive variance in the initial design instead of starving untouched knobs.
        """
        assert self.defaults is not None
        base_strat = self._stratified_block(block_n, rng)
        out: list[Config] = []
        unanchored = [p.name for p in self.params if p.name not in self.defaults]
        anchored = [p.name for p in self.params if p.name in self.defaults]
        perm = [anchored[int(i)] for i in rng.permutation(len(anchored))] if anchored else []
        cursor = 0
        pure_rows = max(2, block_n // 5) if unanchored else 1
        if pure_rows >= block_n:
            pure_rows = max(0, block_n - 1)
        perturb_rows = max(1, block_n - pure_rows)
        # During initial warmup blocks (block_n >= 8), spread perturbations across all anchored
        # knobs (capped at 8 flips/row to preserve sparsity & feasibility).
        cover_k = (
            min(8, max(2, math.ceil(len(perm) / float(perturb_rows))))
            if (perm and block_n >= 8)
            else 0
        )

        for row_idx in range(block_n):
            cfg: Config = {}
            for p in self.params:
                if p.name in self.defaults:
                    dv = self.defaults[p.name]
                    cfg[p.name] = dict(dv) if isinstance(dv, dict) else dv
                else:
                    sv = base_strat[row_idx][p.name]
                    cfg[p.name] = dict(sv) if isinstance(sv, dict) else sv
            if row_idx < pure_rows:
                out.append(cfg)
                continue
            if perm:
                k_flip = min(len(perm), cover_k) if cover_k > 0 else min(len(perm), int(rng.integers(2, 4)))
                for _ in range(k_flip):
                    pname = perm[cursor % len(perm)]
                    cursor += 1
                    sv = base_strat[row_idx][pname]
                    if canonical_value(sv) == canonical_value(cfg[pname]):
                        sv = self._by_name[pname].mutate(cfg[pname], rng)
                    cfg[pname] = dict(sv) if isinstance(sv, dict) else sv
            out.append(cfg)
        return out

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
        use_sparse = self.defaults is not None and len(self.params) > 15
        if use_sparse:
            rows = self._sparse_default_block(n, rng) + self._sparse_default_block(max(n * 3, 24), rng)
        else:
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
            if use_sparse:
                extra = self._sparse_default_block(max((n - len(out)) * 6, 48), rng)
                for cfg in extra:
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
        param_weights: Mapping[str, float] | None = None,
        priority_params: Sequence[str] | set[str] | None = None,
        max_total: int | None = None,
    ) -> list[Config]:
        """Return valid 1-coordinate neighbors of `config` (SMAC3 local search operator)."""
        params_order = list(self.params)
        prio_set = set(priority_params) if priority_params else set()
        if len(params_order) > 24:
            # Always include unanchored primary knobs (not in defaults) and untested priority
            # knobs first, then sample remaining knobs fairly without alphabetical bias.
            unanchored = [
                p for p in params_order
                if self.defaults is not None and p.name not in self.defaults and p.name not in prio_set
            ]
            prio_list = [p for p in params_order if p.name in prio_set]
            rest_list = [p for p in params_order if p not in unanchored and p.name not in prio_set]
            rng.shuffle(prio_list)
            head = unanchored + prio_list[:6]
            n_pick_rest = max(0, min(len(rest_list), 16 - len(head)))
            if rest_list and n_pick_rest > 0:
                if param_weights is not None:
                    w_arr = np.array([max(1e-6, float(param_weights.get(p.name, 1.0))) for p in rest_list])
                    w_arr /= np.sum(w_arr)
                    chosen_idx = rng.choice(len(rest_list), size=n_pick_rest, replace=False, p=w_arr)
                else:
                    chosen_idx = rng.choice(len(rest_list), size=n_pick_rest, replace=False)
                picked_rest = [rest_list[int(i)] for i in chosen_idx]
            else:
                picked_rest = []
            params_order = head + picked_rest

        neighbors: list[Config] = []
        for p in params_order:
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
        if max_total is not None and len(neighbors) > max_total:
            pick = rng.choice(len(neighbors), size=max_total, replace=False)
            neighbors = [neighbors[int(i)] for i in pick]
        return neighbors

    def crossover(
        self,
        a: Config,
        b: Config,
        rng: np.random.Generator,
        *,
        blocks: Sequence[tuple[int, ...]] | None = None,
    ) -> Config:
        """Block-preserving crossover with valid coordinate-box vector recombination."""
        child: Config = {}
        sparse_bias = self.defaults is not None and len(self.params) > 15
        iter_blocks = blocks if blocks is not None else [(i,) for i in range(len(self.params))]

        for grp in iter_blocks:
            if len(grp) >= 2:
                # Preserve coupled linkage blocks atomically from one parent.
                src = a if rng.random() < 0.5 else b
                for col in grp:
                    p = self.params[col]
                    val = src[p.name]
                    child[p.name] = dict(val) if isinstance(val, dict) else val
                continue
            p = self.params[grp[0]]
            va, vb = a[p.name], b[p.name]
            if isinstance(p, ChoiceParam) and p._coord_codes is not None and canonical_value(va) != canonical_value(vb):
                val = p.crossover_values(va, vb, rng)
            elif sparse_bias and p.name in self.defaults:  # type: ignore[operator]
                def_key = canonical_value(self.defaults[p.name])  # type: ignore[index]
                a_is_def = canonical_value(va) == def_key
                b_is_def = canonical_value(vb) == def_key
                if a_is_def != b_is_def:
                    val = (va if a_is_def else vb) if rng.random() < 0.65 else (vb if a_is_def else va)
                else:
                    val = va if rng.random() < 0.5 else vb
            else:
                val = va if rng.random() < 0.5 else vb
            child[p.name] = dict(val) if isinstance(val, dict) else val
        return child

    def _mutate_param_value(
        self,
        p: Parameter,
        cur_val: Any,
        rng: np.random.Generator,
        *,
        revert_prob: float = 0.5,
    ) -> Any:
        """Mutate one parameter, optionally reverting non-default low-importance knobs to default."""
        if (
            revert_prob > 0.0
            and self.defaults is not None
            and len(self.params) > 15
            and p.name in self.defaults
        ):
            dv = self.defaults[p.name]
            if canonical_value(cur_val) != canonical_value(dv) and rng.random() < revert_prob:
                return dict(dv) if isinstance(dv, dict) else dv
        return p.mutate(cur_val, rng)

    def mutate(
        self,
        config: Config,
        rng: np.random.Generator,
        mut_rate: float,
        *,
        param_weights: Mapping[str, float] | None = None,
    ) -> Config:
        """Mutate parameters independently (optionally weighted by surrogate importance)."""
        child = {k: (dict(v) if isinstance(v, dict) else v) for k, v in config.items()}
        n_params = len(self.params)
        if param_weights is not None and n_params > 1:
            raw = np.array([max(1e-6, float(param_weights.get(p.name, 1.0))) for p in self.params])
            norm = raw / np.sum(raw)
            # Keep expected flips per mutation bounded (~1.5-2.5) even in 50+ knob spaces.
            expected_flips = max(1.0, min(2.5, float(mut_rate) * n_params))
            probs = np.minimum(0.85, norm * expected_flips)
            mutated = False
            for idx, p in enumerate(self.params):
                if rng.random() < probs[idx]:
                    child[p.name] = self._mutate_param_value(p, child[p.name], rng)
                    mutated = True
            if not mutated:
                pick_i = int(rng.choice(n_params, p=norm))
                p = self.params[pick_i]
                child[p.name] = self._mutate_param_value(p, child[p.name], rng)
            return child

        # In high-D spaces (>15 knobs), cap effective per-param rate so mutation stays local.
        eff_rate = min(mut_rate, 2.0 / n_params) if n_params > 15 else mut_rate
        mutated = False
        for p in self.params:
            if rng.random() < eff_rate:
                child[p.name] = self._mutate_param_value(p, child[p.name], rng)
                mutated = True
        if not mutated:
            pick = self.params[int(rng.integers(n_params))]
            child[pick.name] = self._mutate_param_value(pick, child[pick.name], rng)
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
