"""Mixed numeric / one-hot feature encoder with caching, CompoundParam unpacking, and context features."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .space import (
    ChoiceParam,
    CompoundParam,
    Config,
    FloatParam,
    IntParam,
    SearchSpace,
    canonical_key,
    canonical_value,
)

# Small discrete integer sets get both numeric/log ordering AND one-hot indicators so tree
# surrogates can isolate a single level (e.g. block_k == 16) in 1 split instead of 2.
SMALL_DISCRETE_ONEHOT_MAX: int = 8


class MixedEncoder:
    """Encodes configs (and optional context dicts) into float64 feature matrices for tree models.

    Numeric parameters become scalar features (optionally log2-scaled), with auxiliary one-hot
    indicators for small discrete integer sets (`<= 8` values); categorical parameters become
    one-hot columns; CompoundParam dicts are recursively unpacked into numeric/one-hot
    sub-features. Encoded config rows are cached by `canonical_key(cfg)` for fast multi-context
    evaluation.
    """

    def __init__(
        self,
        space: SearchSpace,
        *,
        context_keys: Sequence[str] | None = None,
        log_context_keys: Sequence[str] | None = None,
        onehot_small_int: bool = True,
    ) -> None:
        self.space = space
        self._context_keys: tuple[str, ...] = tuple(context_keys) if context_keys else ()
        self._log_context_keys: set[str] = set(log_context_keys) if log_context_keys else set()
        self._onehot_small_int = bool(onehot_small_int)
        self._specs: list[tuple[str, str, Any, int]] = []
        self._col_to_param_index: list[int] = []
        self._cfg_cache: dict[tuple[Any, ...], np.ndarray] = {}
        self._ctx_cache: dict[tuple[Any, ...], np.ndarray] = {}
        self._build_specs()

    def _add_spec(self, name: str, kind: str, meta: Any, param_idx: int) -> None:
        self._specs.append((name, kind, meta, param_idx))
        if kind == "onehot":
            self._col_to_param_index.extend([param_idx] * len(meta))
        elif kind == "compound_onehot":
            self._col_to_param_index.extend([param_idx] * len(meta[2]))
        else:
            self._col_to_param_index.append(param_idx)

    def _build_specs(self) -> None:
        for param_idx, p in enumerate(self.space.params):
            if isinstance(p, IntParam):
                self._add_spec(p.name, "log_num" if p.log else "num", None, param_idx)
                dvals = p.discrete_values()
                if (
                    self._onehot_small_int
                    and dvals is not None
                    and 2 <= len(dvals) <= SMALL_DISCRETE_ONEHOT_MAX
                ):
                    self._add_spec(
                        p.name,
                        "onehot",
                        [canonical_value(int(v)) for v in dvals],
                        param_idx,
                    )
            elif isinstance(p, FloatParam):
                self._add_spec(p.name, "log_num" if p.log else "num", None, param_idx)
            elif isinstance(p, ChoiceParam):
                choices = list(p.choices)
                if (
                    choices
                    and all(isinstance(v, (list, tuple)) for v in choices)
                    and len({len(v) for v in choices}) == 1
                    and len(choices[0]) > 0
                    and all(
                        isinstance(el, (int, float, np.number)) and not isinstance(el, bool)
                        for v in choices
                        for el in v
                    )
                ):
                    for idx in range(len(choices[0])):
                        self._add_spec(f"{p.name}[{idx}]", "seq_num", (p.name, idx), param_idx)
                else:
                    self._add_spec(p.name, "onehot", [canonical_value(c) for c in choices], param_idx)
            elif isinstance(p, CompoundParam):
                self._add_compound_specs(p, param_idx)
            else:
                raise TypeError(f"Unsupported Parameter type: {type(p).__name__}")

    def _add_compound_specs(self, param: CompoundParam, param_idx: int) -> None:
        sub_keys = sorted({k for b in param.bundles for k in b})
        for sk in sub_keys:
            raw_vals = [b.get(sk) for b in param.bundles]
            non_none = [v for v in raw_vals if v is not None]
            if not non_none:
                continue
            if all(isinstance(v, bool) for v in non_none):
                self._add_spec(f"{param.name}.{sk}", "compound_bool", (param.name, sk), param_idx)
            elif all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in non_none):
                self._add_spec(f"{param.name}.{sk}", "compound_num", (param.name, sk), param_idx)
            elif all(isinstance(v, (list, tuple)) for v in non_none) and len({len(v) for v in non_none}) == 1:
                length = len(non_none[0])
                if all(
                    isinstance(el, (int, float, np.number)) and not isinstance(el, bool)
                    for v in non_none
                    for el in v
                ):
                    for idx in range(length):
                        self._add_spec(
                            f"{param.name}.{sk}[{idx}]",
                            "compound_seq_num",
                            (param.name, sk, idx),
                            param_idx,
                        )
                    continue
                cats = sorted({canonical_value(v) for v in raw_vals}, key=str)
                self._add_spec(f"{param.name}.{sk}", "compound_onehot", (param.name, sk, cats), param_idx)
            else:
                cats = sorted({canonical_value(v) for v in raw_vals}, key=str)
                self._add_spec(f"{param.name}.{sk}", "compound_onehot", (param.name, sk, cats), param_idx)

    def ensure_context_keys(self, context: dict[str, Any] | None) -> None:
        """Lazily bind context keys from the first observed context if not explicitly specified."""
        if context is None or self._context_keys:
            return
        self._context_keys = tuple(sorted(context.keys()))
        self._ctx_cache.clear()

    @property
    def config_dim(self) -> int:
        """Number of encoded config feature columns (excluding context columns)."""
        return len(self._col_to_param_index)

    @property
    def context_col_indices(self) -> tuple[int, ...]:
        """Column indices corresponding to context features in `transform()` output."""
        base = self.config_dim
        return tuple(range(base, base + len(self._context_keys)))

    @property
    def col_to_param_index(self) -> list[int]:
        """Mapping from each feature column index to `SearchSpace.params` index (`-1` for context)."""
        return list(self._col_to_param_index) + [-1] * len(self._context_keys)

    @property
    def feature_names(self) -> list[str]:
        """Human-readable names matching the exact columns produced by `transform()`."""
        names: list[str] = []
        for name, kind, meta, _ in self._specs:
            if kind in ("num", "log_num", "seq_num", "compound_bool", "compound_num", "compound_seq_num"):
                names.append(name)
            elif kind == "onehot":
                for cat in meta:
                    names.append(f"{name}={cat}")
            elif kind == "compound_onehot":
                _, _, cats = meta
                for cat in cats:
                    names.append(f"{name}={cat}")
        for ck in self._context_keys:
            names.append(f"ctx.{ck}")
        return names

    def _encode_config_row(self, config: Config) -> np.ndarray:
        ck_cfg = canonical_key(config)
        cached = self._cfg_cache.get(ck_cfg)
        if cached is not None:
            return cached
        row: list[float] = []
        for name, kind, meta, _ in self._specs:
            if kind == "num":
                val = config.get(name, 0.0)
                row.append(0.0 if val is None else float(val))
            elif kind == "log_num":
                val = float(config[name])
                row.append(math.log2(max(val, 1e-12)))
            elif kind == "seq_num":
                p_name, idx = meta
                seq = config.get(p_name)
                row.append(0.0 if (seq is None or idx >= len(seq)) else float(seq[idx]))
            elif kind == "onehot":
                ck = canonical_value(config.get(name))
                for cat in meta:
                    row.append(1.0 if ck == cat else 0.0)
            elif kind == "compound_bool":
                p_name, sk = meta
                bundle = config.get(p_name, {})
                val = bundle.get(sk)
                row.append(-1.0 if val is None else (1.0 if val else 0.0))
            elif kind == "compound_num":
                p_name, sk = meta
                bundle = config.get(p_name, {})
                val = bundle.get(sk)
                row.append(0.0 if val is None else float(val))
            elif kind == "compound_seq_num":
                p_name, sk, idx = meta
                bundle = config.get(p_name, {})
                seq = bundle.get(sk)
                row.append(0.0 if seq is None else float(seq[idx]))
            elif kind == "compound_onehot":
                p_name, sk, cats = meta
                bundle = config.get(p_name, {})
                ck = canonical_value(bundle.get(sk))
                for cat in cats:
                    row.append(1.0 if ck == cat else 0.0)
        arr = np.asarray(row, dtype=np.float64)
        self._cfg_cache[ck_cfg] = arr
        return arr

    def _encode_context_row(self, context: dict[str, Any] | None) -> np.ndarray:
        ctx = context or {}
        ck_ctx = canonical_key({}, ctx)
        cached = self._ctx_cache.get(ck_ctx)
        if cached is not None:
            return cached
        row: list[float] = []
        for ck in self._context_keys:
            val = float(ctx.get(ck, 0.0))
            if ck in self._log_context_keys:
                row.append(math.log2(max(val, 1e-12)))
            else:
                row.append(val)
        arr = np.asarray(row, dtype=np.float64)
        self._ctx_cache[ck_ctx] = arr
        return arr

    def transform(
        self,
        configs: Sequence[Config],
        contexts: Sequence[dict[str, Any] | None] | None = None,
    ) -> np.ndarray:
        """Encode a sequence of configs (and optional aligned contexts) to an (N, D) float64 array."""
        if not configs:
            return np.empty((0, 0), dtype=np.float64)
        if contexts is not None:
            if len(contexts) != len(configs):
                raise ValueError(
                    f"contexts length ({len(contexts)}) must match configs length ({len(configs)})"
                )
            for c in contexts:
                if c is not None:
                    self.ensure_context_keys(c)
                    break

        cfg_mat = np.vstack([self._encode_config_row(cfg) for cfg in configs])
        if not self._context_keys:
            return cfg_mat
        if contexts is None:
            zero_ctx = np.tile(self._encode_context_row(None), (len(configs), 1))
            return np.hstack([cfg_mat, zero_ctx])
        ctx_mat = np.vstack([self._encode_context_row(ctx) for ctx in contexts])
        return np.hstack([cfg_mat, ctx_mat])
