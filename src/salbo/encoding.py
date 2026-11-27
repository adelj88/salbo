"""Mixed numeric / one-hot feature encoder with CompoundParam unpacking and context features."""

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
    canonical_value,
)


class MixedEncoder:
    """Encodes configs (and optional context dicts) into float64 feature matrices for tree models.

    Numeric parameters become scalar features (optionally log2-scaled); categorical parameters
    become one-hot columns; CompoundParam dicts are recursively unpacked into numeric/one-hot
    sub-features so tree surrogates exploit shared structure across coupled bundles.
    """

    def __init__(
        self,
        space: SearchSpace,
        *,
        context_keys: Sequence[str] | None = None,
        log_context_keys: Sequence[str] | None = None,
    ) -> None:
        self.space = space
        self._context_keys: tuple[str, ...] = tuple(context_keys) if context_keys else ()
        self._log_context_keys: set[str] = set(log_context_keys) if log_context_keys else set()
        self._specs: list[tuple[str, str, Any]] = []
        self._build_specs()

    def _build_specs(self) -> None:
        for p in self.space.params:
            if isinstance(p, IntParam):
                self._specs.append((p.name, "log_num" if p.log else "num", None))
            elif isinstance(p, FloatParam):
                self._specs.append((p.name, "log_num" if p.log else "num", None))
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
                        self._specs.append((f"{p.name}[{idx}]", "seq_num", (p.name, idx)))
                else:
                    self._specs.append((p.name, "onehot", [canonical_value(c) for c in choices]))
            elif isinstance(p, CompoundParam):
                self._add_compound_specs(p)
            else:
                raise TypeError(f"Unsupported Parameter type: {type(p).__name__}")

    def _add_compound_specs(self, param: CompoundParam) -> None:
        sub_keys = sorted({k for b in param.bundles for k in b})
        for sk in sub_keys:
            raw_vals = [b.get(sk) for b in param.bundles]
            non_none = [v for v in raw_vals if v is not None]
            if not non_none:
                continue
            if all(isinstance(v, bool) for v in non_none):
                self._specs.append((f"{param.name}.{sk}", "compound_bool", (param.name, sk)))
            elif all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in non_none):
                self._specs.append((f"{param.name}.{sk}", "compound_num", (param.name, sk)))
            elif all(isinstance(v, (list, tuple)) for v in non_none) and len({len(v) for v in non_none}) == 1:
                length = len(non_none[0])
                if all(
                    isinstance(el, (int, float, np.number)) and not isinstance(el, bool)
                    for v in non_none
                    for el in v
                ):
                    for idx in range(length):
                        self._specs.append(
                            (f"{param.name}.{sk}[{idx}]", "compound_seq_num", (param.name, sk, idx))
                        )
                    continue
                cats = sorted({canonical_value(v) for v in raw_vals}, key=str)
                self._specs.append((f"{param.name}.{sk}", "compound_onehot", (param.name, sk, cats)))
            else:
                cats = sorted({canonical_value(v) for v in raw_vals}, key=str)
                self._specs.append((f"{param.name}.{sk}", "compound_onehot", (param.name, sk, cats)))

    def ensure_context_keys(self, context: dict[str, Any] | None) -> None:
        """Lazily bind context keys from the first observed context if not explicitly specified."""
        if context is None or self._context_keys:
            return
        self._context_keys = tuple(sorted(context.keys()))

    @property
    def feature_names(self) -> list[str]:
        """Human-readable names matching the exact columns produced by `transform()`."""
        names: list[str] = []
        for name, kind, meta in self._specs:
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

    def _encode_one(self, config: Config, context: dict[str, Any] | None) -> list[float]:
        row: list[float] = []
        for name, kind, meta in self._specs:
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

        if self._context_keys:
            ctx = context or {}
            for ck in self._context_keys:
                val = float(ctx.get(ck, 0.0))
                if ck in self._log_context_keys:
                    row.append(math.log2(max(val, 1e-12)))
                else:
                    row.append(val)
        return row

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
            rows = [self._encode_one(cfg, ctx) for cfg, ctx in zip(configs, contexts)]
        else:
            rows = [self._encode_one(cfg, None) for cfg in configs]
        return np.asarray(rows, dtype=np.float64)
