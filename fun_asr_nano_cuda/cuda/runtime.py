"""Capability decisions that do not require importing a CUDA runtime."""
from dataclasses import dataclass, field
from collections import Counter
import sys

from .. import MAX_BATCH_SIZE

# One warp reduces a row, with at most 16 FP32 logits per lane.
MAX_ATTENTION_SLOTS = 512


def architecture(capability, supported):
    major, minor = capability
    sm = major * 10 + minor
    if major < 8 or sm not in supported:
        raise ValueError(f"NVRTC 无法为 sm_{sm} 生成原生 BF16 代码")
    return f"sm_{sm}"


def attention_allowed(backend, batch, capacity):
    if not (1 <= batch <= MAX_BATCH_SIZE and 1 <= capacity <= MAX_ATTENTION_SLOTS):
        return False
    # Missing precision controls mean we cannot establish the reduction contract.
    reduction = getattr(backend, "fp16_bf16_reduction_math_sdp_allowed", None)
    math_enabled = getattr(backend, "math_sdp_enabled", None)
    return (
        callable(reduction)
        and not reduction()
        and getattr(getattr(backend, "matmul", None), "allow_tf32", True) is False
        and callable(math_enabled)
        and math_enabled()
    )


@dataclass
class Runtime:
    disabled: set[str] = field(default_factory=set)
    used: Counter = field(default_factory=Counter)
    verified: set[tuple] = field(default_factory=set)
    # One stream and one model per request. Bound retained graph memory to one layout.
    _graph: tuple | None = field(default=None, init=False, repr=False)

    def remember_graph(self, layout, inputs, *, fused, attention):
        if "graph-reuse" not in self.disabled and "graph" not in self.disabled:
            self._graph = (layout, inputs, fused, attention)

    def discard_incompatible_graph(self, layout):
        """Free stale KV tensors before prefill without counting a graph replay."""
        if self._graph is None:
            return
        previous, _, fused, attention = self._graph
        if (
            previous != layout
            or "graph-reuse" in self.disabled
            or "graph" in self.disabled
            or (fused and "fused" in self.disabled)
            or (attention and "attention" in self.disabled)
        ):
            self.drop_graph()

    def lookup_graph(self, layout):
        self.discard_incompatible_graph(layout)
        if self._graph is None:
            return None
        _, inputs, fused, attention = self._graph
        self.used["graph-reuse"] += 1
        self.used["graph"] += 1
        if fused:
            self.used["fused"] += 1
        if attention:
            self.used["attention"] += 1
        return inputs

    def drop_graph(self):
        self._graph = None

    def skip(self, feature, reason):
        if feature not in self.disabled:
            self.disabled.add(feature)
            print(f"停用 {feature}，其余优化继续使用。原因：{reason}", file=sys.stderr)

    def optional(self, name, factory, shape, check):
        if name in self.disabled:
            return None
        try:
            module = factory()
            key = (name, shape)
            if key not in self.verified:
                check(module)
                self.verified.add(key)
            self.used[name] += 1
            return module
        except (OSError, ImportError, AttributeError, RuntimeError, ValueError) as exc:
            self.skip(name, exc)
            return None

    def summary(self):
        labels = (
            ("graph", "CUDA Graph"),
            ("graph-reuse", "其中复用"),
            ("fused", "融合算子"),
            ("attention", "自定义 Attention"),
        )
        return "，".join(f"{label} {self.used[key]} 批" for key, label in labels)
