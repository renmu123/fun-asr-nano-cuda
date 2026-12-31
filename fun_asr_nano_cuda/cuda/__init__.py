"""CUDA inference for the Nano checkpoint. Keep this module free of ML imports."""

UNSUPPORTED = 75
RETRY_IMPORT = 76
RETRY_LOADER = 77
FEATURES = (
    "omp-sleep",
    "lazy-import",
    "fast-load",
    "meta-init",
    "compact-encoder",
    "cuda-vad",
    "fast-vad",
    "graph",
    "graph-reuse",
    "fused",
    "attention",
)


class Unsupported(Exception):
    """The worker cannot run this request. No subtitle files have been written."""
