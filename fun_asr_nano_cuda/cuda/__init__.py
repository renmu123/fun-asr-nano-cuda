"""Isolated CUDA inference for the pinned Nano checkpoint."""

UNSUPPORTED = 75


class Unsupported(Exception):
    """The worker cannot run this request. No subtitle files have been written."""
