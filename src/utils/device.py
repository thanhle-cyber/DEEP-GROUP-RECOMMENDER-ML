"""CPU/GPU auto-detection."""

from __future__ import annotations

import torch


def get_device(spec: str = "auto") -> torch.device:
    """Resolve a device spec.

    ``auto`` -> ``cuda`` if available, else ``mps`` (Apple) if available, else ``cpu``.
    Any other value is passed to :class:`torch.device` directly, with a safe
    fallback to CPU when the requested backend is unavailable.
    """
    spec = (spec or "auto").lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    if spec == "mps" and not (
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    ):
        return torch.device("cpu")
    return torch.device(spec)


def device_report(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    return device.type
