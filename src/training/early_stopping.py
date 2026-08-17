"""Early stopping with best-weight restore."""

from __future__ import annotations

import copy
from typing import Any, Dict


class EarlyStopping:
    """Stop when the monitored metric stops improving.

    Parameters
    ----------
    patience
        Epochs without improvement before stopping.
    min_delta
        Minimum change that counts as an improvement.
    mode
        ``"min"`` (default, for error metrics) or ``"max"``.
    restore_best
        Keep a CPU copy of the best ``state_dict`` and expose it via
        :attr:`best_state`.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = "min",
        restore_best: bool = True,
    ):
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.restore_best = bool(restore_best)
        self.best: float | None = None
        self.best_epoch: int = -1
        self.best_state: Dict[str, Any] | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, value: float, epoch: int = -1, model=None) -> bool:
        """Register a monitored value. Returns ``True`` if it was an improvement."""
        improved = self._improved(float(value))
        if improved:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.counter = 0
            if self.restore_best and model is not None:
                self.best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved

    def restore(self, model) -> bool:
        """Load the best weights back into *model*; ``True`` if anything was loaded."""
        if self.best_state is None:
            return False
        model.load_state_dict(copy.deepcopy(self.best_state))
        return True
