import math
from typing import Tuple
import numpy as np
from collections import deque


class PaceController:
    def __init__(self, initial_alpha: float = 0.03, min_alpha: float = 0.005, max_alpha: float = 0.150, gain: float = 0.10, band: float = 0.20, window: int = 48) -> None:
        self.rest_alpha = self.current_alpha = initial_alpha
        self.min_alpha, self.max_alpha, self.gain, self.band, self.window = min_alpha, max_alpha, gain, band, window
        self.log_alpha, self.log_rest, self.log_min, self.log_max = math.log(initial_alpha), math.log(initial_alpha), math.log(min_alpha), math.log(max_alpha)
        self.history: deque[float] = deque(maxlen=window)

    def update(self, reconstruction_error: float) -> Tuple[float, float, bool]:
        if not math.isfinite(reconstruction_error):
            return self.current_alpha, 0.5, False
        if len(self.history) < min(12, self.window):
            self.history.append(reconstruction_error)
            return self.current_alpha, 0.5, False
        exceedance_rank = float(np.mean(np.asarray(self.history, dtype=np.float64) >= reconstruction_error))
        self.history.append(reconstruction_error)
        target = self.log_max if exceedance_rank < self.band else (self.log_min if exceedance_rank > 1.0 - self.band else self.log_rest)
        self.log_alpha = float(np.clip(self.log_alpha + self.gain * (target - self.log_alpha), self.log_min, self.log_max))
        self.current_alpha = float(np.clip(math.exp(self.log_alpha), self.min_alpha, self.max_alpha))
        return self.current_alpha, exceedance_rank, True

    def standardized_surprise(self, reconstruction_error: float) -> float:
        """Return bounded z-scored reconstruction surprise relative to training history."""
        if not math.isfinite(reconstruction_error) or len(self.history) < 8:
            return 0.0
        arr = np.asarray(self.history, dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        if sd <= 1e-4:
            return 0.0
        return float(math.tanh((reconstruction_error - mu) / (1.5 * sd)))
