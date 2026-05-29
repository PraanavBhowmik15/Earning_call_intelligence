"""Signal → price-impact model.

Maps a composite NLP signal in [-1, +1] to an expected post-call price move
(in basis points). Two modes:

  1) Calibrated linear model. Fit on (signal, actual_return) pairs. The
     simplest useful fusion between the NLP layer and market data.

  2) Heuristic mode (default). If no calibration data is provided, we use
     plausible hand-set coefficients that map signal ∈ [-1, +1] to moves of
     roughly ±500 bps, adjusted by a dampening factor for the magnitude of
     the features.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass
class PriceImpactResult:
    expected_bps: float              # expected move (after-hours / next open), in basis points
    prediction_interval_bps: tuple[float, float]
    method: str                      # "calibrated" | "heuristic"
    coefficient: float               # bps per unit-signal
    intercept: float

    def as_percent(self) -> float:
        return self.expected_bps / 100.0

    def to_dict(self) -> dict:
        return {
            "expected_bps": round(self.expected_bps, 1),
            "expected_pct": round(self.as_percent(), 3),
            "prediction_interval_bps": (
                round(self.prediction_interval_bps[0], 1),
                round(self.prediction_interval_bps[1], 1),
            ),
            "method": self.method,
            "coefficient_bps_per_unit": round(self.coefficient, 1),
            "intercept": round(self.intercept, 2),
        }


class PriceImpactModel:
    """Linear regression of return on composite signal, with graceful fallback."""

    def __init__(self) -> None:
        self.method: str = "heuristic"
        self.coefficient_: float = 400.0     # bps per unit signal
        self.intercept_: float = 0.0
        self.residual_std_: float = 150.0    # bps

    # -------------------------------------------------------------- fit / predict
    def fit(self, signals: Sequence[float], returns_bps: Sequence[float]) -> None:
        """Fit on historical (signal, post-call return bps) pairs."""
        x = np.asarray(signals, dtype=float)
        y = np.asarray(returns_bps, dtype=float)
        if len(x) < 3:
            return  # not enough to fit; keep heuristic
        slope, intercept = np.polyfit(x, y, 1)
        yhat = slope * x + intercept
        residual = y - yhat
        self.method = "calibrated"
        self.coefficient_ = float(slope)
        self.intercept_ = float(intercept)
        self.residual_std_ = float(np.std(residual, ddof=1)) if len(x) > 2 else 150.0

    def predict(self, signal: float) -> PriceImpactResult:
        expected = self.coefficient_ * signal + self.intercept_
        lo = expected - 1.96 * self.residual_std_
        hi = expected + 1.96 * self.residual_std_
        return PriceImpactResult(
            expected_bps=expected,
            prediction_interval_bps=(lo, hi),
            method=self.method,
            coefficient=self.coefficient_,
            intercept=self.intercept_,
        )
