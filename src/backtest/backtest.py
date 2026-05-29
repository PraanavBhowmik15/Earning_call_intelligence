"""Backtest the NLP signal against real post-call price moves."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from src.signal.price_model import PriceImpactModel


@dataclass
class BacktestRow:
    ticker: str
    quarter: str
    call_date: str
    signal: float
    intraday_bps: float | None = None
    three_day_bps: float | None = None
    predicted_bps: float | None = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "quarter": self.quarter,
            "call_date": self.call_date,
            "signal": round(self.signal, 4),
            "intraday_bps": None if self.intraday_bps is None else round(self.intraday_bps, 1),
            "three_day_bps": None if self.three_day_bps is None else round(self.three_day_bps, 1),
            "predicted_bps": None if self.predicted_bps is None else round(self.predicted_bps, 1),
        }


class Backtester:
    def __init__(self) -> None:
        self.rows: list[BacktestRow] = []
        self.model = PriceImpactModel()
        self._last_error: str | None = None

    def fetch_post_call_return(self, ticker: str, call_date: str):
        try:
            import yfinance as yf
        except ImportError:
            self._last_error = "yfinance not installed"
            return None, None
        try:
            dt = datetime.strptime(call_date, "%Y-%m-%d")
        except ValueError:
            self._last_error = "invalid call_date: " + str(call_date)
            return None, None
        start = (dt - timedelta(days=10)).strftime("%Y-%m-%d")
        end = (dt + timedelta(days=20)).strftime("%Y-%m-%d")
        try:
            hist = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        except Exception as e:
            self._last_error = "yfinance error: " + type(e).__name__ + ": " + str(e)
            return None, None
        if hist is None or hist.empty:
            self._last_error = (
                "yfinance returned no rows - likely a network restriction in this environment. "
                "Try running outside the sandbox."
            )
            return None, None
        if hasattr(hist.columns, "get_level_values"):
            try:
                hist.columns = hist.columns.get_level_values(0)
            except Exception:
                pass
        if "Close" not in hist.columns:
            self._last_error = "yfinance response missing Close column"
            return None, None
        hist = hist.reset_index()
        dates = hist["Date"].astype(str).str[:10].tolist()
        target = call_date
        prior_idx = None
        next_idx = None
        for i, d in enumerate(dates):
            if d <= target:
                prior_idx = i
            elif prior_idx is not None and next_idx is None:
                next_idx = i
                break
        if prior_idx is None or next_idx is None:
            self._last_error = "not enough trading days around call date"
            return None, None
        try:
            prior_close = float(hist.loc[prior_idx, "Close"])
            next_close = float(hist.loc[next_idx, "Close"])
        except Exception as e:
            self._last_error = "price parsing error: " + str(e)
            return None, None
        intraday = (next_close / prior_close - 1.0) * 10000.0
        three_idx = min(next_idx + 2, len(hist) - 1)
        try:
            three_close = float(hist.loc[three_idx, "Close"])
            three_day = (three_close / prior_close - 1.0) * 10000.0
        except Exception:
            three_day = None
        return intraday, three_day

    def add(self, ticker, quarter, call_date, signal, fetch_prices=True):
        intraday, three_day = (None, None)
        if fetch_prices:
            intraday, three_day = self.fetch_post_call_return(ticker, call_date)
        row = BacktestRow(
            ticker=ticker, quarter=quarter, call_date=call_date, signal=signal,
            intraday_bps=intraday, three_day_bps=three_day,
        )
        self.rows.append(row)
        return row

    def fit_and_score(self) -> dict:
        pairs = [(r.signal, r.intraday_bps) for r in self.rows if r.intraday_bps is not None]
        if not pairs:
            return {
                "error": "no price data available",
                "detail": self._last_error or "unknown",
            }
        sigs = [p[0] for p in pairs]
        rets = [p[1] for p in pairs]
        self.model.fit(sigs, rets)
        for r in self.rows:
            r.predicted_bps = self.model.predict(r.signal).expected_bps
        actuals = np.asarray(rets)
        preds = np.asarray([self.model.predict(s).expected_bps for s in sigs])
        corr = float(np.corrcoef(actuals, preds)[0, 1]) if len(pairs) > 1 else float("nan")
        mae = float(np.mean(np.abs(actuals - preds)))
        sign_match = float(np.mean(np.sign(actuals) == np.sign(preds))) if len(pairs) else float("nan")
        return {
            "n": len(pairs),
            "correlation_signal_vs_intraday": corr,
            "mean_abs_error_bps": mae,
            "sign_agreement": sign_match,
            "fitted_coefficient_bps_per_unit": self.model.coefficient_,
            "fitted_intercept_bps": self.model.intercept_,
            "residual_std_bps": self.model.residual_std_,
            "method": self.model.method,
        }

    def table(self):
        return [r.to_dict() for r in self.rows]
