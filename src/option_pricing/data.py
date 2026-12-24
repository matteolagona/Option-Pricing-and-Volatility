from __future__ import annotations

from pathlib import Path

import pandas as pd

from option_pricing.config import load_config, resolve_path


def download_moves(start: str, end: str, path: str | Path) -> pd.DataFrame:
    import yfinance as yf

    names = {"SPY": "spy", "^VIX": "vix", "^IRX": "bill_rate"}
    raw = yf.download(list(names), start=start, end=end, auto_adjust=False, progress=False)["Close"]
    moves = raw.rename(columns=names)[list(names.values())].dropna()
    if moves.empty:
        raise ValueError("No data could be downloaded.")
    moves.index = pd.DatetimeIndex(moves.index).tz_localize(None).rename("date")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    moves.to_csv(path, float_format="%.4f")
    return moves


def load_moves(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="date", parse_dates=["date"])


def load_quotes(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col="contract")


def main() -> None:
    config = load_config()["scenarios"]
    moves = download_moves(config["history"]["start"], config["history"]["end"], resolve_path(config["history"]["snapshot"]))
    print(f"Saved {len(moves)} days, from {moves.index[0].date()} to {moves.index[-1].date()}")


if __name__ == "__main__":
    main()
