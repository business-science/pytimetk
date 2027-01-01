# tests/finance/test_augment_hurst_exponent.py

import re
import pytest
import numpy as np
import pandas as pd
import pytimetk as tk
import os
import multiprocessing as mp
from pytimetk.utils.selection import contains

# Setup to avoid multiprocessing/threading warnings
mp.set_start_method("spawn", force=True)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


@pytest.fixture(scope="module")
def df():
    return tk.load_dataset("stocks_daily", parse_dates=["date"])


def _resolve_hurst_colnames(columns, value_col: str, windows):
    """
    Try to resolve actual output column names for Hurst exponent across
    possible naming conventions:
      - {value_col}_hurst_exponent_{w}
      - {value_col}_hurst_{w}
      - {value_col}_hurstexp_{w}
    Returns a dict: {window: column_name}
    Raises AssertionError if a window's column cannot be found.
    """
    win_list = windows if isinstance(windows, list) else [windows]
    resolved = {}

    for w in win_list:
        candidates = [
            f"{value_col}_hurst_exponent_{w}",
            f"{value_col}_hurst_{w}",
            f"{value_col}_hurstexp_{w}",
        ]
        # Also allow hyphen/underscore variants or minor changes via regex
        regex_candidates = [
            re.compile(rf"^{re.escape(value_col)}_hurst[_\-]?exponent_{w}$"),
            re.compile(rf"^{re.escape(value_col)}_hurst_{w}$"),
            re.compile(rf"^{re.escape(value_col)}_hurstexp_{w}$"),
        ]

        found = None
        # Exact match first
        for c in candidates:
            if c in columns:
                found = c
                break
        # Regex fallback
        if not found:
            for rc in regex_candidates:
                match = [c for c in columns if rc.match(c)]
                if match:
                    found = match[0]
                    break

        assert found is not None, (
            f"Could not find expected Hurst column for window {w}. Checked candidates: {candidates}"
        )

        resolved[w] = found

    return resolved


@pytest.mark.parametrize(
    "engine,windows",
    [
        ("pandas", [100, 200]),
        ("polars", [100, 200]),
        ("pandas", [100]),
        ("polars", [200]),
    ],
)
def test_hurst_exponent(df, engine, windows):
    """
    Test augment_hurst_exponent with grouped/ungrouped data, multiple engines, and windows.
    Verifies:
      - Hurst columns exist (robust to naming)
      - Hurst values are in [0, 1] when present (common expectation)
      - Works with groupby and ungrouped cases
    """
    value_col = "close"

    # --- Grouped case ---
    res_grouped = df.groupby("symbol").augment_hurst_exponent(
        date_column="date",
        close_column=value_col,
        window=windows,
        engine=engine,
    )

    hurst_cols = _resolve_hurst_colnames(res_grouped.columns, value_col, windows)

    # Check that columns exist and are within [0, 1] when not NaN
    for w, col in hurst_cols.items():
        assert col in res_grouped.columns, f"Missing Hurst column: {col}"
        non_na = res_grouped[col].dropna()
        # Allow empty (if early NaNs), otherwise enforce range
        if len(non_na) > 0:
            assert (non_na >= 0).all() and (non_na <= 1).all(), (
                f"Values out of [0,1] in {col}"
            )

    # --- Ungrouped case (single symbol) ---
    res_single = df.query("symbol == 'AAPL'").augment_hurst_exponent(
        date_column="date",
        close_column=value_col,
        window=windows,
        engine=engine,
    )

    hurst_cols_single = _resolve_hurst_colnames(res_single.columns, value_col, windows)
    for w, col in hurst_cols_single.items():
        assert col in res_single.columns, f"Missing Hurst column (ungrouped): {col}"
        non_na = res_single[col].dropna()
        if len(non_na) > 0:
            assert (non_na >= 0).all() and (non_na <= 1).all(), (
                f"Values out of [0,1] in {col} (ungrouped)"
            )


def test_hurst_exponent_edge_cases(df):
    """
    Edge cases & invalid inputs:
      - very small dataset (window > length) -> expect NaNs
      - missing columns -> ValueError
      - empty DataFrame with non-numeric dtype -> TypeError (pytimetk’s validators)
      - invalid window values (non-integer) -> ValueError/TypeError
    """
    value_col = "close"
    small_df = df.query("symbol == 'AAPL'").head(50)

    # Small dataset with large window -> NaNs expected
    res_small = small_df.augment_hurst_exponent(
        date_column="date",
        close_column=value_col,
        window=[100],
    )
    hurst_cols = _resolve_hurst_colnames(res_small.columns, value_col, [100])
    col_100 = hurst_cols[100]
    assert res_small[col_100].isna().sum() > 0, (
        "Expected NaNs for insufficient data (Hurst, window=100 on 50 rows)."
    )

    # Missing columns
    with pytest.raises(
        ValueError, match=r"`value_column` \(close\) not found in `data`"
    ):
        df[["symbol", "date"]].augment_hurst_exponent(
            date_column="date", close_column=value_col, window=[100]
        )

    # Empty DataFrame -> non-numeric dtype for value column
    with pytest.raises(TypeError, match=r"value_column.*close.*not.*numeric"):
        empty_df = pd.DataFrame(columns=["symbol", "date", value_col])
        empty_df.augment_hurst_exponent(
            date_column="date", close_column=value_col, window=[100]
        )

    # Invalid window (non-integer item) -> should raise (robust across implementations)
    with pytest.raises((ValueError, TypeError), match=r"window|int|integer|numeric"):
        df.augment_hurst_exponent(
            date_column="date", close_column=value_col, window=["bad"]
        )


def test_hurst_exponent_supports_tidy_selectors(df):
    result = df.groupby("symbol").augment_hurst_exponent(
        date_column=contains("dat"),
        close_column=contains("clos"),
        window=100,
    )
    assert any(col.startswith("close_hurst") for col in result.columns)


@pytest.fixture(params=["pandas", "polars", "cudf"])
def hurst_engine(request):
    if request.param == "cudf":
        pytest.importorskip("cudf")
    return request.param


def test_hurst_price_processes(hurst_engine):
    # Compare ensembles, since a single independent walk can easily exceed 0.5.
    rng = np.random.default_rng(325)
    n_paths, window = 64, 300
    noise = rng.standard_normal((n_paths, window))
    persistent = noise.copy()
    reverting = noise.copy()
    for i in range(1, window):
        persistent[:, i] += 0.85 * persistent[:, i - 1]
        reverting[:, i] += 0.5 * reverting[:, i - 1]

    # Integrate the independent and persistent increments once. The stationary
    # AR(1) process already represents deviations from the mean price.
    prices = 100 + np.vstack(
        [noise.cumsum(axis=1), persistent.cumsum(axis=1), reverting]
    )
    frame = pd.DataFrame(
        {
            "path": np.repeat(np.arange(len(prices)), window),
            "date": np.tile(pd.date_range("2020-01-01", periods=window), len(prices)),
            "close": prices.ravel(),
        }
    )
    result = frame.groupby("path").augment_hurst_exponent(
        "date", "close", window=window, engine=hurst_engine
    )
    estimates = result["close_hurst_300"].to_numpy().reshape(-1, window)
    assert np.isnan(estimates[:, :-1]).all()
    assert np.isfinite(estimates[:, -1]).all()
    independent, trending, reverting = estimates[:, -1].reshape(3, n_paths).mean(axis=1)
    assert 0.45 < independent < 0.56
    assert trending > independent + 0.1
    assert reverting < independent - 0.1


def test_hurst_window_boundaries_and_missing_prices(hurst_engine):
    # Eight changes (+1 four times, then -1 four times) give R=4 and S=1.
    prices = [0, 1, 2, 3, 4, 3, 2, 1, 0]
    values = prices + [np.nan] + prices
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=len(values)),
            "close": values,
            "symbol": "A",
        }
    )
    grouped = pd.concat(
        [
            frame,
            frame.assign(symbol="B", close=10),
            frame.assign(symbol="C", close=range(len(values))),
        ],
        ignore_index=True,
    ).groupby("symbol")
    result = grouped.augment_hurst_exponent(
        "date", "close", window=9, engine=hurst_engine
    )
    expected = np.full(len(result), np.nan)
    expected[[8, 18]] = 2 / 3
    np.testing.assert_allclose(result["close_hurst_9"], expected)


@pytest.mark.parametrize("engine", ["pandas", "polars"])
def test_hurst_integer_prices(engine):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=9),
            "close": [0, 1, 2, 3, 4, 3, 2, 1, 0],
        }
    )
    result = frame.augment_hurst_exponent("date", "close", window=9, engine=engine)
    assert result["close_hurst_9"].iloc[-1] == pytest.approx(2 / 3)
