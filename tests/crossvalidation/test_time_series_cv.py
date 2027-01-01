import pytimetk as tk
import pandas as pd


def test_time_series_cv_split():
    dates = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    cv = tk.TimeSeriesCV(
        frequency="days", train_size=5, forecast_horizon=2, gap=0, mode="forward"
    )

    train, test = next(cv.split(dates, time_series=dates))

    assert train.tolist() == dates.iloc[:5].tolist()
    assert test.tolist() == dates.iloc[5:7].tolist()


def test_backward_splitter_indices():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    cv = tk.TimeSeriesCVSplitter(
        frequency="days", train_size=5, forecast_horizon=2, time_series=dates
    )

    splits = list(cv.split())
    assert len(splits) == cv.get_n_splits()
    train, test = splits[0]
    assert len(train) == 5
    assert len(test) == 2
    assert train[-1] + 1 == test[0]
