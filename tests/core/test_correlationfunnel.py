import pandas as pd
import polars as pl

# noqa: F401


def _sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Outcome": ["Yes", "No", "Yes", "No"],
            "Segment": ["A", "A", "B", "B"],
        }
    )


def test_binarize_groups_infrequent_categories():
    sample = pd.DataFrame(
        {"city": ["a"] * 50 + ["b"] * 48 + ["c", "d"], "y": [1, 0] * 50}
    )

    result = sample.binarize(thresh_infreq=0.05)

    city_columns = result.filter(regex="^city__").columns
    assert set(city_columns) == {"city__a", "city__b", "city__-OTHER"}
    assert result["city__-OTHER"].tolist() == [0] * 98 + [1, 1]


def test_binarize_groups_infrequent_numeric_categories():
    sample = pd.DataFrame({"code": [1] * 7 + [2, 2, 3]})

    result = sample.binarize(thresh_infreq=0.2, name_infreq="rare")

    assert set(result.columns) == {"code__1", "code__2", "code__rare"}
    assert result["code__rare"].tolist() == [0] * 9 + [1]


def test_binarize_polars_accessor():
    sample = _sample_dataframe()
    pl_df = pl.from_pandas(sample)

    result = pl_df.tk.binarize(
        n_bins=2,
        thresh_infreq=0.0,
        name_infreq="-OTHER",
        one_hot=True,
    )

    assert isinstance(result, pl.DataFrame)
    result_columns = set(result.columns)

    assert "Outcome__Yes" in result_columns
    assert "Segment__A" in result_columns


def test_correlate_polars_accessor():
    sample = _sample_dataframe()
    pl_df = pl.from_pandas(sample)

    binarized = pl_df.tk.binarize(
        n_bins=2,
        thresh_infreq=0.0,
        name_infreq="-OTHER",
        one_hot=True,
    )

    result = binarized.tk.correlate(target="Outcome__Yes")

    assert isinstance(result, pl.DataFrame)

    result_pd = result.to_pandas()
    assert result_pd.columns.tolist() == ["feature", "bin", "correlation"]
