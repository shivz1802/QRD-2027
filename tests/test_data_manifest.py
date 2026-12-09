"""The data manifest says which price data produced a set of results."""
import json

import numpy as np
import pandas as pd

import config as cfg
import data_loader as dl


def _panel() -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=6)   # 1, 2, 3, 6, 7, 8 January
    return pd.DataFrame({"A": [1.0, 2, 3, 4, 5, 6], "B": [np.nan, np.nan, 7, 8, 9, np.nan]}, index=idx)


def test_fingerprint_identifies_the_data():
    p = _panel()
    f = dl.price_fingerprint(p)
    assert f == dl.price_fingerprint(p.copy())
    assert f["sha256"] == dl.price_fingerprint(p[["B", "A"]])["sha256"]   # column order is irrelevant
    revised = p.copy()
    revised.iloc[3, 0] += 1e-9                                            # a tiny Yahoo revision
    assert dl.price_fingerprint(revised)["sha256"] != f["sha256"]
    gap = p.copy()
    gap.iloc[0, 0] = np.nan
    assert dl.price_fingerprint(gap)["sha256"] != f["sha256"]
    assert f["ticker_spans"]["B"] == ["2020-01-03", "2020-01-07"]
    assert (f["days"], f["tickers"], f["start"], f["end"]) == (6, 2, "2020-01-01", "2020-01-08")


def test_download_records_its_date(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "PRICES_CACHE", tmp_path / "prices.parquet")
    monkeypatch.setattr(cfg, "PRICES_MANIFEST", tmp_path / "prices.json")
    monkeypatch.setattr(cfg, "TICKERS", ["A", "B"])
    monkeypatch.setattr(dl, "download_prices", _panel)
    monkeypatch.setattr(dl, "clean_prices", lambda p: p)
    assert dl.download_info() is None                  # cache written before this record existed
    dl.load_prices()
    assert dl.download_info()["downloaded_utc"].startswith(str(pd.Timestamp.now(tz="UTC").year))


def test_run_writes_the_manifest(tmp_path, monkeypatch):
    import run_backtest
    monkeypatch.setattr(cfg, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(cfg, "PRICES_MANIFEST", tmp_path / "absent.json")
    digest = run_backtest.write_data_manifest(_panel())
    info = json.loads((tmp_path / "data_manifest.json").read_text(encoding="utf-8"))
    assert info["sha256"] == digest == dl.price_fingerprint(_panel())["sha256"]
    assert info["download"] is None and info["packages"]["numpy"] == np.__version__
