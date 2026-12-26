import json

import numpy as np
import pandas as pd
import pytest

from svisurface import cli
from svisurface.chain import DataError
from svisurface.quotes import build_smiles
from svisurface.report import halves, inside, miss, quoted, study, summarize, write_site


@pytest.fixture(scope="module")
def fitted(chain):
    return study(chain)


@pytest.fixture
def offline(monkeypatch, chain, fitted):
    monkeypatch.setattr(cli, "load_chain", lambda data, refresh: chain)
    monkeypatch.setattr(cli, "study", lambda chain: fitted)


def test_halves_share_no_strike(smiles):
    for on, off, whole in zip(*halves(smiles), smiles, strict=True):
        assert not set(on.strike) & set(off.strike)
        assert len(on.k) + len(off.k) == len(whole.k)
        assert on.weight.sum() == pytest.approx(1)


def test_miss_and_inside(smiles):
    exact = quoted(smiles)
    np.testing.assert_allclose(miss(exact, smiles), 0, atol=1e-12)
    assert (inside(exact, smiles) == 1).all()

    def off(i, k):
        return exact(i, k) + 0.01

    np.testing.assert_allclose(miss(off, smiles), 1)
    assert (inside(off, smiles) == 0).all()


def test_market_is_unknown_in_wide_gaps(smiles):
    smile = smiles[0]
    holed = [smile.take(np.r_[0:8, 20:30])]
    middle = np.array([smile.k[14], smile.k[3], smile.k[0] - 1])
    assert list(np.isnan(quoted(holed)(0, middle))) == [True, False, True]


def test_summary(fitted, chain, tmp_path):
    summary = summarize(fitted)
    assert summary["spot"] == chain.spot
    assert len(summary["expiries"]) == len(build_smiles(chain)[0])
    scores = summary["scores"]
    for name in scores["miss"]["svi"]:
        assert scores["miss"]["svi"][name] < scores["miss"]["heston"][name]
        assert scores["miss"]["bates"][name] < 3
    assert min(e["butterfly"] for e in summary["expiries"]) >= 0
    assert len(summary["surface"]["vols"]["bates"]) == len(summary["surface"]["years"])
    write_site(summary, tmp_path)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page
    assert json.loads((tmp_path / "results.json").read_text(encoding="utf-8")) == summary


def test_data_cannot_close_the_script_element(tmp_path):
    write_site({"name": "</script>"}, tmp_path)
    assert "\\u003c/script>" in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_needs_long_expiries(chain):
    quotes = chain.quotes[chain.quotes["expiry"] < pd.Timestamp("2026-12-01", tz="UTC")]
    with pytest.raises(ValueError, match="beyond three months"):
        study(type(chain)(chain.spot, chain.time, quotes))


def test_fit_command(offline, capsys):
    assert cli.main(["fit"]) == 0
    out = capsys.readouterr().out
    assert "2026-10-30" in out
    assert "arbitrage free" in out


def test_compare_command(offline, capsys):
    assert cli.main(["compare"]) == 0
    out = capsys.readouterr().out
    assert "Bates, fitted beyond 3 months" in out
    assert out.count("unseen strikes") == 3


def test_price_command(offline, capsys):
    prices = {}
    for strike in ("6800", "7400"):
        assert cli.main(["price", strike, "2026-09-15"]) == 0
        line = capsys.readouterr().out.splitlines()[-1].replace(",", "").split()
        prices[strike] = float(line[1]), float(line[3])
    assert prices["6800"][0] > prices["7400"][0] > 0
    assert prices["7400"][1] > prices["6800"][1] > 0
    assert cli.main(["price", "7000", "2040-01-01"]) == 1
    assert "covers" in capsys.readouterr().err


def test_build_command(offline, tmp_path, capsys):
    assert cli.main(["build", "--out", str(tmp_path / "site")]) == 0
    assert (tmp_path / "site" / "index.html").exists()


def test_errors_are_short(monkeypatch, capsys):
    def fail(data, refresh):
        raise DataError("no network")

    monkeypatch.setattr(cli, "load_chain", fail)
    assert cli.main(["fit"]) == 1
    assert capsys.readouterr().err == "error: no network\n"


def test_snapshot_flag(monkeypatch, chain, capsys):
    monkeypatch.setattr(cli, "snapshot", lambda: chain)
    assert cli.main(["fit", "--snapshot"]) == 0
    assert "S&P 500 at 7,000.00" in capsys.readouterr().out
