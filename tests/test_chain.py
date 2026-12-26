import io
import json
import urllib.error

import pandas as pd
import pytest

from svisurface import chain as module
from svisurface.chain import (
    MARKET,
    DataError,
    _Yahoo,
    fetch_chain,
    load_chain,
    parse_chain,
    read_chain,
    save_chain,
    snapshot,
)


def payload(code="SPXW260612C07000000", **quote):
    option = {"contractSymbol": code, "strike": 7000.0, "bid": 1.0, "ask": 1.2} | quote
    result = {
        "expirationDates": [1, 2],
        "quote": {"regularMarketPrice": 7000.5, "regularMarketTime": 1780329600},
        "options": [{"calls": [option], "puts": []}],
    }
    return {"optionChain": {"result": [result]}}


def test_parse_reads_the_contract_code():
    chain = parse_chain([payload(), payload("SPX260619P06500000", strike=6500.0)])
    assert chain.spot == 7000.5
    assert chain.time == pd.Timestamp("2026-06-01 12:00", tz=MARKET)
    assert list(chain.quotes["kind"]) == ["C", "P"]
    # Monthly options settle at the open, weeklies at the close.
    assert list(chain.quotes["expiry"]) == [
        pd.Timestamp("2026-06-12 16:00", tz=MARKET),
        pd.Timestamp("2026-06-19 09:30", tz=MARKET),
    ]


def test_missing_quotes_count_as_no_market():
    broken = payload()
    del broken["optionChain"]["result"][0]["options"][0]["calls"][0]["bid"]
    assert parse_chain([broken]).quotes["bid"].item() == 0


@pytest.mark.parametrize("bad", [{}, {"optionChain": {"result": []}}, {"optionChain": None}])
def test_unexpected_shape(bad):
    with pytest.raises(DataError, match="shape"):
        parse_chain([bad])


def test_unknown_family_and_empty_chain():
    with pytest.raises(DataError, match="ABC"):
        parse_chain([payload("ABC260612C07000000")])
    empty = payload()
    empty["optionChain"]["result"][0]["options"][0]["calls"] = []
    with pytest.raises(DataError, match="no options"):
        parse_chain([empty])


class Opener:
    """Stands in for urllib: the cookie page answers 404, as the real one does."""

    def __init__(self, answers):
        self.answers, self.urls = answers, []

    def open(self, url, timeout):
        self.urls.append(url)
        if "fc.yahoo" in url:
            raise urllib.error.HTTPError(url, 404, "", None, None)
        if "getcrumb" in url:
            return io.BytesIO(b"cr/umb")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(json.dumps(answer).encode())


@pytest.fixture
def opener(monkeypatch):
    fake = Opener([])
    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *_: fake)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return fake


def test_fetch_asks_for_every_expiry(opener):
    opener.answers = [payload(), payload("SPXW260613C07000000")]
    assert len(fetch_chain().quotes) == 2
    assert "crumb=cr%2Fumb" in opener.urls[-1]
    assert "date=2" in opener.urls[-1]


def test_a_failure_switches_host_and_gets_a_new_crumb(opener):
    opener.answers = [urllib.error.URLError("reset"), payload()]
    _Yahoo().options()
    assert "query1" in opener.urls[2]
    assert "query2" in opener.urls[-1]
    assert sum("getcrumb" in url for url in opener.urls) == 2


def test_download_gives_up(opener):
    opener.answers = [TimeoutError("slow")] * 4
    with pytest.raises(DataError, match="after 4 attempts"):
        _Yahoo().options()
    opener.answers = [{"optionChain": {"result": []}}]
    with pytest.raises(DataError, match="shape"):
        fetch_chain()


@pytest.fixture
def chain():
    return parse_chain([payload(), payload("SPX260619P06500000", strike=6500.0)])


def test_cache_round_trip(chain, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(module, "fetch_chain", lambda: calls.append(1) or chain)
    load_chain(tmp_path)
    again = load_chain(tmp_path)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(again.quotes, chain.quotes, check_dtype=False)
    assert (again.spot, again.time) == (chain.spot, chain.time)
    load_chain(tmp_path, refresh=True)
    assert len(calls) == 2


def test_saving_is_repeatable(chain, tmp_path):
    save_chain(chain, tmp_path / "a")
    save_chain(read_chain((tmp_path / "a").read_bytes()), tmp_path / "b")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()


def test_snapshot_is_the_real_chain():
    real = snapshot()
    assert len(real.quotes) == 19950
    assert real.quotes["expiry"].dt.date.nunique() == 50
    assert set(real.quotes["root"]) == {"SPX", "SPXO", "SPXW"}
