"""Option chains from Yahoo Finance, with an on-disk cache and a bundled snapshot.

Yahoo's option API is free but unofficial. It wants a cookie and a matching "crumb", serves one
expiry per request, and can rate-limit or change shape, so every response is checked before use.
"""

from __future__ import annotations

import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from http.cookiejar import CookieJar
from importlib.resources import files
from pathlib import Path
from typing import Any

import pandas as pd

HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
MARKET = "America/New_York"

SYMBOL = "^SPX"
#: S&P 500 option families by contract root, and the New York time each one settles. They are
#: European: the holder cannot exercise early, which every formula in this project relies on.
#: Options on stocks and on the SPY fund are American, so they would need another model.
SETTLEMENT = {"SPX": "09:30", "SPXO": "09:30", "SPXW": "16:00"}
COLUMNS = ["root", "expiry", "kind", "strike", "bid", "ask"]


class DataError(RuntimeError):
    """The data source failed or returned something unusable."""


@dataclass(frozen=True)
class Chain:
    """Every listed S&P 500 option at one moment, exactly as quoted."""

    spot: float
    time: pd.Timestamp
    quotes: pd.DataFrame  # COLUMNS; expiry is the moment of settlement


class _Yahoo:
    """One cookie session. A new one is opened after each failure, on the other host."""

    def __init__(self, *, attempts: int = 4, backoff: float = 2.0) -> None:
        self.attempts, self.backoff = attempts, backoff
        self.host = HOSTS[0]
        self.crumb = ""
        self.opener = urllib.request.OpenerDirector()

    def _connect(self, attempt: int) -> None:
        self.host = HOSTS[attempt % len(HOSTS)]
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
        self.opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        try:
            self.opener.open("https://fc.yahoo.com", timeout=30).close()
        except urllib.error.HTTPError as exc:
            exc.close()  # this address always answers 404, but it sets the cookie
        with self.opener.open(f"https://{self.host}/v1/test/getcrumb", timeout=30) as response:
            self.crumb = response.read().decode()

    def options(self, expiry: int | None = None) -> dict[str, Any]:
        error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                if not self.crumb:
                    self._connect(attempt)
                query = {"crumb": self.crumb} | ({"date": str(expiry)} if expiry else {})
                url = (
                    f"https://{self.host}/v7/finance/options/{urllib.parse.quote(SYMBOL)}"
                    f"?{urllib.parse.urlencode(query)}"
                )
                with self.opener.open(url, timeout=30) as response:
                    payload: dict[str, Any] = json.load(response)
                    return payload
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                error, self.crumb = exc, ""
            if attempt < self.attempts - 1:
                time.sleep(self.backoff * 2**attempt)
        raise DataError(f"download failed after {self.attempts} attempts: {error}") from error


def _settles(root: str, day: str) -> pd.Timestamp:
    if root not in SETTLEMENT:
        raise DataError(f"{root} is not a known S&P 500 option family")
    return pd.Timestamp(f"20{day[:2]}-{day[2:4]}-{day[4:]} {SETTLEMENT[root]}", tz=MARKET)


def parse_chain(payloads: Iterable[dict[str, Any]]) -> Chain:
    """Combine one response per expiry into a chain."""
    try:
        results = [payload["optionChain"]["result"][0] for payload in payloads]
        rows = [
            (code[:-15], code[-15:-9], code[-9], q["strike"], q.get("bid", 0), q.get("ask", 0))
            for result in results
            for side in ("calls", "puts")
            for q in result["options"][0][side]
            for code in [q["contractSymbol"]]
        ]
        # Prices move while the expiries download, so the clock is read from the first response.
        quote = results[0]["quote"]
        spot = float(quote["regularMarketPrice"])
        moment = pd.Timestamp(quote["regularMarketTime"], unit="s", tz="UTC").tz_convert(MARKET)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise DataError("unexpected Yahoo response shape") from exc
    if not rows:
        raise DataError("Yahoo returned no options")
    quotes = pd.DataFrame(rows, columns=COLUMNS)
    settles = {
        key: _settles(*key) for key in set(zip(quotes["root"], quotes["expiry"], strict=True))
    }
    quotes["expiry"] = [settles[key] for key in zip(quotes["root"], quotes["expiry"], strict=True)]
    return Chain(spot, moment, quotes.astype({"strike": float, "bid": float, "ask": float}))


def fetch_chain(*, pause: float = 0.1) -> Chain:
    """Download every listed expiry."""
    yahoo = _Yahoo()
    first = yahoo.options()
    try:
        dates = first["optionChain"]["result"][0]["expirationDates"][1:]
    except (KeyError, IndexError, TypeError) as exc:
        raise DataError("unexpected Yahoo response shape") from exc
    payloads = [first]
    for date in dates:
        time.sleep(pause)
        payloads.append(yahoo.options(date))
    return parse_chain(payloads)


def save_chain(chain: Chain, path: Path) -> None:
    """Write a chain as gzipped JSON. The same chain always gives the same bytes."""
    table = chain.quotes.assign(expiry=[t.isoformat() for t in chain.quotes["expiry"]])
    document = {
        "spot": chain.spot,
        "time": chain.time.isoformat(),
        "quotes": table.to_dict(orient="list"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, separators=(",", ":"))
    path.write_bytes(gzip.compress(text.encode(), mtime=0))


def read_chain(data: bytes) -> Chain:
    """The inverse of :func:`save_chain`."""
    document = json.loads(gzip.decompress(data))
    quotes = pd.DataFrame(document["quotes"], columns=COLUMNS)
    quotes["expiry"] = pd.to_datetime(quotes["expiry"], utc=True).dt.tz_convert(MARKET)
    moment = pd.Timestamp(document["time"]).tz_convert(MARKET)
    return Chain(document["spot"], moment, quotes)


def snapshot() -> Chain:
    """The real S&P 500 chain of 24 December 2026 that ships with the package."""
    return read_chain(files("svisurface").joinpath("snapshot.json.gz").read_bytes())


def load_chain(cache_dir: Path, *, refresh: bool = False) -> Chain:
    """Read a chain from the cache, downloading it when absent or when ``refresh`` is set."""
    path = cache_dir / "SPX.json.gz"
    if path.exists() and not refresh:
        return read_chain(path.read_bytes())
    chain = fetch_chain()
    save_chain(chain, path)
    return chain
