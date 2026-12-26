"""Command line: ``svisurface fit``, ``compare``, ``price`` and ``build``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from svisurface.black import call_price, otm_price
from svisurface.chain import MARKET, Chain, DataError, load_chain, snapshot
from svisurface.clock import trading_years
from svisurface.heston import BUCKETS
from svisurface.quotes import DAY, build_smiles
from svisurface.report import miss, scores, study, summarize, vol_of, write_site
from svisurface.surface import fit_surface


def _chain(args: argparse.Namespace) -> Chain:
    return snapshot() if args.snapshot else load_chain(args.data, refresh=args.refresh)


def _fit(args: argparse.Namespace) -> None:
    chain = _chain(args)
    smiles, cleaning = build_smiles(chain)
    surface = fit_surface(smiles)
    print(
        f"S&P 500 at {chain.spot:,.2f}, {chain.time:%Y-%m-%d %H:%M} New York time: "
        f"{cleaning.consistent:,} clean quotes from {cleaning.listed:,} listed options"
    )
    print("expiry       days  quotes   forward  at the money  miss (vol points)")
    at_forward = vol_of(surface, smiles)
    for i, (s, off) in enumerate(zip(smiles, miss(at_forward, smiles), strict=True)):
        vol = at_forward(i, np.zeros(1))[0]
        print(
            f"{s.expiry:%Y-%m-%d} {s.days:6.0f} {len(s.k):7d} {s.forward:9.1f} "
            f"{vol:13.1%} {off:18.2f}"
        )
    check = surface.arbitrage()
    print(
        f"arbitrage free: lowest density factor {check.butterfly.min():.4f}, "
        f"smallest rise in variance between expiries {check.calendar.min():.2%}"
    )


def _compare(args: argparse.Namespace) -> None:
    result = scores(study(_chain(args)))
    print("average miss in volatility points")
    print(" " * 40 + "".join(f"{name:>21}" for name in BUCKETS))
    labels = {
        "svi": "SVI, free of arbitrage",
        "free": "SVI without the arbitrage rules",
        "heston": "Heston",
        "bates": "Bates",
        "heston_long": "Heston, fitted beyond 3 months",
        "bates_long": "Bates, fitted beyond 3 months",
    }
    rows = [(label, result["miss"][name]) for name, label in labels.items()]
    rows += [(f"{labels[n]}, unseen strikes", row) for n, row in result["unseen"].items()]
    for label, row in rows:
        cells = "".join(f"{row[b]:21.2f}" if b in row else f"{'-':>21}" for b in BUCKETS)
        print(f"{label:40}{cells}")


def _price(args: argparse.Namespace) -> None:
    chain = _chain(args)
    smiles, _ = build_smiles(chain)
    surface = fit_surface(smiles)
    expiry = pd.Timestamp(f"{args.expiry} 16:00", tz=MARKET)
    years = trading_years(chain.time, expiry)
    forward = surface.forward(years)
    k = np.log(np.array([args.strike]) / forward)
    total = surface.variance(k, years)
    if not np.isfinite(total[0]):
        raise ValueError("that strike is too far from the forward to price")
    rate = -np.log(smiles[-1].discount) / smiles[-1].days
    scale = forward * np.exp(-rate * ((expiry - chain.time) / DAY))
    call = call_price(k, total)[0]
    put = otm_price(k, total)[0] if k[0] < 0 else call - 1 + np.exp(k[0])
    print(f"strike {args.strike:,.0f}, {args.expiry}, forward {forward:,.1f}")
    print(f"  volatility {np.sqrt(total[0] / years):.2%}")
    print(f"  call {scale * call:,.2f}, put {scale * put:,.2f}")


def _build(args: argparse.Namespace) -> None:
    write_site(summarize(study(_chain(args))), args.out)
    print(f"wrote {args.out / 'index.html'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="svisurface", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("fit", _fit, "fit the arbitrage-free surface and list every expiry"),
        ("compare", _compare, "compare SVI with Heston and Bates"),
        ("price", _price, "price any strike and date from the surface"),
        ("build", _build, "write the dashboard and results.json"),
    ):
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        if name == "price":
            command.add_argument("strike", type=float)
            command.add_argument("expiry", metavar="YYYY-MM-DD")
        if name == "build":
            command.add_argument("--out", type=Path, default=Path("site"))
        command.add_argument("--data", type=Path, default=Path("data"), help="quote cache folder")
        source = command.add_mutually_exclusive_group()
        source.add_argument("--refresh", action="store_true", help="download quotes again")
        source.add_argument(
            "--snapshot", action="store_true", help="use the bundled chain of 24 December 2026"
        )
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
