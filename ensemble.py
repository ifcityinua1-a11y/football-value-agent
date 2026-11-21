"""Фаза 7: ensemble «модель + ринок» — grid ваги ринку w, потім чистий OOS 2526.

Запуски:
  python ensemble.py portfolio   — collect портфеля (xG-режим) + grid w на 2223-2425
  python ensemble.py niche       — collect нішових ліг (goals-only) + grid w
  python ensemble.py oos P7|N7   — grid w на OOS 2526 із збережених прогнозів
"""

import sys

import numpy as np
import pandas as pd

import backtest
import config

PORTFOLIO = ["E0", "SP1", "D1", "I1", "E1", "SP2"]
NICHE = list(config.NICHE_LEAGUES)
WS = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8]
SEL_END = pd.Timestamp("2025-06-30")
OOS_START = pd.Timestamp("2025-07-01")


def collect(tag, leagues, xg_mode):
    backtest.XG_MODE = xg_mode
    frames = []
    for lg in leagues:
        preds = backtest.collect_predictions(lg)
        if preds is not None and len(preds):
            frames.append(preds)
            print(f"  {lg}: {len(preds)} матчів", flush=True)
    preds = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    preds.to_csv(f"preds_p7{tag}.csv", index=False)
    return preds


def eval_w(preds, w, oos=False):
    bets = backtest.bets_from_predictions(preds, w=w)
    bets = bets[bets.date >= OOS_START] if oos else bets[bets.date <= SEL_END]
    if not len(bets):
        return {"w": w, "bets": 0, "roi": np.nan, "clv_B365": np.nan, "clv_PS": np.nan}
    return {
        "w": w, "bets": len(bets),
        "roi": bets.profit.sum() / bets.stake.sum(),
        "clv_B365": bets.clv_B365.mean(),
        "clv_PS": bets.clv_PS.mean(),
    }


def grid(preds, oos=False):
    return pd.DataFrame([eval_w(preds, w, oos) for w in WS])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "portfolio"
    if mode == "portfolio":
        preds = collect("P7", PORTFOLIO, "only")
        print("\n-- Grid w, період відбору 2223-2425 (портфель) --")
        print(grid(preds).to_string(index=False))
    elif mode == "niche":
        preds = collect("N7", NICHE, "off")
        print("\n-- Grid w, період відбору 2223-2425 (нішові ліги) --")
        print(grid(preds).to_string(index=False))
    elif mode == "oos":
        tag = sys.argv[2]
        preds = pd.read_csv(f"preds_p7{tag}.csv", parse_dates=["date"])
        print(f"\n-- Grid w, чистий OOS 2526 ({tag}) --")
        print(grid(preds, oos=True).to_string(index=False))
        w = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
        bets = backtest.bets_from_predictions(preds, w=w)
        bets = bets[bets.date >= OOS_START]
        if len(bets):
            print(f"\n-- OOS 2526 детально при w={w} --")
            for m, sub in bets.groupby("market"):
                print(f"  {m}: n={len(sub)} ROI {sub.profit.sum()/sub.stake.sum():+.4f} "
                      f"CLV_PS {sub.clv_PS.mean():+.4f}")
            for g in [(0, 1), (2, 3), (4, 6), (7, 12), (13, 60)]:
                sub = bets[bets.rem_min.between(*g)]
                if len(sub):
                    print(f"  rem_min {g}: n={len(sub)} "
                          f"ROI {sub.profit.sum()/sub.stake.sum():+.4f}")


if __name__ == "__main__":
    main()
