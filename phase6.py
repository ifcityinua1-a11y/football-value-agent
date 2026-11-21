"""Фаза 6: пошук edge — джерела коефіцієнтів, нішові ліги, ринок O/U 2.5, кінець сезону.

Запуски:
  python phase6.py A   — портфель (6 ліг), 1X2 + O/U 2.5, сезони 2223-2425 (період відбору)
  python phase6.py B   — 16 нішових ліг, goals-only, 2223-2425
  python phase6.py C   — перевірка «переможців» на чистому OOS 2526
"""

import sys

import numpy as np
import pandas as pd

import backtest
import config

PORTFOLIO = ["E0", "SP1", "D1", "I1", "E1", "SP2"]
NICHE = list(config.NICHE_LEAGUES)
SEL_END = pd.Timestamp("2025-06-30")   # кінець періоду відбору (2223-2425)
OOS_START = pd.Timestamp("2025-07-01") # чистий out-of-sample 2526


def roi_by_source(bets):
    rows = []
    for src in ["B365", "Avg", "Max", "PS"]:
        sub = bets.dropna(subset=[f"odds_{src}"])
        if not len(sub):
            continue
        odds = sub[f"odds_{src}"].to_numpy()
        profit = sub.stake.to_numpy() * np.where(sub.won.to_numpy(), odds - 1, -1)
        rows.append({"source": src, "bets": len(sub),
                     "roi": profit.sum() / sub.stake.sum(),
                     "avg_odds": odds.mean()})
    return pd.DataFrame(rows)


def clv_by_source(bets):
    rows = []
    for src in ["B365", "Avg", "Max", "PS"]:
        v = bets[f"clv_{src}"].dropna()
        if len(v):
            se = v.std() / np.sqrt(len(v))
            rows.append({"source": src, "n": len(v), "clv": v.mean(), "se": se})
    return pd.DataFrame(rows)


def breakdown(bets, key, buckets=None):
    rows = []
    groups = buckets if buckets else sorted(bets[key].dropna().unique())
    for g in groups:
        if buckets:
            sub = bets[bets[key].isin(g)]
            label = "/".join(map(str, g))
        else:
            sub = bets[bets[key] == g]
            label = str(g)
        if not len(sub):
            continue
        rows.append({key: label, "bets": len(sub),
                     "roi": sub.profit.sum() / sub.stake.sum(),
                     "clv_PS": sub.clv_PS.mean() if sub.clv_PS.notna().any() else np.nan})
    return pd.DataFrame(rows)


def run(tag, leagues, xg_mode):
    backtest.XG_MODE = xg_mode
    all_bets = []
    for lg in leagues:
        b = backtest.backtest_league(lg, verbose=False)
        if b is not None and len(b):
            all_bets.append(b)
            print(f"  {lg}: {len(b)} ставок, ROI {b.profit.sum()/b.stake.sum():+.3f}", flush=True)
    if not all_bets:
        print("  ставок немає")
        return None
    bets = pd.concat(all_bets, ignore_index=True).sort_values("date").reset_index(drop=True)
    bets.to_csv(f"backtest_bets_p6{tag}.csv", index=False)
    return bets


def report(bets, title, per_league=True):
    staked = bets.stake.sum()
    roi = bets.profit.sum() / staked
    se = bets.profit.std() / np.sqrt(len(bets)) / bets.stake.mean()
    print(f"\n=== {title} ===")
    print(f"  ставок {len(bets)}, ROI {roi:+.3f} (SE ~ {se:.3f}), "
          f"CLV_B365 {bets.clv_B365.mean():+.4f}, CLV_PS {bets.clv_PS.mean():+.4f}")
    print("\n-- ROI за джерелом коефіцієнтів --")
    print(roi_by_source(bets).to_string(index=False))
    print("\n-- CLV за джерелом (ціна взятого коефа vs closing того ж джерела) --")
    print(clv_by_source(bets).to_string(index=False))
    print("\n-- ROI за ринком --")
    print(breakdown(bets, "market").to_string(index=False))
    print("\n-- ROI за залишком турів у сезоні (rem_min) --")
    print(breakdown(bets, "rem_min", buckets=[(0, 1), (2, 3), (4, 6), (7, 12), (13, 60)])
          .to_string(index=False))
    if per_league:
        print("\n-- ROI за лігами --")
        print(breakdown(bets, "league").to_string(index=False))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "A"
    if tag == "A":
        bets = run("A", PORTFOLIO, "only")
        if bets is not None:
            sel = bets[bets.date <= SEL_END]
            report(sel, "ЗАПУСК A: портфель 6 ліг, 1X2+OU25, 2223-2425 (відбір)")
    elif tag == "B":
        bets = run("B", NICHE, "off")
        if bets is not None:
            sel = bets[bets.date <= SEL_END]
            report(sel, "ЗАПУСК B: 16 нішових ліг, goals-only, 2223-2425 (відбір)")
    elif tag == "C":
        winners = sys.argv[2].split(",") if len(sys.argv) > 2 else PORTFOLIO
        xg_mode = "only" if set(winners) & set(PORTFOLIO[:4]) else "off"
        backtest.TEST_SEASONS = ["2526"]
        bets = run("C", winners, xg_mode)
        if bets is not None:
            oos = bets[bets.date >= OOS_START]
            if len(oos):
                report(oos, f"ЗАПУСК C: OOS 2526, ліги {','.join(winners)}", per_league=len(winners) > 1)
            else:
                print("OOS 2526: ставок немає")


if __name__ == "__main__":
    main()
