"""Прогноз агента для одного матчу.

Приклад:
    python predict.py --league E0 --home Arsenal --away Chelsea \
        --odds 2.1 3.5 3.2
(odds = коефіцієнти букмекера на 1 X 2)
"""

import argparse
import glob
import os

import pandas as pd

from config import DATA_DIR, ENSEMBLE_W, LEAGUES, NICHE_LEAGUES, XG_MODE
from model import DixonColes
from value import blend, edge, evaluate_match, implied_probs


def load_league(league):
    frames = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, f"{league}_*.csv"))):
        try:
            df = pd.read_csv(path, usecols=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        except ValueError:
            continue
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return df.dropna(subset=["Date", "FTHG"]).sort_values("Date")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", required=True,
                    choices=list({**LEAGUES, **NICHE_LEAGUES}))
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--odds", nargs=3, type=float, required=True, metavar=("1", "X", "2"))
    args = ap.parse_args()

    df = load_league(args.league)
    today = df.Date.max()
    df["days_ago"] = (today - df["Date"]).dt.days

    if XG_MODE != "off" and os.path.exists("xg_matches.csv"):
        xg_all = pd.read_csv("xg_matches.csv", parse_dates=["date"])
        xg = xg_all[(xg_all.league == args.league) & (xg_all.date <= today)]
        xg = xg.rename(columns={"date": "Date", "home_fd": "HomeTeam",
                                "away_fd": "AwayTeam", "xg_home": "FTHG",
                                "xg_away": "FTAG"})
        xg = xg[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
        xg["days_ago"] = (today - xg.Date).dt.days
        if len(xg) < 200:
            model = DixonColes().fit(df)
            print("(xG-даних для ліги нема — модель на голах)")
        elif XG_MODE == "joint":
            xg["apply_tau"] = 0.0
            goals = df[["HomeTeam", "AwayTeam", "FTHG", "FTAG", "days_ago"]].copy()
            goals["apply_tau"] = 1.0
            model = DixonColes().fit(pd.concat([goals, xg], ignore_index=True))
            print(f"(спільний фіт: голи + {len(xg)} матчів xG)")
        else:
            model = DixonColes().fit(xg, tau=False)
            print(f"(модель на xG, {len(xg)} матчів)")
    else:
        model = DixonColes().fit(df)

    pred = model.predict(args.home, args.away)
    ih, ida, ia = implied_probs(*args.odds)
    pred = blend(pred, (ih, ida, ia, float("nan"), float("nan")), ENSEMBLE_W)

    names = {**LEAGUES, **NICHE_LEAGUES}
    print(f"\n{args.home} - {args.away}  ({names[args.league]})")
    print(f"Очікувані голи: {pred['lambda']:.2f} - {pred['mu']:.2f}")
    print(f"Модель    1: {pred['p_home']:.1%}   X: {pred['p_draw']:.1%}   2: {pred['p_away']:.1%}")
    print(f"Букмекер  1: {ih:.1%}   X: {ida:.1%}   2: {ia:.1%}  (без маржі)")
    print(f"Fair odds 1: {1/pred['p_home']:.2f}   X: {1/pred['p_draw']:.2f}   2: {1/pred['p_away']:.2f}")
    print(f"Тотал 2.5: більше {pred['p_over25']:.1%} | Обидві заб'ють: {pred['p_btts']:.1%}")
    print(f"Edge     1: {edge(pred['p_home'], args.odds[0]):+.1%}   "
          f"X: {edge(pred['p_draw'], args.odds[1]):+.1%}   "
          f"2: {edge(pred['p_away'], args.odds[2]):+.1%}")

    picks = evaluate_match(pred, tuple(args.odds))
    if picks:
        p = picks[0]
        sel = {"H": "П1", "D": "Нічия", "A": "П2"}[p["selection"]]
        print(f"\n>>> VALUE: {sel} @ {p['odds']} (edge {p['edge']:+.1%}) — ставка 1% банку")
    else:
        best = max(edge(pred['p_home'], args.odds[0]),
                   edge(pred['p_draw'], args.odds[1]),
                   edge(pred['p_away'], args.odds[2]))
        if best > 0.12:
            print("\n>>> Пропуск: edge підозріливо великий (ознака помилки моделі, а не цінності).")
        else:
            print("\n>>> Пропуск матчу: переваги над лінією немає.")


if __name__ == "__main__":
    main()
