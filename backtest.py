"""Walk-forward бектест value-стратегії з flat-стейкінгом.

Схема: для кожного тестового матчу модель навчається тільки на матчах ДО нього.
Два кроки:
  1) collect_predictions(league) — один прохід: прогнози моделі, de-vig ймовірності
     ринку, коефіцієнти ВСІХ джерел (B365/Avg/Max/PS) + closings, результат, rem_min;
  2) bets_from_predictions(preds, w) — офлайн-вибір ставок (бленд «модель + ринок»,
     flat 1% банку, окремий банк на лігу). Завдяки цьому grid по вазі ринку w
     рахується без повторного навчання моделі.

Ринки: 1X2 і O/U 2.5. CLV рахується vs closing того ж джерела.
"""

import glob
import os

import numpy as np
import pandas as pd

from config import (CALIBRATE, DATA_DIR, EDGE_THRESHOLD, ENSEMBLE_W,
                    EXCLUDED_LEAGUES, LEAGUES, MARKET_SOURCES, MIN_CALIB,
                    REFIT_DAYS, START_BANK, BET_OU, BET_SOURCE,
                    STAKE_FRACTION, TEST_SEASONS, TRAIN_WINDOW_DAYS, XG_MODE)
from model import DixonColes
from value import blend, evaluate_match, implied_probs

from sklearn.isotonic import IsotonicRegression

BASE_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

SOURCES = {
    "B365": dict(pre=["B365H", "B365D", "B365A"], close=["B365CH", "B365CD", "B365CA"],
                 ou=["B365>2.5", "B365<2.5"], ou_close=["B365C>2.5", "B365C<2.5"]),
    "Avg": dict(pre=["AvgH", "AvgD", "AvgA"], close=["AvgCH", "AvgCD", "AvgCA"],
                ou=["Avg>2.5", "Avg<2.5"], ou_close=["AvgC>2.5", "AvgC<2.5"]),
    "Max": dict(pre=["MaxH", "MaxD", "MaxA"], close=["MaxCH", "MaxCD", "MaxCA"],
                ou=["Max>2.5", "Max<2.5"], ou_close=["MaxC>2.5", "MaxC<2.5"]),
    "PS": dict(pre=["PSH", "PSD", "PSA"], close=["PSCH", "PSCD", "PSCA"],
               ou=["P>2.5", "P<2.5"], ou_close=["PC>2.5", "PC<2.5"]),
}

HDA = {"H": 0, "D": 1, "A": 2}
SEL_COLS = ["p_home", "p_draw", "p_away", "p_over25", "p_under25"]


def _odds_cols():
    cols = set()
    for s in SOURCES.values():
        cols |= set(s["pre"]) | set(s["close"]) | set(s["ou"]) | set(s["ou_close"])
    return sorted(cols)


def load_league(league):
    frames = []
    usecols = lambda c: c in BASE_COLS or c in _odds_cols()  # noqa: E731
    for path in sorted(glob.glob(os.path.join(DATA_DIR, f"{league}_*.csv"))):
        try:
            header = pd.read_csv(path, nrows=0).columns
            cols = [c for c in header if usecols(c)]
            if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}.issubset(cols):
                continue
            df = pd.read_csv(path, usecols=cols)
        except UnicodeDecodeError:
            header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
            cols = [c for c in header if usecols(c)]
            df = pd.read_csv(path, usecols=cols, encoding="latin-1")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    for c in _odds_cols():
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = _add_rounds_remaining(df)

    if XG_MODE != "off" and os.path.exists("xg_matches.csv"):
        xg = pd.read_csv("xg_matches.csv", parse_dates=["date"])
        xg = xg[xg.league == league]
        key_fd = pd.DataFrame({
            "Date": df.Date, "home": df.HomeTeam, "away": df.AwayTeam,
        })
        key_xg = xg.rename(columns={"date": "Date"})[
            ["Date", "home_fd", "away_fd", "xg_home", "xg_away"]
        ].rename(columns={"home_fd": "home", "away_fd": "away"})
        merged = key_fd.merge(key_xg, on=["Date", "home", "away"], how="left")
        df["xg_home"] = merged.xg_home.to_numpy()
        df["xg_away"] = merged.xg_away.to_numpy()
    return df


def _add_rounds_remaining(df):
    """Скільки матчів лишилося у команди в цьому сезоні (обидві команди матчу)."""
    d = df.copy()
    season = np.where(d.Date.dt.month >= 7, d.Date.dt.year, d.Date.dt.year - 1)
    d["season"] = season
    dates = d.Date.to_numpy()
    rem_min = np.zeros(len(d))
    for _, g in d.groupby("season"):
        idx = g.index.to_numpy()
        team_dates = {}
        for i in idx:
            team_dates.setdefault(d.at[i, "HomeTeam"], []).append(dates[i])
            team_dates.setdefault(d.at[i, "AwayTeam"], []).append(dates[i])
        for team, tl in team_dates.items():
            tl.sort()
        for i in idx:
            rh = len(team_dates[d.at[i, "HomeTeam"]]) - \
                 np.searchsorted(team_dates[d.at[i, "HomeTeam"]], dates[i], "right")
            ra = len(team_dates[d.at[i, "AwayTeam"]]) - \
                 np.searchsorted(team_dates[d.at[i, "AwayTeam"]], dates[i], "right")
            rem_min[i] = min(rh, ra)
    d["rem_min"] = rem_min
    return d.drop(columns=["season"])


def result_of(row):
    return "H" if row.FTHG > row.FTAG else ("D" if row.FTHG == row.FTAG else "A")


def _get_odds(row, source):
    s = SOURCES[source]
    hda = [row[c] if c in row.index and not pd.isna(row[c]) else np.nan
           for c in s["pre"]]
    ou = None
    if BET_OU:
        o, u = s["ou"]
        if o in row.index and not pd.isna(row[o]) and u in row.index and not pd.isna(row[u]):
            ou = (row[o], row[u])
    return hda, ou


def market_probs(row):
    """De-vig ймовірності ринку з найгострішого доступного джерела (MARKET_SOURCES)."""
    for src in MARKET_SOURCES:
        hda, ou = _get_odds(row, src)
        if any(pd.isna(o) or o <= 1.0 for o in hda):
            continue
        ih, id_, ia = implied_probs(*hda)
        po = pu = np.nan
        if ou is not None and all(not pd.isna(o) and o > 1.0 for o in ou):
            inv = 1 / ou[0] + 1 / ou[1]
            po, pu = (1 / ou[0]) / inv, (1 / ou[1]) / inv
        return ih, id_, ia, po, pu
    return np.nan, np.nan, np.nan, np.nan, np.nan


def collect_predictions(league):
    """Walk-forward прохід по лігі: записи на кожен тестовий матч (без вибору ставок)."""
    df = load_league(league)
    test_start = pd.Timestamp(f"20{TEST_SEASONS[0][:2]}-07-01")
    test = df[df.Date >= test_start].reset_index(drop=True)
    if test.empty:
        return None

    rows = []
    last_fit = None
    model = None
    calibrators = None
    calib_rows = []

    def fit_calibrators():
        if not CALIBRATE or len(calib_rows) < MIN_CALIB:
            return None
        c = pd.DataFrame(calib_rows, columns=["p_home", "p_draw", "p_away", "res"])
        cals = {}
        for k in ["p_home", "p_draw", "p_away"]:
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            ir.fit(c[k], (c.res == {"p_home": 0, "p_draw": 1, "p_away": 2}[k]).astype(float))
            cals[k] = ir
        return cals

    def apply_calibration(pred, cals):
        if cals is None:
            return pred
        p = np.array([cals["p_home"].predict([pred["p_home"]])[0],
                      cals["p_draw"].predict([pred["p_draw"]])[0],
                      cals["p_away"].predict([pred["p_away"]])[0]])
        s = p.sum()
        if s <= 0:
            return pred
        p = p / s
        return {**pred, "p_home": p[0], "p_draw": p[1], "p_away": p[2]}

    for i, row in test.iterrows():
        need_fit = model is None or (row.Date - last_fit).days >= REFIT_DAYS
        if need_fit:
            window_start = row.Date - pd.Timedelta(days=TRAIN_WINDOW_DAYS)
            train = df[(df.Date < row.Date) & (df.Date >= window_start)]
            if len(train) < 200:
                continue
            train = train.copy()
            train["days_ago"] = (row.Date - train["Date"]).dt.days
            has_xg = "xg_home" in train and train.xg_home.notna().sum() > 200
            if XG_MODE != "off" and has_xg:
                xtr = train[train.xg_home.notna() & train.xg_away.notna()].copy()
                xtr = xtr[["HomeTeam", "AwayTeam", "xg_home", "xg_away", "days_ago"]].rename(
                    columns={"xg_home": "FTHG", "xg_away": "FTAG"})
                if XG_MODE == "joint":
                    goals_rows = train[["HomeTeam", "AwayTeam", "FTHG", "FTAG", "days_ago"]].copy()
                    goals_rows["apply_tau"] = 1.0
                    xtr["apply_tau"] = 0.0
                    model = DixonColes().fit(pd.concat([goals_rows, xtr], ignore_index=True))
                else:
                    model = DixonColes().fit(xtr, tau=False)
            else:
                model = DixonColes().fit(train)
            calibrators = fit_calibrators()
            last_fit = row.Date

        hda, ou = _get_odds(row, BET_SOURCE)
        if np.isnan(hda[0]) or np.isnan(hda[1]) or np.isnan(hda[2]):
            continue
        pred = model.predict(row.HomeTeam, row.AwayTeam)
        res = result_of(row)
        calib_rows.append({"p_home": pred["p_home"], "p_draw": pred["p_draw"],
                           "p_away": pred["p_away"],
                           "res": {"H": 0, "D": 1, "A": 2}[res]})
        pred = apply_calibration(pred, calibrators)
        mkt = market_probs(row)

        rec = {
            "date": row.Date, "league": league,
            "match": f"{row.HomeTeam} v {row.AwayTeam}",
            "rem_min": int(row.rem_min), "result": res,
            "goals_h": int(row.FTHG), "goals_a": int(row.FTAG),
            **{k: pred[k] for k in SEL_COLS},
            "mkt_home": mkt[0], "mkt_draw": mkt[1], "mkt_away": mkt[2],
            "mkt_over25": mkt[3], "mkt_under25": mkt[4],
        }
        for src in SOURCES:
            shda, sou = _get_odds(row, src)
            for j, k in enumerate(["H", "D", "A"]):
                rec[f"odds_{src}_{k}"] = shda[j]
            rec[f"odds_{src}_O"] = sou[0] if sou else np.nan
            rec[f"odds_{src}_U"] = sou[1] if sou else np.nan
            s = SOURCES[src]
            for k, c in zip("HDA", s["close"]):
                rec[f"close_{src}_{k}"] = row[c] if c in row.index else np.nan
            for k, c in zip(["O", "U"], s["ou_close"]):
                rec[f"close_{src}_{k}"] = row[c] if c in row.index else np.nan
        rows.append(rec)

    return pd.DataFrame(rows)


def bets_from_predictions(preds, w=None):
    """Офлайн-вибір ставок із записів collect_predictions (flat 1% банку, банк на лігу)."""
    if w is None:
        w = ENSEMBLE_W
    bets = []
    for league, g in preds.groupby("league"):
        bank = START_BANK
        for _, rec in g.sort_values("date").iterrows():
            pred = {k: rec[k] for k in SEL_COLS}
            mkt = (rec.mkt_home, rec.mkt_draw, rec.mkt_away, rec.mkt_over25, rec.mkt_under25)
            pred = blend(pred, mkt, w)
            hda = tuple(rec[f"odds_{BET_SOURCE}_{k}"] for k in "HDA")
            if any(pd.isna(o) for o in hda):
                continue
            ou = None
            if BET_OU and not pd.isna(rec[f"odds_{BET_SOURCE}_O"]) \
                    and not pd.isna(rec[f"odds_{BET_SOURCE}_U"]):
                ou = (rec[f"odds_{BET_SOURCE}_O"], rec[f"odds_{BET_SOURCE}_U"])
            picks = evaluate_match(pred, hda, ou)
            if not picks:
                continue
            p = picks[0]
            if p["selection"] == "O25":
                won = rec["goals_h"] + rec["goals_a"] > 2.5
            elif p["selection"] == "U25":
                won = rec["goals_h"] + rec["goals_a"] < 2.5
            else:
                won = (p["selection"] == rec["result"])
            stake = STAKE_FRACTION * bank
            profit = stake * ((p["odds"] - 1) if won else -1)
            bank += profit

            sel = p["selection"]
            bet = {
                "date": rec.date, "league": league, "match": rec.match,
                "market": "OU25" if sel in ("O25", "U25") else "HDA",
                "selection": sel, "rem_min": int(rec.rem_min),
                "p_model": round(p["p_model"], 4),
                "edge": round(p["edge"], 4), "result": rec["result"], "won": won,
                "stake": round(stake, 2), "profit": round(profit, 2),
                "bank": round(bank, 2),
            }
            for src in SOURCES:
                if sel in ("O25", "U25"):
                    o = rec[f"odds_{src}_{'O' if sel == 'O25' else 'U'}"]
                else:
                    o = rec[f"odds_{src}_{sel}"]
                bet[f"odds_{src}"] = o
                co = rec[f"close_{src}_{'O' if sel == 'O25' else 'U'}"] \
                    if sel in ("O25", "U25") else rec[f"close_{src}_{sel}"]
                bet[f"clv_{src}"] = round(p["odds"] / co - 1, 4) \
                    if not pd.isna(co) and co > 0 else np.nan
            bets.append(bet)

    return pd.DataFrame(bets)


def backtest_league(league, verbose=True):
    preds = collect_predictions(league)
    if preds is None or not len(preds):
        return None
    return bets_from_predictions(preds)


def summarize(bets):
    n = len(bets)
    staked = bets.stake.sum() if n else 0.0
    profit = bets.profit.sum() if n else 0.0
    wins = int(bets.won.sum())
    banks = np.concatenate([[START_BANK], bets.bank.to_numpy()])
    peak = np.maximum.accumulate(banks)
    max_dd = float(((peak - banks) / peak).max()) if n else 0.0
    return {
        "bets": n,
        "win_rate": wins / n if n else float("nan"),
        "avg_odds": bets.odds_B365.mean() if n else float("nan"),
        "avg_edge": bets.edge.mean() if n else float("nan"),
        "roi": profit / staked if staked else float("nan"),
        "profit": profit,
        "final_bank": bets.bank.iloc[-1] if n else START_BANK,
        "max_drawdown": max_dd,
    }


def run():
    all_bets = []
    for league in LEAGUES:
        if league in EXCLUDED_LEAGUES:
            continue
        b = backtest_league(league)
        if b is not None and len(b):
            s = summarize(b)
            print(f"\n=== {league} ({LEAGUES[league]}) ===")
            for k, v in s.items():
                print(f"  {k:14s}: {v:.4f}" if isinstance(v, float) else f"  {k:14s}: {v}")
            all_bets.append(b)
    if not all_bets:
        print("Немає ставок — перевірте дані/пороги.")
        return
    bets = pd.concat(all_bets, ignore_index=True).sort_values("date")
    bets.to_csv("backtest_bets.csv", index=False)
    total_profit = bets.profit.sum()
    total_staked = bets.stake.sum()
    print(f"\n=== РАЗОМ (edge>={EDGE_THRESHOLD:.0%}, flat {STAKE_FRACTION:.0%} банку) ===")
    print(f"  ставок        : {len(bets)}")
    print(f"  оборот        : {total_staked:.0f}")
    print(f"  прибуток      : {total_profit:+.0f}")
    print(f"  ROI           : {total_profit/total_staked:+.4f}")


if __name__ == "__main__":
    run()
