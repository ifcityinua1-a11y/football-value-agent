#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sharpodds.py — реальні передматчеві коефіцієнти 1X2 з SharpAPI.io одним запитом.

Дизайн (один запит завжди ок, free tier = 12 зап/хв):
  GET /api/v1/odds?sport=soccer&league=<slugs,через кому>&market=moneyline&is_live=false&limit=200
  Фільтр league приймає значення через кому, тому всі ліги прогону
  забираються ОДНИМ запитом (пагінація через cursor, на випадок зайвих рядків).
  Далі матчі прогону зіставляються з подіями SharpAPI локально, по нормалізованих
  назвах команд (без діакритики, суфіксів FC/CF тощо) + дата кік-офф.

Використання:
  SHARPAPI_KEY=sk_live_... python3 sharpodds.py <csv1> [csv2 ...]
  (ключ можна передати і argv: --key sk_live_...)

Що пише у CSV:
  odds_1, odds_X, odds_2 — декімальні кефи (найкращі з доступних книг),
  odds_X_dk / odds_X_fd — кеф на нічию окремо по DraftKings чи FanDuel,
  odds_book, odds_ts — яка книга дала кеф і час знімання.
  Якщо кефів немає — odds_st текст пустий, odds_book=no_odds (чесно, без фейків).
"""
import os
import sys
import csv
import json
import time
import unicodedata
from datetime import datetime, timezone

import requests

BASE = "https://api.sharpapi.io/api/v1"
# Співвіднесення назв ліг у прогонових CSV (FotMob) з id ліг SharpAPI.
LEAGUE_MAP = {
    "serie b": "serie_b",
    "league one": "england_-_league_1",
    "league two": "england_-_league_2",
    "thai league 2": "thailand_-_thai_league_2",
}
# Суфікси, якими книги обганяють назви, а наш CSV не містить (і навпаки).
DROP_TOK = {"fc", "cf", "ac", "as", "utd", "united", "afc"}

def fold(s: str) -> str:
    """ASCII-фолд + нижній регістр + тільки літери/цифри/пробіли."""
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return "".join(ch for ch in s.lower() if ch.isalnum() or ch.isspace())


def toks(name: str) -> set:
    t = fold(name).split()
    return {x for x in t if x not in DROP_TOK}


def parse_ko(s: str):
    """Кік-офф рядка CSV -> aware datetime (або None)."""
    s = (s or "").strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=timezone.utc) \
            if not s.endswith("Z") else datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        try:
            return datetime.strptime(s, "%Y-%m-%dT%H:%M").astimezone(timezone.utc)
        except Exception:
            return None


def fetch_all(key: str, leagues: list) -> list:
    """ОДИН запит (з пагінацією cursor) на всі ліги. Повертає список рядків кефів."""
    out, cursor, calls = [], None, 0
    session = requests.Session()
    while True:
        params = {
            "sport": "soccer",
            "league": ",".join(leagues),
            "market": "moneyline",
            "is_live": "false",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        r = session.get(f"{BASE}/odds", headers={"X-API-Key": key},
                        params=params, timeout=30)
        calls += 1
        if r.status_code != 200:
            print(f"  HTTP {r.status_code} на /odds (запит #{calls}): {r.text[:200]}")
            break
        d = r.json()
        rows = d.get("data") or []
        updated = d.get("updated_at")
        print(f"  запит #{calls}: +{len(rows)} рядків (updated_at={updated}, X-Data-Delay={r.headers.get('X-Data-Delay')})")
        for x in rows:
            x["_updated_at"] = updated
        out.extend(rows)
        pg = d.get("pagination") or {}
        cursor = pg.get("next_cursor")
        if pg.get("has_more") and cursor:
            continue
        break
    print(f"  разом: {len(out)} рядків кефів, {calls} запит(и)")
    return out


def match_events(csv_rows: list, odds_rows: list) -> dict:
    """Зіставлення подій SharpAPI з рядками CSV: {mid: [row кефів, ...]}."""
    evs = {}
    for x in odds_rows:
        evs.setdefault(x["event_id"], []).append(x)
    best = {}
    for r in csv_rows:
        th, ta = toks(r["home"]), toks(r["away"])
        ko = parse_ko(r["kickoff_utc"])
        cand = []
        for ev_id, lst in evs.items():
            x = lst[0]
            kh, ka = toks(x.get("home_team") or ""), toks(x.get("away_team") or "")
            if not kh or not ka:
                continue
            same = (th <= kh and ta <= ka) or (kh <= th and ka <= ta)
            if not same:
                continue
            ek = x.get("event_start_time") or ""
            dt = 9e9
            try:
                dk = datetime.fromisoformat(ek.replace("Z", "+00:00"))
                if ko:
                    dt = abs((dk - ko).total_seconds())
            except Exception:
                pass
            if dt <= 172800:  # ±48 год від кіл-оффа з CSV
                cand.append((dt, ev_id))
        if not cand:
            continue
        cand.sort()
        best[r["mid"]] = evs[cand[0][1]]
    return best


def _sel_eq(a, b) -> bool:
    """Збіг selection з назвою команди: взаємний підмножинний набір токенів
    ('US Palermo' vs 'Palermo', 'Leicester' vs 'Leicester City')."""
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return False
    return ta == tb or ta <= tb or tb <= ta


def best_by_sel(rows: list, sel):
    """Максимальний декімальний кеф серед доступних книг для selection
    (sel: ім'я команди або 'Draw'; збіг взаємний підмножинний)."""
    vals = {}
    for x in rows:
        if x.get("market_type") != "moneyline":
            continue
        if not _sel_eq(x.get("selection") or "", sel):
            continue
        v = x.get("odds_decimal")
        if not v:
            continue
        vals[x.get("sportsbook") or "?"] = float(v)
    if not vals:
        return None, {}
    return max(vals.values()), vals


def main():
    key = None
    files = []
    a = sys.argv[1:]
    i = 0
    while i < len(a):
        if a[i] == "--key":
            key = a[i + 1]
            i += 2
        else:
            files.append(a[i])
            i += 1
    key = key or os.environ.get("SHARPAPI_KEY")
    if not key or not files:
        print(__doc__)
        sys.exit(1)

    # 1) читаємо CSV, збираємо ліги відібраних матчів
    tables = []
    all_lgs = {}
    for f in files:
        rows = list(csv.DictReader(open(f, encoding="utf-8"), delimiter=";"))
        for r in rows:
            if (r.get("p_final") or r.get("p_simple") or "").strip():
                lg = (r.get("league") or "").strip()
                sl = LEAGUE_MAP.get(fold(lg).strip())
                if sl:
                    all_lgs[sl] = lg
        tables.append((f, rows))
    keys = sorted(all_lgs.keys())
    print(f"Ліги відбору -> {[(all_lgs[k], k) for k in keys]}")
    if not keys:
        print("Відібраних матчів не знайдено — вихід.")
        sys.exit(2)

    # 2) ОДИН запит на всі ліги
    odds = fetch_all(key, keys)

    # 3) нові колонки (якщо нема — додаємо)
    NEWC = ["odds_1", "odds_X", "odds_2", "odds_X_dk", "odds_X_fd", "odds_book", "odds_ts"]
    for f, rows in tables:
        need = [c for c in NEWC if rows and c not in rows[0]]
        if need:
            order = list(rows[0].keys())
            for c in need:
                order.append(c)
            for r in rows:
                for c in need:
                    r.setdefault(c, "")
                    r[c] = r[c] or ("" if c != "odds_X" else r.get("odds_X", ""))
            # перейменування полів: зберу заново в правильному порядку
            rows = [{c: r.get(c, "") for c in order} for r in rows]

    # 4) зіставлення + запис
    n_hit = 0
    for f, rows in tables:
        ok = [r for r in rows
              if (r.get("p_final") or r.get("p_simple") or "").strip()]
        bm = match_events(ok, odds)
        for r in ok:
            lst = bm.get(r["mid"])
            if not lst:
                r["odds_book"] = "no_odds"
                continue
            hnm, anm = r["home"], r["away"]
            v1, b1 = best_by_sel(lst, hnm)
            vx, bx = best_by_sel(lst, "Draw")
            v2, b2 = best_by_sel(lst, anm)
            r["odds_1"] = v1 or ""
            r["odds_X"] = vx or r.get("odds_X") or ""
            r["odds_2"] = v2 or ""
            r["odds_X_dk"] = bx.get("draftkings", "")
            r["odds_X_fd"] = bx.get("fanduel", "")
            r["odds_book"] = ("draftkings,fanduel" if len(bx) > 1 else
                              (",".join(sorted(bx)) if bx else "no_odds"))
            r["odds_ts"] = lst[0].get("_updated_at") or ""
            if vx:
                n_hit += 1
        with open(f, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, delimiter=";", fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"{f}: оновлено, кеф на X має {sum(1 for r in ok if r.get('odds_X'))}/{len(ok)} відібраних")
    print(f"Підсумок: кеф X знайдено для {n_hit} рядків.")


if __name__ == "__main__":
    main()
