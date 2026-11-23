#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HT/FT сценарії: зберегти прогнози або перевірити минулі результати.

Використання:
  python3 htft_scen.py predict  [--hours 24]   # зберігає відкриті прогнози (snapshots + open csv)
  python3 htft_scen.py verify   [файл.csv]     # звіряє відкриті прогнози з результатами

Прогноз: бленд 0.5 Пуассон (половини, поправка на соперника) + 0.5 емпірика
частот 9 сценаріїв команд (Лаплас 1.2). Прогноз = top-1 клітинка.
Точність методу (walk-forward, 1379 матчів): ~27% влучань top-1.
"""
import json, os, sys, time, math, unicodedata, csv, glob
import datetime as dt2

CELLS = ['1/1','1/X','1/2','X/1','X/X','X/2','2/1','2/X','2/2']
TZ = dt2.timezone(dt2.timedelta(hours=2))
NOW = time.time()

def nrm(s):
    s = unicodedata.normalize("NFD", (s or "").lower())
    return "".join(c for c in s if c.isalnum())

def cell_of(r):
    ht = '1' if r["hg1"] > r["ag1"] else ('X' if r["hg1"] == r["ag1"] else '2')
    h, a = r["hg1"] + r["hg2"], r["ag1"] + r["ag2"]
    return ht + '/' + ('1' if h > a else ('X' if h == a else '2'))

def rate(l, c):
    n = len(l)
    return (sum(r2[c] for r2 in l) + 0.5) / (n + 1)

def pmf(l, kmax):
    return [math.exp(-l) * l ** k / math.factorial(k) for k in range(kmax + 1)]

def res(x, y):
    return '1' if x > y else ('X' if x == y else '2')

def pois_cells(l1h, l1a, l2h, l2a, gmax=7):
    P = {}
    g1h, g1a, g2h, g2a = pmf(l1h, gmax), pmf(l1a, gmax), pmf(l2h, gmax), pmf(l2a, gmax)
    for i, pi in enumerate(g1h):
        for j, pj in enumerate(g1a):
            ht = res(i, j)
            for k, pk in enumerate(g2h):
                for m, pm2 in enumerate(g2a):
                    C = ht + '/' + res(i + k, j + m)
                    P[C] = P.get(C, 0.0) + pi * pj * pk * pm2
    return P

def load_rows(lid):
    p = f"data/fotmob/tables/{lid}_rows.json"
    rows = json.load(open(p))
    def t(r): return time.mktime(time.strptime(r["ts"][:19], "%Y-%m-%dT%H:%M:%S"))
    return [r for r in rows if t(r) <= NOW and all(r.get(k) is not None for k in ("hg1","ag1","hg2","ag2"))]

def upcoming(hours):
    out = []
    for d in (dt2.datetime.now(dt2.timezone.utc) - dt2.timedelta(days=1),
              dt2.datetime.now(dt2.timezone.utc),
              dt2.datetime.now(dt2.timezone.utc) + dt2.timedelta(days=1)):
        p = f"data/fotmob/_dates/{d.strftime('%Y%m%d')}.json"
        if not os.path.exists(p): continue
        j = json.load(open(p))
        for lg in j.get("leagues", []):
            for m in lg.get("matches", []):
                st = m.get("status", {})
                u = st.get("utcTime", "") or ""
                try: du = dt2.datetime.fromisoformat(u.replace("Z", "+00:00"))
                except Exception: continue
                if st.get("finished") or st.get("cancelled"): continue
                # кубкові турніри виключені за каталогом (уелф/cup/copa/... )
                try:
                    from scout_fotmob import is_cup
                    if is_cup(lg.get("name") or "", lg.get("id")): continue
                except Exception:
                    pass
                if du.timestamp() < NOW - 0.25 * 3600 or du.timestamp() > NOW + hours * 3600: continue
                out.append({"mid": m["id"], "utc": st["utcTime"][:16], "lg": lg["name"],
                            "lid": lg.get("id"), "h": m["home"]["name"], "a": m["away"]["name"],
                            "ts": du.timestamp()})
    out.sort(key=lambda x: x["ts"])
    return out

def predict_match(rows, h, a):
    def find(nm):
        best = None
        for tt in set(r["home"] for r in rows) | set(r["away"] for r in rows):
            if nrm(tt) == nrm(nm): return tt
            if nrm(nm) in nrm(tt) or nrm(tt) in nrm(nm): best = tt
        return best
    H, A = find(h), find(a)
    if not H or not A: return None
    hs = [r for r in rows if r["home"] == H]; aw = [r for r in rows if r["away"] == A]
    if len(hs) < 8 or len(aw) < 8: return None
    na1, nh1, na2, nh2 = rate(rows,"hg1"), rate(rows,"ag1"), rate(rows,"hg2"), rate(rows,"ag2")
    l1h = rate(hs,"hg1") * (rate(aw,"hg1") / na1); l1a = rate(aw,"ag1") * (rate(hs,"ag1") / nh1)
    l2h = rate(hs,"hg2") * (rate(aw,"hg2") / na2); l2a = rate(aw,"ag2") * (rate(hs,"ag2") / nh2)
    Pc = pois_cells(l1h, l1a, l2h, l2a)
    Pp = {c: max(Pc.get(c, 0), 1e-4) for c in CELLS}
    s = sum(Pp.values()); Pp = {c: Pp[c] / s for c in CELLS}
    def emp(l):
        d = {c: 1.2 for c in CELLS}
        for rr in l: d[cell_of(rr)] += 1
        s2 = sum(d.values()); return {c: d[c] / s2 for c in CELLS}
    Dh, Da = emp(hs), emp(aw)
    Pe = {c: 0.5 * Dh[c] + 0.5 * Da[c] for c in CELLS}
    s = sum(Pe.values()); Pe = {c: Pe[c] / s for c in CELLS}
    Pb = {c: 0.5 * Pp[c] + 0.5 * Pe[c] for c in CELLS}
    basec = {c: 0 for c in CELLS}
    for r in rows: basec[cell_of(r)] += 1
    nb = len(rows)
    top = sorted(CELLS, key=lambda c: -Pb[c])
    return {"P": Pb, "base": {c: basec[c] / nb for c in CELLS}, "top": top[:3],
            "n_home": len(hs), "n_away": len(aw), "n_rows": nb}

def md_cell(mid):
    """HT/FT клітинка з cached matchDetails (події голів по таймах)."""
    p = f"data/fotmob/md/{mid}.json"
    if not os.path.exists(p): return None
    j = json.load(open(p))
    ev = (((j.get("content") or {}).get("matchFacts") or {}).get("events") or {}).get("events") or []
    hg1 = hg2 = ag1 = ag2 = 0
    for e in ev:
        if e.get("type") != "goal" or e.get("goalType") in ("OWN_GOAL",):  # автоголи зарах. супернику
            continue
        mn = e.get("time") or 0
        side = e.get("team")  # 'home'/'away' у FotMob? перевіримо поле
        return None  # заповнюється нижче у verify через спрощену розгортку
    return None

def md_halves(mid):
    """(hg1,ag1,hg2,ag2) з cached matchDetailsGoals: тип='Goal', isHome, ownGoal."""
    p = f"data/fotmob/md/{mid}.json"
    if not os.path.exists(p): return None
    j = json.load(open(p))
    mf = (j.get("content") or {}).get("matchFacts") or {}
    ev = mf.get("events") or {}
    evs = ev.get("events") if isinstance(ev, dict) else ev
    if not evs: return None
    hg1 = hg2 = ag1 = ag2 = 0
    any_goal = False
    for e in evs:
        typ = (e.get("type") or "").lower()
        if typ not in ("goal", "goalpenalty", "penalty"): continue
        if typ != "goal": continue
        any_goal = True
        is_home = e.get("isHome")
        if is_home is None: return None
        mn = int(e.get("time") or 0)
        og = bool(e.get("ownGoal"))
        # хто зараховується: свій гол — супернику
        to_home = (is_home and not og) or ((not is_home) and og)
        if mn <= 45:
            hg1 += 1 if to_home else 0; ag1 += 0 if to_home else 1
        else:
            hg2 += 1 if to_home else 0; ag2 += 0 if to_home else 1
    if not any_goal: return None
    return (hg1, ag1, hg2, ag2)

def cmd_predict(hours=24):
    ms = upcoming(hours)
    # індекс: (команда, lid) -> lid у таблицях; day-JSON ліг часто дає ЧУЖИЙ id
    # (uniqueTournament замість league), тож таблицю шукаємо за СПРАВЖНІМИ командами
    have = set()
    _team_lids = {}
    for f in os.listdir("data/fotmob/tables"):
        if f.endswith("_rows.json"):
            try:
                _lid = int(f.split("_")[0]); have.add(_lid)
                _rr = json.load(open(os.path.join("data/fotmob/tables", f)))
                for _r in _rr:
                    _team_lids.setdefault(_r["home"], set()).add(_lid)
                    _team_lids.setdefault(_r["away"], set()).add(_lid)
            except Exception: pass
    def _resolve_lid(h, a, lid):
        if lid in have: return lid
        both = _team_lids.get(h, set()) & _team_lids.get(a, set())
        if len(both) >= 1: return both.pop()
        return None
    ts = dt2.datetime.now(TZ).strftime("%Y%m%d_%H%M")
    out_csv = f"data/fotmob/reports/htft_open_{ts}.csv"
    n_ok = 0
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    # p_* — ТЗМ v1 (незалежні тайми); q_* — ТЗМ v2 (50/50 з переходами ліги); base_* — лига
    hdr = ["mid","kickoff_utc","kickoff_kyiv","league","home","away","n_h","n_a","n_rows"]
    hdr += ["p_"+c for c in CELLS] + ["base_"+c for c in CELLS] + ["q_"+c for c in CELLS] + ["refusal"]
    w.writerow(hdr)
    for m in ms:
        lid = _resolve_lid(m["h"], m["a"], m["lid"])
        kyiv = (dt2.datetime.fromisoformat(m["utc"] + "+00:00") + dt2.timedelta(hours=2)).strftime("%d.%m %H:%M")
        if lid is None:
            # чесна відмова: немає таблиці сезону для цієї ліги (раніше скіпалась мовчки!)
            w.writerow([m["mid"], m["utc"], kyiv, m["lg"], m["h"], m["a"], "", "", ""] + [""]*27 + ["no_table"])
            print(f"[ВІДМОВА] {m['lg']} | {kyiv} | {m['h']} - {m['a']} (no_table)")
            continue
        try: rows = load_rows(lid)
        except Exception:
            w.writerow([m["mid"], m["utc"], kyiv, m["lg"], m["h"], m["a"], "", "", ""] + [""]*27 + ["no_table"])
            continue
        if len(rows) < 30:
            w.writerow([m["mid"], m["utc"], kyiv, m["lg"], m["h"], m["a"], "", "", len(rows)] + [""]*27 + [f"league_n={len(rows)}"])
            continue
        rows.sort(key=lambda r: r["ts"])
        ref = ""
        def find(nm):
            best = None
            for tt in set(r["home"] for r in rows) | set(r["away"] for r in rows):
                if nrm(tt) == nrm(nm): return tt
                if nrm(nm) in nrm(tt) or nrm(tt) in nrm(nm): best = tt
            return best
        H, A = find(m["h"]), find(m["a"])
        hs = [r for r in rows if r["home"] == H] if H else []
        aw = [r for r in rows if r["away"] == A] if A else []
        pr = None
        if not H or not A: ref = "nomatch"
        elif len(hs) < 8 or len(aw) < 8: ref = f"n={len(hs)}/{len(aw)}"
        else:
            # ТЗМ v2: 50/50 (v1 незалежні тайми; Пуассон 1Т x реальні переходи ліги)
            pr = predict_v2_from_sorted(rows, len(rows), hs, aw)
        kyiv = (dt2.datetime.fromisoformat(m["utc"] + "+00:00") + dt2.timedelta(hours=2)).strftime("%d.%m %H:%M")
        if pr is None:
            w.writerow([m["mid"], m["utc"], kyiv, m["lg"], m["h"], m["a"], len(hs), len(aw), len(rows)] + [""]*27 + [ref])
            print(f"[ВІДМОВА] {m['lg']} | {kyiv} | {m['h']} - {m['a']} ({ref})")
            continue
        row = [m["mid"], m["utc"], kyiv, m["lg"], m["h"], m["a"], len(hs), len(aw), len(rows)]
        row += [f"{pr['P_v1'][c]:.4f}" for c in CELLS]
        row += [f"{pr['base'][c]:.4f}" for c in CELLS]
        row += [f"{pr['P'][c]:.4f}" for c in CELLS]
        row += [""]
        w.writerow(row)
        n_ok += 1
        t1 = pr["top"][0]
        print(f"{m['lg']} | {kyiv} | {m['h']} - {m['a']} => v2 {t1} {pr['P'][t1]*100:.0f}% (v1 {pr['P_v1'][t1]*100:.0f}%, ліга {pr['base'][t1]*100:.0f}%)")
    f.close()
    print(f"\nЗбережено: {out_csv} ({n_ok} прогнозів + відмови)")

LEAGUES_FULL = [("LaLiga2",140),("J1",223),("J2",8974),("J3",9136),("NatLeagueENG",117),("EersteDivisie",111),("SUI-Challenge",163),("BEL-1DivB",264),("GER2",146),("GER3",8971),("FRA-L2",8973),("NOR",59)]

def cmd_backfill(minn=8):
    """Walk-forward прогнози на всі історичні матчі ліг: повна матриця + факт."""
    ts = dt2.datetime.now(TZ).strftime("%Y%m%d_%H%M")
    out_csv = f"data/fotmob/reports/htft_history_{ts}.csv"
    total = 0
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    hdr = ["league","lid","mid","ts","home","away","n_h","n_a","n_rows","true_cell"] + ["p_"+c for c in CELLS] + ["base_"+c for c in CELLS] + ["q_"+c for c in CELLS]
    w.writerow(hdr)
    for lname, lid in LEAGUES_FULL:
        try: rows = json.load(open(f"data/fotmob/tables/{lid}_rows.json"))
        except Exception:
            print(f"{lname}: немає rows, пропуск"); continue
        def t(r): return time.mktime(time.strptime(r["ts"][:19], "%Y-%m-%dT%H:%M:%S"))
        rows = sorted([r for r in rows if t(r) <= NOW and all(r.get(k) is not None for k in ("hg1","ag1","hg2","ag2"))], key=lambda r: r["ts"])
        if len(rows) < 30:
            print(f"{lname}: only {len(rows)} rows, skip"); continue
        teams = set(r["home"] for r in rows) | set(r["away"] for r in rows)
        idx_h = {x: [] for x in teams}; idx_a = {x: [] for x in teams}
        for k, r in enumerate(rows):
            idx_h[r["home"]].append(k); idx_a[r["away"]].append(k)
        nlg = 0
        for k, r in enumerate(rows):
            hs = [rows[j] for j in idx_h[r["home"]] if j < k]
            aw = [rows[j] for j in idx_a[r["away"]] if j < k]
            if len(hs) < minn or len(aw) < minn: continue
            pr = predict_v2_from_sorted(rows, k, hs, aw)
            if pr is None: continue
            row = [lname, lid, r["id"], r["ts"][:16], r["home"], r["away"], len(hs), len(aw), len(rows), pr["true"]]
            row += [f"{pr['P_v1'][c]:.4f}" for c in CELLS]
            row += [f"{pr['base'][c]:.4f}" for c in CELLS]
            row += [f"{pr['P'][c]:.4f}" for c in CELLS]
            w.writerow(row); nlg += 1
        print(f"{lname}: записано {nlg}")
        total += nlg
    f.close()
    print(f"\nЗбережено: {out_csv} ({total} рядів)")

def predict_match_from_sorted(rows, k, hs, aw):
    """Прогноз для rows[k] тільки малим prior; повертає P, base, true."""
    prior = rows[:k]
    if not prior: return None
    def rate2(l, c): n = len(l); return (sum(r2[c] for r2 in l) + 0.5) / (n + 1)
    na1, nh1, na2, nh2 = rate2(prior,"hg1"), rate2(prior,"ag1"), rate2(prior,"hg2"), rate2(prior,"ag2")
    l1h = rate2(hs,"hg1") * (rate2(aw,"hg1") / na1); l1a = rate2(aw,"ag1") * (rate2(hs,"ag1") / nh1)
    l2h = rate2(hs,"hg2") * (rate2(aw,"hg2") / na2); l2a = rate2(aw,"ag2") * (rate2(hs,"ag2") / nh2)
    Pc = pois_cells(l1h, l1a, l2h, l2a)
    Pp = {c: max(Pc.get(c, 0), 1e-4) for c in CELLS}
    s = sum(Pp.values()); Pp = {c: Pp[c] / s for c in CELLS}
    def emp(l):
        d = {c: 1.2 for c in CELLS}
        for rr in l: d[cell_of(rr)] += 1
        s2 = sum(d.values()); return {c: d[c] / s2 for c in CELLS}
    Dh, Da = emp(hs), emp(aw)
    Pe = {c: 0.5 * Dh[c] + 0.5 * Da[c] for c in CELLS}
    s = sum(Pe.values()); Pe = {c: Pe[c] / s for c in CELLS}
    Pb = {c: 0.5 * Pp[c] + 0.5 * Pe[c] for c in CELLS}
    basec = {c: 0 for c in CELLS}
    for rr in prior: basec[cell_of(rr)] += 1
    nb = len(prior)
    return {"P": Pb, "base": {c: basec[c] / nb for c in CELLS},
            "true": (cell_of(rows[k]) if k < len(rows) else None)}

# ===================== ТЗМ v2 (21.11.2026) =====================
# Користувач: "опирайся поки на показники ліги". Чесний walk-forward бектест
# на 1752 матчах 28 ліг (ліга >=300 рядків, prior гравців >=8, LOO):
#   V0 база ліги              топ-1 27.7% | топ-3 60.8% | ср. p факту 0.165
#   v1 незалежні тайми (V1)   топ-1 28.8% | топ-3 57.9% | 0.187
#   P(1Т)пуассон x T ліги(V2) топ-1 28.3% | топ-3 60.3% | 0.176
#   V3 = 50/50 (ось v2)       топ-1 28.8% | топ-3 61.0% | 0.181  <- найкращий
# Переходи T фіксують головну ваду v1 (незалежні тайми): топ-3 57.9% -> 61.0%.
# H2H у v2 НЕ входить: H2H-патерн сам по собі гірший за лігу (бектест 597 матчів:
# топ-1 20.9% vs 29.5% за лігою; 3-5 матчів пари не описують 9 клітинок).
# GLOBAL_T - виміряно на 27 621 реальному матчі (behavior_scan, 21.11.2026).
GLOBAL_T = {"1": {"1": 0.768, "X": 0.152, "2": 0.079},
            "X": {"1": 0.438, "X": 0.231, "2": 0.331},
            "2": {"1": 0.127, "X": 0.194, "2": 0.679}}
WGLOB = 150.0  # вага "заліза" (глобальної матриці) при згладжуванні переходів малої ліги


def _dir(x, y):
    return "1" if x > y else ("2" if x < y else "X")


def transitions_from(rows):
    """Реальні переходи 1Т -> фінал по лігі, згладжені глобальним залізом."""
    T = {}
    for d in "12X":
        cnt = {"1": 0.0, "X": 0.0, "2": 0.0}
        for r in rows:
            if _dir(r["hg1"], r["ag1"]) == d:
                cnt[_dir(r["hg1"] + r["hg2"], r["ag1"] + r["ag2"])] += 1
        s = sum(cnt.values())
        T[d] = {f: (cnt[f] + WGLOB * GLOBAL_T[d][f]) / (s + WGLOB) for f in "12X"}
    return T


def predict_v2_from_sorted(rows, k, hs, aw):
    """ТЗМ v2 = 50/50 (v1 незалежні тайми; Пуассон 1Т по командах x переходи ліги)."""
    prior = rows[:k]
    if not prior:
        return None

    def rate2(l, c):
        n = len(l)
        return (sum(r2[c] for r2 in l) + 0.5) / (n + 1)

    na1, nh1 = rate2(prior, "hg1"), rate2(prior, "ag1")
    na2, nh2 = rate2(prior, "hg2"), rate2(prior, "ag2")
    l1h = rate2(hs, "hg1") * (rate2(aw, "hg1") / na1)
    l1a = rate2(aw, "ag1") * (rate2(hs, "ag1") / nh1)
    l2h = rate2(hs, "hg2") * (rate2(aw, "hg2") / na2)
    l2a = rate2(aw, "ag2") * (rate2(hs, "ag2") / nh2)
    # V1: незалежні тайми (стара v1-компонента)
    Pc = pois_cells(l1h, l1a, l2h, l2a)
    V1 = {c: max(Pc.get(c, 0), 1e-4) for c in CELLS}
    s = sum(V1.values())
    V1 = {c: V1[c] / s for c in CELLS}
    # V2-компонента: P(1Т) Пуассоном по командах x РЕАЛЬНІ переходи ліги
    p1h, p1a = pmf(l1h, 7), pmf(l1a, 7)
    P1T = {"1": 0.0, "X": 0.0, "2": 0.0}
    for i in range(8):
        for j in range(8):
            P1T[_dir(i, j)] += p1h[i] * p1a[j]
    T = transitions_from(prior)
    V2 = {d + "/" + f: P1T[d] * T[d][f] for d in "12X" for f in "12X"}
    # база ліги (контроль)
    basec = {c: 0 for c in CELLS}
    for rr in prior:
        basec[cell_of(rr)] += 1
    nb = len(prior)
    Pmix = {c: 0.5 * V1[c] + 0.5 * V2[c] for c in CELLS}
    s = sum(Pmix.values())
    Pmix = {c: Pmix[c] / s for c in CELLS}
    top = sorted(CELLS, key=lambda c: -Pmix[c])
    return {"P": Pmix, "P_v1": V1, "P_v2": V2, "base": {c: basec[c] / nb for c in CELLS},
            "top": top[:3], "true": cell_of(rows[k]) if k < len(rows) else None,
            "n_home": len(hs), "n_away": len(aw), "n_rows": nb}


def cmd_verify(path=None):
    path = path or sorted(glob.glob("data/fotmob/reports/htft_open_*.csv"))[-1]
    print(f"Перевіряю {path}")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    n_hit1 = n_hit3 = n_tot = 0
    pending = []
    for r in rows:
        mid = int(r["mid"])
        halves = md_halves(mid)
        if halves is None:
            pending.append(r); continue
        hg1, ag1, hg2, ag2 = halves
        true = ('1' if hg1 > ag1 else ('X' if hg1 == ag1 else '2')) + '/' + \
               ('1' if hg1+hg2 > ag1+ag2 else ('X' if hg1+hg2 == ag1+ag2 else '2'))
        n_tot += 1
        ok1 = (r["top1"] == true)
        ok3 = (true in (r["top1"], r["top2"], r["top3"]))
        n_hit1 += ok1; n_hit3 += ok3
        print(f"{'ВЛУЧАВ' if ok1 else ('у топ-3' if ok3 else 'ПРОМАХ ')} | {r['kickoff_kyiv']} | {r['home']} - {r['away']} | прогноз {r['top1']} P={r['p1']} -> факт {true} | рахунок 1Т {hg1}:{ag1}, 2Т {hg2}:{ag2}")
    print(f"\nTop-1 влучило: {n_hit1}/{n_tot} = {n_hit1/max(n_tot,1)*100:.1f}% (очікування ~27%)")
    print(f"Top-3 покрив:  {n_hit3}/{n_tot} = {n_hit3/max(n_tot,1)*100:.1f}%")
    if pending:
        print(f"Ще не завершено/нема даних: {len(pending)} (наприклад {pending[0]['home']} - {pending[0]['away']})")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if mode == "predict":
        hours = 24
        if len(sys.argv) > 2: hours = int(sys.argv[2])
        cmd_predict(hours)
    elif mode == "backfill":
        cmd_backfill(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif mode == "verify":
        cmd_verify(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(__doc__)
