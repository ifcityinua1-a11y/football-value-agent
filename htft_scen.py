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
    have = set()
    for f in os.listdir("data/fotmob/tables"):
        if f.endswith("_rows.json"):
            try: have.add(int(f.split("_")[0]))
            except Exception: pass
    ts = dt2.datetime.now(TZ).strftime("%Y%m%d_%H%M")
    out_csv = f"data/fotmob/reports/htft_open_{ts}.csv"
    n_ok = 0
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mid","kickoff_kyiv","league","home","away","top1","p1","base1","top2","p2","top3","p3","n_h","n_a"])
        for m in ms:
            lid = m["lid"]
            if lid not in have: continue
            try: rows = load_rows(lid)
            except Exception: continue
            if len(rows) < 30: continue
            pr = predict_match(rows, m["h"], m["a"])
            if pr is None:
                print(f"[ВІДМОВА] {m['lg']} | {m['utc']} UTC | {m['h']} - {m['a']}")
                continue
            t1, t2, t3 = pr["top"]
            kyiv = (dt2.datetime.fromisoformat(m["utc"] + "+00:00") + dt2.timedelta(hours=2)).strftime("%d.%m %H:%M")
            w.writerow([m["mid"], kyiv, m["lg"], m["h"], m["a"],
                        t1, f"{pr['P'][t1]:.3f}", f"{pr['base'][t1]:.3f}",
                        t2, f"{pr['P'][t2]:.3f}", t3, f"{pr['P'][t3]:.3f}",
                        pr["n_home"], pr["n_away"]])
            n_ok += 1
            print(f"{m['lg']} | {kyiv} | {m['h']} - {m['a']} => {t1} P={pr['P'][t1]*100:.0f}% (ліга {pr['base'][t1]*100:.0f}%) | 2-й: {t2} {pr['P'][t2]*100:.0f}%")
    print(f"\nЗбережено: {out_csv} ({n_ok} прогнозів)")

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
    elif mode == "verify":
        cmd_verify(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        print(__doc__)
