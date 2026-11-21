# -*- coding: utf-8 -*-
"""draw_simple.py — ПРОСТА СХЕМА пошуку нічийних матчів (v3, рішення користувача 21.11).

7 правил:
 1. Ліга з часткою нічиїх > 30% (365д АБО 730д, n>=60).
 2. У вікні 365д зіграно >= 10 турів (nb >= 5 * к-ть команд).
 3. ОБИДВІ команди: dsh (частка нічиїх в останніх 10 матчах) >= 20%. Інакше — чесна відмова.
 4. Кластери: однаковий кластер -> буст; різні, але обидві dsh >= 33% -> менший буст.
 5. Сила приблизно рівна (|Δppg| <= 0.30 як проксі Elo) -> буст.
 6. Домашня/виїзна "любов до нічиїх": команда має більше нічиїх вдома і грає вдома
    (симетрично для гостя) -> буст (мін 10 матчів у спліті).
 7. Профіль ТМ2.5 в ОБОХ команд (>50% з останніх 12) -> буст; H2H >=3 матчів за 3 роки
    і ХОЧ ОДНА нічия -> буст.

Прирости ВИМІРЯНІ walk-forward на пулі простої схеми (1554 матча, факт нічиїх 27.0%):
    однаковий кластер      +3.5 п.п. (30.5% vs 27.0%, n=259)
    обидва ТМ2.5           +2.7 п.п. (29.7%, n=390)
    сила рівна             +1.8 п.п. (28.8%, n=601)
    різні, обоє >=33%      +1.3 п.п. (28.3%, n=244)
    виїзд любить нічиї     +0.7 п.п. (27.7%, n=458)
    h2h є нічия            +0.7 п.п. (27.7%, n=94 — МАЛИЙ n, шум)
    дім любить нічиї       +0.6 п.п. (27.6%, n=449)
BOOST_SCALE=0.5 за замовчуванням (компроміс: топ-10% 30.3% vs 27.0%;
при 1.0 топ-10% 34.2%, але абсолютні p перекачують).
Важливо: ця схема — ВІДБІРНИК/РАНЖУВАЛЬНИК. Як fair-імовірність для VALUE брати
калібровану p з draw_model.py (logloss 0.5876 vs 0.5920 на тому ж наборі).
Команди: backtest | predict --hours N
"""
import os, sys, math, csv
import datetime as dt2
from collections import defaultdict

sys.path.insert(0, os.getcwd())
import draw_model as dm
from draw_model import league_rate, team_index, ts_to_epoch, LIFE, LIFE2, LeagueState, DrawModel

# ---------------- параметри простої схеми ----------------
LG_THR   = 0.30   # правило 1
TOURS    = 10     # правило 2
PROP_THR = 0.20   # правило 3 (2 з 10)
PROP_WIN = 10
GAP_EQ   = 0.30   # правило 5 (Elo-проксі)
VEN_MIN  = 10     # правило 6
U25_WIN  = 12     # правило 7-голи
U25_THR  = 0.50
H2H_N    = 3      # правило 7-MM
H2H_Y    = 3 * 365 * 86400.0
BOOST_SCALE = float(os.environ.get("BOOST_SCALE", "0.5"))

BOOST_RAW = {  # виміряно walk-forward (див. докстрінг)
    "кластер_однаковий":     0.035,
    "обидва_ТМ2.5":          0.027,
    "сила_рівна":            0.018,
    "різні_але_обоє>=33%":   0.013,
    "виїзд_любить_нічії":    0.007,
    "h2h_є_нічия":           0.007,
    "дім_любить_нічії":      0.006,
}
BOOST = {k: v * BOOST_SCALE for k, v in BOOST_RAW.items()}


class SimpleEngine:
    """Рахує показники ТІЛЬКИ з матчів до певного моменту."""

    def __init__(self, ligs):
        self.ligs = ligs
        self.st = LeagueState()
        self.hist = defaultdict(list)
        self.vhome = defaultdict(list)
        self.vaway = defaultdict(list)
        self.tg = defaultdict(list)
        self.pair = defaultdict(list)

    def add(self, r, te):
        h, a, hg, ag = r["home"], r["away"], r["hg"], r["ag"]
        d = (hg == ag)
        self.st.add(r["ts"], h, a, hg, ag, te)
        self.hist[h].append((te, d)); self.hist[a].append((te, d))
        self.vhome[h].append((te, d)); self.vaway[a].append((te, d))
        self.tg[h].append((te, hg + ag)); self.tg[a].append((te, hg + ag))
        self.pair[frozenset((h.lower(), a.lower()))].append((te, d))

    # ---- показники команди ----
    def dsh10(self, t):
        hh = self.hist.get(t, [])
        if len(hh) < PROP_WIN:
            return None
        return sum(1 for _, dd in hh[-PROP_WIN:] if dd) / PROP_WIN

    def u25(self, t, now):
        uu = [x for x in self.tg.get(t, []) if x[0] < now][-U25_WIN:]
        if len(uu) < U25_WIN:
            return None
        return sum(1 for _, g in uu if g < 2.5) / len(uu)

    def venue(self, t, side, now):
        arr = self.vhome.get(t, []) if side == "H" else self.vaway.get(t, [])
        opp = self.vaway.get(t, []) if side == "H" else self.vhome.get(t, [])
        a1 = [x for x in arr if x[0] < now]; a2 = [x for x in opp if x[0] < now]
        if len(a1) < VEN_MIN or len(a2) < VEN_MIN:
            return None
        return (sum(1 for _, dd in a1 if dd) / len(a1),
                sum(1 for _, dd in a2 if dd) / len(a2))

    def h2h(self, h, a, now):
        pk = frozenset((h.lower(), a.lower()))
        h2 = [x for x in self.pair.get(pk, []) if now - H2H_Y <= x[0] < now]
        return len(h2), sum(1 for _, dd in h2 if dd)

    # ---- головний прогноз ----
    def predict(self, lid, h, a, now):
        """(деталі, refusal)"""
        rr = self.ligs.get(lid)
        base_lg, nb = league_rate(rr, now)
        if base_lg is None:
            return None, f"league_n={nb}"
        if base_lg <= LG_THR:
            b2, _ = league_rate(rr, now, LIFE2)
            if b2 is None or b2 <= LG_THR:
                return None, "lg<=30%"
        w = [x for x in rr if now - LIFE <= ts_to_epoch(x["ts"]) < now]
        nt = len({x["home"] for x in w} | {x["away"] for x in w})
        if len(w) < 5 * nt:              # 10 турів = 5 * к-ть команд
            return None, "rounds<%d" % TOURS
        ph, pa = self.dsh10(h), self.dsh10(a)
        if ph is None or pa is None:
            return None, "prop<10матчів"
        if ph < PROP_THR or pa < PROP_THR:
            return None, "dsh<20%"
        cm, oh = DrawModel.clusters(self.st, now)
        ch, ca = cm.get(h), cm.get(a)
        if ch is None or ca is None:
            return None, "cluster"
        gap = abs(oh[h] - oh[a])
        n_h2, d_h2 = self.h2h(h, a, now)
        uh, ua = self.u25(h, now), self.u25(a, now)
        vh, va = self.venue(h, "H", now), self.venue(a, "A", now)
        F = []
        if ch == ca:
            F.append("кластер_однаковий")
        elif min(ph, pa) >= 1.0 / 3:
            F.append("різні_але_обоє>=33%")
        if gap <= GAP_EQ:
            F.append("сила_рівна")
        if vh and vh[0] > vh[1]:
            F.append("дім_любить_нічії")
        if va and va[1] > va[0]:
            F.append("виїзд_любить_нічії")
        if uh and ua and uh > U25_THR and ua > U25_THR:
            F.append("обидва_ТМ2.5")
        if n_h2 >= H2H_N and d_h2 >= 1:
            F.append("h2h_є_нічия")
        p = base_lg + sum(BOOST.get(f, 0.0) for f in F)
        p = max(0.10, p)
        return dict(p=p, base_lg=base_lg, ph=ph, pa=pa, ch=ch, ca=ca, gap=gap,
                    n_h2h=n_h2, d_h2h=d_h2, u25h=uh, u25a=ua, factors=";".join(F)), None


# ---------------- бектест ----------------
def run_backtest():
    ligs = dm.load_all()
    ev, refus = [], defaultdict(int)
    for lid in sorted(ligs):
        rr = ligs[lid]
        e = SimpleEngine({lid: rr})          # H2H у межах ліги (як у вимірюванні)
        for r in rr:
            te = ts_to_epoch(r["ts"])
            d = (r["hg"] == r["ag"])
            res, ref = e.predict(lid, r["home"], r["away"], te)
            if res is None:
                refus[ref.split("(")[0]] += 1
            else:
                ev.append((res["p"], res["base_lg"], d))
            e.add(r, te)
    ll = sum(-d2 * math.log(max(p, 1e-6)) - (1 - d2) * math.log(max(1 - p, 1e-6))
             for p, _, d2 in ev) / len(ev)
    br = sum((p - d2) ** 2 for p, _, d2 in ev) / len(ev)
    llb = sum(-d2 * math.log(max(b, 1e-6)) - (1 - d2) * math.log(max(1 - b, 1e-6))
              for _, b, d2 in ev) / len(ev)
    pg = sum(d2 for _, _, d2 in ev) / len(ev)
    cal = defaultdict(lambda: [0, 0])
    for p, _, d2 in ev:
        cal[min(int(p * 10), 4)][0] += 1
        cal[min(int(p * 10), 4)][1] += d2
    top = sorted(ev, key=lambda x: -x[0])[:max(1, len(ev) // 10)]
    print(f"оцінених матчів: {len(ev)} | факт нічиїх: {pg*100:.1f}%")
    print(f"відмови: {dict(refus)}")
    print(f"logloss: проста {ll:.4f} | база ліги (той самий набір) {llb:.4f}")
    print(f"Brier:   проста {br:.4f}")
    print("калібрування:")
    for b in sorted(cal):
        nn, dd = cal[b]
        print(f"  p {b*10}-{b*10+10}%: {dd/nn*100:5.1f}%  (n={nn})")
    print(f"топ-10%: {sum(d2 for _,_,d2 in top)/len(top)*100:.1f}% (n={len(top)})")


# ---------------- прогноз на майбутнє ----------------
def run_predict(hours):
    from htft_scen import upcoming
    ligs = dm.load_all()
    ms = upcoming(hours)
    ti = team_index(ligs)
    engines = {}
    for lid, rr in ligs.items():
        e = SimpleEngine({lid: rr})
        for r in rr:
            e.add(r, ts_to_epoch(r["ts"]))
        engines[lid] = e
    rows = []
    for m in ms:
        both = ti.get(m["h"].lower(), set()) & ti.get(m["a"].lower(), set())
        lid = m["lid"] if m["lid"] in ligs else (both.pop() if both else None)
        if lid is None:
            rows.append({**m, "refusal": "no_table"})
            continue
        rr = ligs[lid]
        t = ts_to_epoch(rr[-1]["ts"]) + 3600
        res, ref = engines[lid].predict(lid, m["h"], m["a"], t)
        if res is None:
            rows.append({**m, "refusal": ref})
        else:
            rows.append({**m, **res, "refusal": None})
    pred = [r for r in rows if not r["refusal"]]
    pred.sort(key=lambda r: -r["p"])
    out = "data/fotmob/reports/draw_simple_%s.csv" % dt2.datetime.now().strftime("%Y%m%d_%H%M")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["mid", "kickoff_utc", "league", "home", "away", "p_simple", "base_lg",
                    "dsh_h", "dsh_a", "cluster_h", "cluster_a", "gap", "u25_h", "u25_a",
                    "n_h2h", "d_h2h", "factors", "refusal"])
        for r in rows:
            w.writerow([r["mid"], r.get("utc", ""), r.get("lg", ""), r["h"], r["a"],
                        f"{r['p']:.3f}" if not r["refusal"] else "",
                        f"{r['base_lg']:.3f}" if not r["refusal"] else "",
                        f"{r['ph']:.3f}" if not r["refusal"] else "",
                        f"{r['pa']:.3f}" if not r["refusal"] else "",
                        r.get("ch", ""), r.get("ca", ""),
                        f"{r['gap']:.2f}" if not r["refusal"] else "",
                        f"{r['u25h']:.2f}" if not r["refusal"] and r.get("u25h") is not None else "",
                        f"{r['u25a']:.2f}" if not r["refusal"] and r.get("u25a") is not None else "",
                        r.get("n_h2h", ""), r.get("d_h2h", ""),
                        r.get("factors", ""), r.get("refusal", "")])
    print(f"матчів у вікні: {len(rows)} | прогнозів: {len(pred)}")
    for r in pred[:15]:
        print(f"  {r.get('utc',''):16} {r.get('lg','')[:22]:22} {r['h'][:20]:20}-{r['a'][:20]:20}"
              f" p={r['p']*100:4.1f}%  лга={r['base_lg']*100:.0f}%  [{r['factors']}]")
    print(f"CSV: {out}")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "backtest":
        run_backtest()
    elif len(sys.argv) >= 2 and sys.argv[1] == "predict":
        if len(sys.argv) >= 3 and sys.argv[2].isdigit():
            hours = int(sys.argv[2])
        elif "--hours" in sys.argv:
            hours = int(sys.argv[sys.argv.index("--hours") + 1])
        else:
            hours = 12
        run_predict(hours)
    else:
        print("команди: backtest | predict --hours N")
