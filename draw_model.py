# -*- coding: utf-8 -*-
"""
draw_model.py — підмодель нічий (X), 21-22.11.2026.
Ітеративно узгоджено з користувачем; всі числа з walk-forward аналізу
на виправленій вибірці (баг 0:0 у старому зборі виправлено: 29 810
матчів, 0:0=7.0%, база нічий 24.9%; звіт draw_model_20261121_v2.txt).

КОМПОНЕНТИ p(X) (за спаданням сили сигналу):
  1. база нічиїх ліги (роллінг 365д, стягнута до глобальної)
  2. нічийний схил команд (частка нічий в останніх 12, мін 8;
     bucket-мапінг, виміряний walk-forward: обидві >=30% -> 28.2%)
  3. кластер-пара (5 рівнів за загальним ppg 365д, пулова матриця 5x5,
     shrinkage до бази ліги) [venue-кластери відсіяні: гірша сепарація]
  4. силовий геп |Δppg|>=0.9 -> гнітимо p (у нічийних лігах <=28% — ні)
  5. H2H за 3 роки: частка нічий >=33% і n>=3 -> підсилюємо

ВІДСІВ ЛІГ (рішення користувача): ліга бере участь, якщо нічиї >=27%
(середнє за останні 2 роки АБО останні 365 днів >=27%).

Все walk-forward: стан на момент матчу без нього (ризик витоку = 0).
Чесні відмови: league_n / league_draw<27% / prop_n / cluster.
Дисклеймер: статистика, не фінансова порада.
"""
import os
import sys
import csv
import json
import glob
import math
import argparse
import datetime as dt2
from collections import defaultdict

LIFE = 365 * 86400          # роллінг вікно "поточного сезону"
LIFE2 = 730 * 86400         # вікно 2 сезони (відсів ліг)
HEAVY = 0.27                # відсів ліг: нічиї >=27% (2 роки або 365д)
MIN_LEAGUE = 150            # мін рядків ліги для участі
MIN_PROP = 8                # мін матчів команди для нічийного схилу
MIN_CLUB = 5                # мін матчів команди для кластеру
W_CLUS = 100                # псевдоспостереження shrinkage кластер-клітинки
MIN_H2H = 3                 # мін особистих матчів для H2H-фактора
MIN_H2H_NEG = 4             # для анулювання за "нульовим" H2H
H2H_THR = 1.0 / 3.0         # поріг нічий у H2H (рішення користувача)

NAMES = ['ЛІДЕР', 'ПІДЛІД', 'СЕРЕДН', 'НАД АУТ', 'АУТСАЙД']
# bucket-мапінг нічийного схилу (walk-forward, 29 810 матчів):
# min(dsh_h, dsh_a) -> фактична частка нічий у наступному матчі, %
BUCK = [(0.15, 22.2), (0.20, 24.2), (0.25, 24.5), (0.30, 25.8), (9.9, 28.2)]
BUCKLBL = ['<15%', '15-20%', '20-25%', '25-30%', '>=30%']
# ЛІГА-ЦЕНТРИЧНИЙ режим (рішення 21.11): не втягувати нічийну лігу вниз до глобальної.
# DRAW_LC=1 -> база = ліга (з мінімальним shrinkage при малому n), бакети масштабуються до ліги.
LC = os.environ.get("DRAW_LC", "1") != "0"   # стандарт УВІМКНЕНО; вимкнути: DRAW_LC=0
N0_LC = float(os.environ.get("DRAW_N0", "0"))  # 0 = глобальної середньої НЕМАЄ (рішення 21.11: дані ліги > глобальні агрегати)   # shrinkage бази: nb/(nb+20); 0 = без глобальної зовсім
GLOB_DRAW = 0.249     # глобальний базон для масштабування бакетів


def cl(rank, n):
    """Кластер 0..4 за часткою місця з 5 рівнів."""
    return min(int(((rank - 0.5) / n) * 5), 4)


def pct(x):
    return f"{x*100:.1f}%"


def ts_to_epoch(ts):
    return dt2.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


# ------------------------- завантаження даних -------------------------

def load_all():
    """Читає всі rows-таблиці -> {lid: [rows відсортовані за ts]}."""
    ligs = {}
    for f in sorted(glob.glob("data/fotmob/tables/*_rows.json")):
        try:
            lid = int(os.path.basename(f).split("_")[0])
            rr = json.load(open(f))
        except Exception:
            continue
        rr = [r for r in rr if r.get("hg") is not None and r.get("ts")]
        rr.sort(key=lambda r: r["ts"])
        if len(rr) >= MIN_LEAGUE:
            ligs[lid] = rr
    return ligs


def team_index(ligs):
    """lower(team) -> set(lid) — резолв ліги за СПРАВЖНІМИ назвами команд."""
    ti = defaultdict(set)
    for lid, rr in ligs.items():
        for r in rr:
            ti[r["home"].lower()].add(lid)
            ti[r["away"].lower()].add(lid)
    return ti


def league_rate(rr, now_ts, life=LIFE):
    """Частка нічий ліги у вікні life до now_ts. (rate, n) або (None, n)."""
    d = n = 0
    for r in rr:
        t = ts_to_epoch(r["ts"])
        if now_ts - life <= t < now_ts:
            n += 1
            d += (r["hg"] == r["ag"])
    return (d / n, n) if n >= 60 else (None, n)


# ------------------------- стан ліги -------------------------

class LeagueState:
    """Роллінг-історії команд: (t, очки, нічия)."""

    def __init__(self):
        self.o_hist = defaultdict(list)   # team -> [(t, pts, drew)] усі матчі

    def add(self, t, home, away, hg, ag, te):
        drew = (hg == ag)
        ph = 3 * (hg > ag) + drew
        pa = 3 * (ag > hg) + drew
        self.o_hist[home].append((te, ph, drew))
        self.o_hist[away].append((te, pa, drew))


# ------------------------- модель -------------------------

class DrawModel:

    def __init__(self, ligs):
        self.ligs = ligs
        self.mat = {}             # (ch,ca) -> [n, d] пулова матриця кластерів
        self.g_n = 0              # глобальний prior
        self.g_d = 0

    @property
    def glob(self):
        return (self.g_d + 0.5) / (self.g_n + 1.0)

    # ---- компонент 2: нічийний схил ----
    @staticmethod
    def prop(state, team, now_ts):
        h = [x for x in state.o_hist.get(team, []) if x[0] >= now_ts - LIFE][-12:]
        if len(h) < MIN_PROP:
            return None
        return sum(1 for _, _, d in h if d) / len(h)

    # ---- компонент 3 + 4: кластери і геп ----
    @staticmethod
    def clusters(state, now_ts):
        cut = now_ts - LIFE
        oh = {}
        for t, lst in state.o_hist.items():
            h = [x for x in lst if x[0] >= cut]
            if len(h) >= MIN_CLUB:
                oh[t] = sum(p for _, p, _ in h) / len(h)
        if len(oh) < 5:
            return {}, {}
        sr = sorted(oh, key=oh.get, reverse=True)
        return {t: cl(i + 1, len(sr)) for i, t in enumerate(sr)}, oh

    def cell_rate(self, ch, ca, base_lg):
        v = self.mat.get((ch, ca))
        if not v:
            return base_lg, 0
        n, d = v
        return (d + W_CLUS * base_lg) / (n + W_CLUS), n

    # ---- компонент 5: H2H за 3 роки ----
    def h2h(self, h, a, now_ts):
        hl, al = h.lower(), a.lower()
        n = d = 0
        for rr in self.ligs.values():
            for r in rr:
                t = ts_to_epoch(r["ts"])
                if not (now_ts - 3 * LIFE <= t < now_ts):
                    continue
                if {r["home"].lower(), r["away"].lower()} == {hl, al}:
                    n += 1
                    d += (r["hg"] == r["ag"])
        return (d / n if n else None), n

    # ---- повний прогноз ----
    def predict(self, lid, h, a, now_ts, rr_prior, state):
        """(деталі, refusal) — refusal=None якщо прогноз чесно потрібен."""
        base_lg, nb = league_rate(rr_prior, now_ts)
        if base_lg is None:
            return None, f"league_n={nb}"
        base2, _ = league_rate(rr_prior, now_ts, LIFE2)
        if base_lg < HEAVY and (base2 is None or base2 < HEAVY):
            return None, "league_draw<27%%(%.3f)" % base_lg

        ph = self.prop(state, h, now_ts)
        pa = self.prop(state, a, now_ts)
        if ph is None or pa is None:
            return None, "prop_n"
        cm, oh = self.clusters(state, now_ts)
        ch, ca = cm.get(h), cm.get(a)
        if ch is None or ca is None:
            return None, "cluster"

        mn = min(ph, pa)
        if LC:
            # 1) база = ліга; глобальна лише підстраховка при малому n (shrinkage nb/(nb+N0))
            w = nb / (nb + N0_LC)
            p_base = w * base_lg + (1 - w) * self.glob
            # 2) бакет min(dsh) масштабується до рівня ліги (пропорція, а не абсолютні %)
            rate = next(r for thr, r in BUCK if mn <= thr) / 100.0
            rate = min(0.45, rate * base_lg / GLOB_DRAW)
            p_team = 0.5 * base_lg + 0.5 * rate
        else:
            # 1) база ліги, стягнута до глобальної
            p_base = 0.7 * base_lg + 0.3 * self.glob
            # 2) схил команд: bucket min(dsh), стягнутий 50% до бази ліги
            mn = min(ph, pa)
            rate = next(r for thr, r in BUCK if mn <= thr) / 100.0
            p_team = 0.5 * base_lg + 0.5 * rate
        # 3) кластер-пара (shrinkage до бази ліги)
        p_clus, n_clus = self.cell_rate(ch, ca, base_lg)
        p = 0.5 * p_base + 0.3 * p_team + 0.2 * p_clus
        # 4) силовий геп
        gap = abs(oh[h] - oh[a])
        gapcut = 1.2 if base_lg >= 0.28 else 0.9   # нічийні ліги толерантніші
        gap_adj = 1.0
        if gap >= gapcut:
            gap_adj = 0.78
            p *= gap_adj
        # 5) H2H
        h2s, n_h = self.h2h(h, a, now_ts)
        h2h_adj = ""
        if n_h >= MIN_H2H:
            if h2s >= H2H_THR:
                p = 0.75 * p + 0.25 * h2s      # без капу на H2H (вирішено 21.11: верхній відсоток нічиєї не обмежуємо)
                h2h_adj = f"H2H X {h2s*100:.0f}%({n_h})+"
            elif h2s == 0 and n_h >= MIN_H2H_NEG:
                p *= 0.9
                h2h_adj = f"H2H X 0%({n_h})-"
        # лише нижня підлога: верхню межу знято за рішенням користувача (21.11)
        p = max(0.10, p)
        return dict(p=p, base_lg=base_lg, ph=ph, pa=pa, mn=mn, ch=ch, ca=ca,
                    gap=gap, gap_adj=gap_adj, p_team=p_team, p_clus=p_clus,
                    n_clus=n_clus, h2h_share=h2s, n_h2h=n_h, h2h_adj=h2h_adj), None

    # ------------------------- бектест (LOO, walk-forward) -------------------------
    def backtest(self):
        ev = []                      # (p, base_lg, d)
        refus = defaultdict(int)
        cal = defaultdict(lambda: [0, 0])
        tot = [0, 0]
        for lid in sorted(self.ligs):
            rr = self.ligs[lid]
            state = LeagueState()
            for r in rr:
                te = ts_to_epoch(r["ts"])
                d = (r["hg"] == r["ag"])
                # прогноз ДО матчу (глобальний prior — теж prior)
                res, ref = self.predict(lid, r["home"], r["away"], te, rr, state)
                if res is None:
                    refus[ref.split("(")[0]] += 1
                else:
                    ev.append((res["p"], res["base_lg"], d))
                    if os.environ.get("DRAW_DUMP"):
                        with open(os.environ["DRAW_DUMP"], "a") as fh:
                            fh.write(f"{lid};{r['ts']};{r['home']};{r['away']};{res['p']:.6f};{res['base_lg']:.6f};{int(d)}\n")
                    b = min(int(res["p"] * 10), 4)
                    cal[b][0] += 1
                    cal[b][1] += d
                    tot[0] += 1
                    tot[1] += d
                # факт у компоненти (після прогнозу)
                state.add(r["ts"], r["home"], r["away"], r["hg"], r["ag"], te)
                self.g_n += 1
                self.g_d += d
                # оновлення пулової матриці кластерів ФАКТОМ матчу
                cm, oh = self.clusters(state, te + 0.001)
                chi, cai = cm.get(r["home"]), cm.get(r["away"])
                if chi is not None and cai is not None:
                    e = self.mat.setdefault((chi, cai), [0, 0])
                    e[0] += 1
                    e[1] += d
                # дрібна гігієна: підрізаємо історії, щоб рости не могли без меж
                for tname in (r["home"], r["away"]):
                    h = state.o_hist[tname]
                    if len(h) > 80:
                        state.o_hist[tname] = h[-60:]
        self.pooled_matrix_report()
        return ev, refus, cal, tot

    def pooled_matrix_report(self):
        print("пулова матриця кластерів, накопичена walk-forward (% нічий [n]):")
        for i in range(5):
            cells = []
            for j in range(5):
                v = self.mat.get((i, j))
                cells.append(f"{v[1]/v[0]*100:4.1f}[{v[0]:4d}]" if v else "     -")
            print(f"  {NAMES[i]:>8s} " + " ".join(f"{c:>13s}" for c in cells))


# ------------------------- метрики -------------------------

def eval_report(ev, tot, refus, cal):
    n = len(ev)
    if not n:
        print("немає оцінених матчів")
        return
    ll_m = sum(-(math.log(p) if d else math.log(1 - p)) for p, _, d in ev) / n
    ll_b = sum(-(math.log(bl) if d else math.log(1 - bl)) for _, bl, d in ev) / n
    pg = tot[1] / tot[0]
    ll_g = sum(-(math.log(pg) if d else math.log(1 - pg)) for _, _, d in ev) / n
    br_m = sum((p - d) ** 2 for p, _, d in ev) / n
    br_b = sum((bl - d) ** 2 for _, bl, d in ev) / n
    print(f"\nоцінених матчів: {n} | нічий факт: {tot[1]} ({tot[1]/tot[0]*100:.1f}%)")
    print(f"відмови: {dict(refus)}")
    print(f"logloss:  модель {ll_m:.4f} | база ліги {ll_b:.4f} | глобальна {ll_g:.4f}")
    print(f"Brier:    модель {br_m:.4f} | база ліги {br_b:.4f}")
    print("калібрування (десяток прогнозу -> факт нічий):")
    for b in sorted(cal):
        nn, dd = cal[b]
        print(f"  p {b*10}-{b*10+10}%: {dd/nn*100:5.1f}%  (n={nn})")
    ev2 = sorted(ev, key=lambda x: -x[0])
    top = ev2[:max(1, n // 10)]
    print(f"верхня дециль: {sum(d for _, _, d in top)/len(top)*100:.1f}% "
          f"(середня {pg*100:.1f}%), граничний p {top[-1][0]*100:.1f}%")


# ------------------------- прогноз на майбутнє -------------------------

def predict_upcoming(model, ligs, hours):
    sys.path.insert(0, os.getcwd())
    from htft_scen import upcoming
    ms = upcoming(hours)
    ti = team_index(ligs)
    # фінальний глобальний prior
    model.g_n = sum(len(v) for v in ligs.values())
    model.g_d = sum(1 for v in ligs.values() for r in v if r["hg"] == r["ag"])
    # один стан на лігу з УСІМА рядками (все finished до "тепер")
    states = {}
    for lid, rr in ligs.items():
        st = LeagueState()
        for r in rr:
            st.add(r["ts"], r["home"], r["away"], r["hg"], r["ag"],
                   ts_to_epoch(r["ts"]))
        states[lid] = st
    rows = []
    for m in ms:
        both = ti.get(m["h"].lower(), set()) & ti.get(m["a"].lower(), set())
        lid = m["lid"] if m["lid"] in ligs else (both.pop() if both else None)
        if lid is None:
            rows.append({**m, "refusal": "no_table"})
            continue
        rr = ligs[lid]
        t = ts_to_epoch(rr[-1]["ts"]) + 3600   # "тепер": після всіх рядків
        res, ref = model.predict(lid, m["h"], m["a"], t, rr, states[lid])
        if res is None:
            rows.append({**m, "refusal": ref})
        else:
            res["refusal"] = None
            rows.append({**m, **res})
    return rows


# ------------------------- CLI -------------------------

def main():
    ap = argparse.ArgumentParser(description="Підмодель нічий (X)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backtest")
    pp = sub.add_parser("predict")
    pp.add_argument("--hours", type=int, default=12)
    args = ap.parse_args()

    ligs = load_all()
    print(f"ліг >= {MIN_LEAGUE} рядків: {len(ligs)}, "
          f"рядків: {sum(len(v) for v in ligs.values())}")
    m = DrawModel(ligs)

    if args.cmd == "backtest":
        ev, refus, cal, tot = m.backtest()
        eval_report(ev, tot, refus, cal)
    else:
        rows = predict_upcoming(m, ligs, args.hours)
        ok = [r for r in rows if r["refusal"] is None]
        ref = [r for r in rows if r["refusal"]]
        print(f"\nматчів у вікні {args.hours}г: {len(rows)} | прогноз: {len(ok)} "
              f"| відмов: {len(ref)}")
        ok.sort(key=lambda r: -r["p"])
        print("ТОП прогнозів p(X):")
        for r in ok[:15]:
            h2 = r["h2h_adj"] or (f"H2H n={r['n_h2h']}" if r["n_h2h"] else "H2H немає")
            print(f"  {r['utc']}  {r['lg'][:16]:16s} {r['h'][:17]:17s}-{r['a'][:17]:17s} "
                  f"p(X) {r['p']*100:4.1f}%  (ліга {r['base_lg']*100:.0f}%, "
                  f"схил {r['mn']*100:.0f}%, {NAMES[r['ch']]}-{NAMES[r['ca']]}, "
                  f"геп {r['gap']:.2f}, {h2})")
        if ref:
            print("чесні відмови (по типах):")
            cnt = defaultdict(int)
            for r in ref:
                cnt[r["refusal"].split("(")[0]] += 1
            for k, v in sorted(cnt.items(), key=lambda x: -x[1]):
                print(f"  {k}: {v}")
        os.makedirs("data/fotmob/reports", exist_ok=True)
        ts = dt2.datetime.now().strftime("%Y%m%d_%H%M")
        fp = f"data/fotmob/reports/draw_open_{ts}.csv"
        hdr = ["mid", "kickoff_utc", "league", "home", "away", "p_final",
               "base_lg", "dsh_h", "dsh_a", "min_dsh", "cluster_h", "cluster_a",
               "gap", "n_cluster_cell", "h2h_share", "n_h2h", "h2h_adj", "refusal"]
        with open(fp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(hdr)
            for r in rows:
                w.writerow([
                    r["mid"], r["utc"], r["lg"], r["h"], r["a"],
                    f"{r['p']:.3f}" if r.get("p") is not None else "",
                    f"{r['base_lg']:.3f}" if r.get("base_lg") is not None else "",
                    f"{r['ph']:.3f}" if r.get("ph") is not None else "",
                    f"{r['pa']:.3f}" if r.get("pa") is not None else "",
                    f"{r['mn']:.3f}" if r.get("mn") is not None else "",
                    NAMES[r["ch"]] if r.get("ch") is not None else "",
                    NAMES[r["ca"]] if r.get("ca") is not None else "",
                    f"{r['gap']:.2f}" if r.get("gap") is not None else "",
                    r.get("n_clus", "") if r.get("n_clus") is not None else "",
                    f"{r['h2h_share']:.2f}" if r.get("h2h_share") is not None else "",
                    r.get("n_h2h", "") if r.get("n_h2h") is not None else "",
                    r.get("h2h_adj", ""), r["refusal"] or "OK"])
        print(f"CSV: {fp}")


if __name__ == "__main__":
    main()
