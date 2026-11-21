# -*- coding: utf-8 -*-
"""
corner_model.py — ПІДМОДЕЛЬ №3: кутові, умовна (state-dependent), v1 (21.11.2026)

Чому окрема підмодель (рішення користувача):
  Кутові — НЕ стаціонарна статистика, а функція сценарію матчу:
  хто веде/наздоганяє, хто забиває перший, насколько швидко сильніша
  команда відіграється. Ефект стану рахунку ~+1 кут/тайм — більший за
  більшість venue-патернів (empirика: 17 571 матч таблиць + 2258 матчів md-кешу,
  reports/corners_gamestate_20261121.txt).

Дані-опора (17 571 матч, кутові за весь матч, умовно по стану на перерву):
  дом відставав у ПТ (наздоганяв):  дом 5.65 vs гість 4.22  → дім дуель 58%
  нічноия у ПТ:                     дом 5.33 vs гість 4.43  → дім дуель 53%
  дом вів у ПТ (фаворит-лідер):     дом 4.92 vs гість 4.68  → дім дуель 48%

Модель v1 (чесно: евристика з каліброваними шiftами, не регресія):
  1) статична частина: λ_кут по майданчику (команда×ліга×норми) — як у сканера;
  2) сценарна частина: стан на перерві з 1Т-голів (Пуассон на gf1/ga1);
  3) умовні λ = статичні λ × мультиплікатор стану (відкалібровані на 17.5k);
  4) дуель: P(win/tie/lose) по незалежних Пуассонах на умовних λ,
     з попередженням про систематичний зсув "фаворит-лідер" (дуель 48%!).

CLI:
  python3 corner_model.py backtest --leagues 268,270   # walk-forward статичної частини
  python3 corner_model.py model --leagues all --hours 12  # прогноз по майбутніх матчах
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scout_fotmob import (load_rows, league_norms, team_venue_rows, team_tbl,
                          collect_upcoming, catalog_map, mean, sd)
import scout_fotmob as S

P_TBL = S.P_TBL
P_REP = S.P_REP

# мультиплікатори кутових по стану на перерві (17 571 матч, повний матч):
# ключ: ПТ-стан → (mult кор домашніх, mult кор гостей)
STATE_MULT = {
    "A": (1.14, 0.95),   # дом відставав: наздоганяє
    "D": (1.07, 1.00),   # ничия: рівна боротьба
    "H": (0.99, 1.05),   # дом вів: гасить гру, гість дотискує
}
# дуель дом (%) по стану (для сценарного попередження)
STATE_DUEL_H = {"A": 0.58, "D": 0.53, "H": 0.48}
# частка 1Т у голах (норма ліг); для P(стан) масштабуємо λ голів
GOALS_1H_SHARE = 0.44

MIN_TEAM_MATCHES = 8

# Емпіричне калібрування дуелі (walk-forward, PL/CHA/L1/SerieB/BUL, 957 матчів).
# Пуассон при великій λ-перевазі систематично перегрітий: кутові пер-дисперсні
# і залежать від скрипту (перший гол, відіграш, парковка функції результату)
EMPIRICAL_CAL = [(1.5, 0.52), (2.0, 0.61), (2.5, 0.68), (3.0, 0.75)]


def calibrate_duel(lh, la):
    """Факт. P(фаворит виграє дуель) по бакетах λ-переваги; повертає (p, ratio)."""
    if min(lh, la) <= 0:
        return 0.5, 99.0
    r = max(lh, la) / min(lh, la)
    p = 0.52
    for lim, val in EMPIRICAL_CAL:
        if r >= lim:
            p = val
    return p, r


def h2h_deep(lid, cc, home, away, seasons_back=2, days_back=1150):
    """Глибокий H2H по парі самостійно: поточний сезон + 2 попередні, кутові з md.
    Це рутинна механічна робота агента (рішення 21.11): навіть 3 реальні матчі
    цінніші за віртуальні гіпотези. Повертає список рядків, новіші перші."""
    try:
        pages = [S.league_history(lid, cc)]
        sel = (pages[0].get("details", {}) or {}).get("selectedSeason", "")
        pv = S._prev_season_labels(sel)
        if seasons_back >= 2 and pv:
            pv2 = S._prev_season_labels(pv[0])[0]
            jp = S._fetch_league_page(lid, cc, pv2)
            if (jp.get("details", {}) or {}).get("selectedSeason", "") != sel:
                pages.append(jp)
    except Exception:
        pages = []
    cut = datetime.now(timezone.utc) - timedelta(days=days_back)
    matched = {}
    for j in pages:
        for m in S._played_from_history(j):
            if m["ts"] < cut:
                continue
            if {m["home"], m["away"]} == {home, away}:
                matched[m["id"]] = m
    out = []
    for mid, m in sorted(matched.items(), key=lambda kv: -kv[1]["ts"].timestamp()):
        try:
            md = S.fetch_md(str(mid))
            ex = S.md_extract(md) if md else None
        except Exception:
            ex = None
        if ex and ex.get("corh") is not None:
            out.append({**m, "corh": ex["corh"], "cora": ex["cora"]})
    return out  # конференции проєкту: без даних — чесна відмова


def pois_pois(l, k):
    return pow(l, k) * math.exp(-l) / math.factorial(k)


def state_probs(lh1, la1, maxg=6):
    """P(стан на перерві) з 1Т Пуассон.
    lh1/la1 — очікувані 1Т-голи домашніх/гостей."""
    ph = [pois_pois(lh1, k) for k in range(maxg + 1)]
    pa = [pois_pois(la1, k) for k in range(maxg + 1)]
    pH = pD = pA = 0.0
    for i in range(maxg + 1):
        for j in range(maxg + 1):
            p = ph[i] * pa[j]
            if i > j:
                pH += p
            elif i == j:
                pD += p
            else:
                pA += p
    return {"H": pH, "D": pD, "A": pA}


def poisson_duel(lh, la, maxc=18):
    """P(дом виграє дуель кутових) / нічия / програш по Пуассонах."""
    ph = [pois_pois(lh, k) for k in range(maxc + 1)]
    pa = [pois_pois(la, k) for k in range(maxc + 1)]
    w = t = l = 0.0
    for i in range(maxc + 1):
        for j in range(maxc + 1):
            p = ph[i] * pa[j]
            if i > j:
                w += p
            elif i == j:
                t += p
            else:
                l += p
    return w, t, l


def corner_expect(ths, tas, norms):
    """Статичні λ кутових: сила подачі × слабкість пропуску суперника, нормовано лігою."""
    ch_n = norms["h"]["cor_f"]["mean"]
    ca_n = norms["a"]["cor_f"]["mean"]
    if not ch_n or not ca_n:
        return None
    if ths is None or tas is None:
        return None
    if ths.get("cor_f_m") is None or tas.get("cor_f_m") is None \
            or ths.get("cor_a_m") is None or tas.get("cor_a_m") is None:
        return None
    lh = ths["cor_f_m"] * (tas["cor_a_m"] / ca_n)
    la = tas["cor_f_m"] * (ths["cor_a_m"] / ch_n)
    return {"l_home": lh, "l_away": la}


def goal_1h_expect(ths, tas):
    """Очікувані 1Т-голи: середнє (свої 1Т + чужі 1Т пропущені суперником)/2."""
    if ths is None or tas is None:
        return None
    if ths.get("gf1_m") is None or ths.get("ga1_m") is None \
            or tas.get("gf1_m") is None or tas.get("ga1_m") is None:
        return None
    lh = 0.5 * (S.mean(ths["gf1"]) + S.mean(tas["ga1"]))
    la = 0.5 * (S.mean(tas["gf1"]) + S.mean(ths["ga1"]))
    return lh, la


# ---------------------------------------------------------------- тиск-проксі (v1.5)
# Ідея користувача 21.11: кутові приходять з фінальних дій (кроси, удари, дотики до шф),
# а не з перекатів (володіння 49.5% = монета). Калібрування: 16 304 md-матчів,
# валідація: reports/pressure_indicators_20261121.txt
CROSS_MARGINS = [(10, "10+", 0.88), (6, "6–9", 0.69), (3, "3–5", 0.56)]


def pressure_side(rows, team, venue):
    """Клубний профіль тиску на своєму майданчику: кроси/удари/дотики/володіння/фланг-індекс."""
    sel = team_venue_rows(rows, team, venue)
    if not sel:
        return None
    hf, ha = ("croh", "croa") if venue == "home" else ("croa", "croh")
    shf, sha = ("shh", "sha") if venue == "home" else ("sha", "shh")
    tbf, tba = ("tobh", "toba") if venue == "home" else ("toba", "tobh")
    pf, pa = ("possh", "possa") if venue == "home" else ("possa", "possh")
    cro = [r[hf] for r in sel if isinstance(r.get(hf), (int, float))]
    sh = [r[shf] for r in sel if isinstance(r.get(shf), (int, float))]
    tob = [r[tbf] for r in sel if isinstance(r.get(tbf), (int, float))]
    poss = [r[pf] for r in sel if isinstance(r.get(pf), (int, float))]
    n = min(len(cro), len(poss)) if poss else len(cro)
    d = {"n": n, "cro": mean(cro), "sh": mean(sh), "tob": mean(tob), "poss": mean(poss)}
    if d["cro"] is not None and d["poss"]:
        d["flank"] = d["cro"] / d["poss"]
    else:
        d["flank"] = None
    return d


def pressure_norm(rows):
    """Лігові норми тиску (дім/гість) для контексту."""
    def side(fld):
        v = [r[fld] for r in rows if isinstance(r.get(fld), (int, float))]
        return mean(v)
    crh, cra = side("croh"), side("croa")
    ph, pa = side("possh"), side("possa")
    return {"h": {"cro": crh, "poss": ph, "flank": (crh / ph if crh is not None and ph else None)},
            "a": {"cro": cra, "poss": pa, "flank": (cra / pa if cra is not None and pa else None)}}


def pressure_line(pref, pside, pnorm, w):
    """Один рядок профілю тиску по стороні."""
    if not pside or pside.get("n", 0) == 0:
        return
    nc = pnorm["h"] if pref == "дім" else pnorm["a"]
    def fmt(v, nd=1):
        return ("%.1f" % v) if isinstance(v, (int, float)) else "?"
    s = f"    {pref} ({pside['n']}): кроси {fmt(pside['cro'])} (ліга {fmt(nc['cro'])})"
    if pside.get("sh") is not None:
        s += f" | удари {fmt(pside['sh'])}"
    if pside.get("tob") is not None:
        s += f" | дотики-шф {fmt(pside['tob'])}"
    if pside.get("flank") is not None and nc.get("flank"):
        s += f" | фланг-інд {pside['flank']:.3f} ({nc['flank']:.3f})"
    w(s)


def pressure_duel_block(ph, pa, pnorm, w):
    """Порівняння тиску пари + класифікація крос-маржі з чесними порогами."""
    if not ph or not pa or ph.get("n", 0) < MIN_TEAM_MATCHES or pa.get("n", 0) < MIN_TEAM_MATCHES:
        w("  ТИСК-ПРОКСІ: чесна відмова — немає нових полів (n<8; рядки ліги старої схеми — потрібна перебудова таблиць)")
        return
    m = ph["cro"] - pa["cro"]
    _sd = "дім" if m > 0 else "гість"
    if abs(m) < 3:
        w(f"  ТИСК: крос-маржа {m:+.1f} — НЕ СИГНАЛ (маржа 1–2 = шум, точність 48%, ~урок Кілмарнока)")
    else:
        lab, acc = next(((lb, ac) for lim, lb, ac in CROSS_MARGINS if abs(m) >= lim), (None, None))
        w(f"  ТИСК: історична крос-маржа {_sd} {m:+.1f} → зона {lab} → орієнтир duel ~{acc*100:.0f}%"
          "  (внутріматчеві бенчмарки 16 304 матчів, не точна ймовірність)")
    # тай-брейкер при шумі: удари (61%) / дотики (59%); володіння = монета
    if abs(m) < 3:
        for fld, nam, acc in (("sh", "удари", 0.61), ("tob", "дотики-шф", 0.59)):
            if ph.get(fld) is None or pa.get(fld) is None:
                continue
            dm = ph[fld] - pa[fld]
            if abs(dm) >= 2:
                w(f"  ТИСК тай-брейк: {_sd if dm > 0 else 'гість'} + по {nam} ({ph[fld]:.1f} vs {pa[fld]:.1f}"
                  f", істор. точність ~{acc*100:.0f}%) — кандидат, не сигнал")
            break
    # фланг-індекс: підсилювач/послаблювач
    fh, fa = ph.get("flank"), pa.get("flank")
    if fh is not None and fa is not None:
        if abs(fh - fa) >= 0.02:
            s2 = "дім" if fh > fa else "гість"
            w(f"  ФЛАНГИ: {s2} √ (фланг-інд {max(fh,fa):.3f} vs {min(fh,fa):.3f}) — фланкова команада конвертує тиск частіше (75.5% vs 64.6%)")
        else:
            w("  ФЛАНГИ: ≈рівні — тиск без флангової переваги, сигналу тиску слабший")


def predict_match(rows, norms, home, away):
    """Повний прогноз кутових по матчу. Чесна відмова при недобрі даних."""
    th = team_tbl(team_venue_rows(rows, home, "home"), "home")
    ta = team_tbl(team_venue_rows(rows, away, "away"), "away")
    if not th or not ta:
        return None
    if th["n"] < MIN_TEAM_MATCHES or ta["n"] < MIN_TEAM_MATCHES:
        return {"refuse": f"{home} n={th['n']}, {away} n={ta['n']} (мін. {MIN_TEAM_MATCHES})"}
    ce = corner_expect(th, ta, norms)
    if not ce:
        return {"refuse": "немає кутових у даних"}
    g1 = goal_1h_expect(th, ta)
    if not g1:
        sp = {"H": 1 / 3, "D": 1 / 3, "A": 1 / 3}
    else:
        sp = state_probs(g1[0], g1[1])
    # gf1/ga1 — це вже 1Т-голи за тайм, окремого масштабування не треба
    # умовні λ: усереднюємо мультиплікатори по P(стан)
    lh_acc = la_acc = 0.0
    duel_acc = 0.0
    for stt, pr in sp.items():
        mh, ma = STATE_MULT[stt]
        lh_acc += pr * ce["l_home"] * mh
        la_acc += pr * ce["l_away"] * ma
        duel_acc += pr * STATE_DUEL_H[stt]
    w, t, l = poisson_duel(lh_acc, la_acc)
    # статична (без стану) для порівняння
    w0, t0, l0 = poisson_duel(ce["l_home"], ce["l_away"])
    return {
        "home": home, "away": away,
        "n": (th["n"], ta["n"]),
        "l_static": (ce["l_home"], ce["l_away"]),
        "state_p": sp,
        "l_cond": (lh_acc, la_acc),
        "duel_cond": (w, t, l),
        "duel_static": (w0, t0, l0),
        "duel_state_tbl": duel_acc,
        "exp_total_cond": lh_acc + la_acc,
    }


# ---------------------------------------------------------------- backtest
def cmd_backtest(a):
    """Walk-forward статичної частини + перевірка правила 'фаворит-лідер'.
    1 рядок = 1 матч; дані лише ДО матчу."""
    cat = catalog_map()
    for s in a.leagues.split(","):
        lid = int(s)
        nm, cc, hid = S._lg_meta(lid, cat)
        try:
            rows = load_rows(hid, cc, a.days, 12, log=lambda *_: None)
        except Exception as e:
            print(f"ЛІГА {lid} {nm}: ПОМИЛКА {e}", flush=True)
            continue
        rows.sort(key=lambda r: r["ts"])
        # біжучі агрегати по командах (окремо дім/гість)
        agg = {}
        corr_n = {"H": 0, "D": 0, "A": 0}
        duel_h = {"H": [], "D": [], "A": []}
        n_pred = n_hit = 0
        n_fav_lead = n_fav_lead_duel = 0
        for r in rows:
            h, aw = r["home"], r["away"]
            th, ta = agg.get(("h", h)), agg.get(("a", aw))
            ch, ca = r.get("corh"), r.get("cora")
            hg1, ag1 = r.get("hg1"), r.get("ag1")
            # прогноз до матчу
            if ch is None or ca is None:
                _update(agg, r)
                continue
            th, ta = agg.get(("h", h)), agg.get(("a", aw))
            if th and ta and th["n"] >= MIN_TEAM_MATCHES and ta["n"] >= MIN_TEAM_MATCHES:
                lh = th["cor_f_sum"] / th["n"]
                la = ta["cor_f_sum"] / ta["n"]
                # фаворит-лідер: дом сильніший (більше голів дома) та веде у ПТ
                if hg1 is not None and ag1 is not None and hg1 > ag1:
                    n_fav_lead += 1
                    if ch > ca:
                        n_fav_lead_duel += 1
                if lh > la:
                    n_pred += 1
                    if ch > ca:
                        n_hit += 1
            _update(agg, r)
        # дуель по стану
        for r in rows:
            hg1, ag1 = r.get("hg1"), r.get("ag1")
            ch, ca = r.get("corh"), r.get("cora")
            if None in (hg1, ag1, ch, ca):
                continue
            stt = "H" if hg1 > ag1 else ("A" if ag1 > hg1 else "D")
            corr_n[stt] += 1
            duel_h[stt].append(1 if ch > ca else 0)
        print(f"\n=== ЛІГА {lid} {nm}: {len(rows)} матчів ===")
        print(f"  статичний вибір дом-дуелі: {n_hit}/{n_pred} = {100*n_hit/max(1,n_pred):.1f}%")
        for stt, lbl in (("H", "дом вів у ПТ"), ("D", "нічия у ПТ"), ("A", "дом відставав")):
            if duel_h[stt]:
                print(f"  дім-дуель | {lbl}: {100*mean(duel_h[stt]):.0f}% (n={corr_n[stt]})")
        print(f"  ПРАВИЛО-КОНТРОЛЬ: при веденні дому в ПТ дом виграв дуель "
              f"{n_fav_lead_duel}/{n_fav_lead} = {100*n_fav_lead_duel/max(1,n_fav_lead):.0f}% "
              "(якщо < 50% — ставки на 'фаворит за кутовими' мінусові)")


def _update(agg, r):
    for side, tm, cf, ca in (("h", r["home"], r.get("corh"), r.get("cora")),
                             ("a", r["away"], r.get("cora"), r.get("corh"))):
        t = agg.setdefault((side, tm), {"n": 0, "cor_f_sum": 0.0, "cor_a_sum": 0.0})
        t["n"] += 1
        if cf is not None:
            t["cor_f_sum"] += cf
        if ca is not None:
            t["cor_a_sum"] += ca


# ---------------------------------------------------------------- прогноз
def cmd_model(a):
    ids = None if a.leagues == "all" else [int(s) for s in a.leagues.split(",")]
    up = collect_upcoming(a.hours, ids)
    print(f"Знайдено {len(up)} матчів у вікні {a.hours}г", flush=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    out = os.path.join(P_REP, f"corners_{ts}.txt")
    cat = catalog_map()
    cache = {}
    with open(out, "w") as f:
        def w(s=""):
            f.write(str(s) + "\n")
            print(s, flush=True)
        for u in up:
            lid = u["lg_pid"]
            if lid not in cache:
                nm, cc = cat.get(lid, (u["lg_name"], u["cc"]))
                try:
                    rows = load_rows(lid, cc, a.days, 12, log=lambda *_: None)
                    cache[lid] = (rows, league_norms(rows))
                except Exception as e:
                    w(f"=== ЛІГА {lid}: ПОМИЛКА {e} ===")
                    cache[lid] = None
                    continue
            if cache[lid] is None:
                continue
            rows, norms = cache[lid]
            res = predict_match(rows, norms, u["home"], u["away"])
            w(f"=== {u['lg_name']} ({u['cc']}) | {u['ts'].astimezone().strftime('%d.%m %H:%M')} | "
              f"{u['home']} - {u['away']} ===")
            if not res or res.get("refuse"):
                w(f"  [ВІДМОВА] {res.get('refuse') if res else 'немає даних'}")
                w("")
                continue
            lh0, la0 = res["l_static"]
            pc, rr = calibrate_duel(lh0, la0)
            _side = "дом" if lh0 >= la0 else "гість"
            lh, la = res["l_cond"]
            w0, t0, l0 = res["duel_static"]
            w1, t1, l1 = res["duel_cond"]
            if min(lh0, la0) < 0.5:
                w(f"  КАЛІБР: λ одного з боків < 0.5 — поза зоною калібрування (мало таких матчів); рахуй екстремальний кейс вручну")
            else:
                w(f"  КАЛІБР (965 матчів): фаворит ({_side}) реально виграє дуель ~{pc*100:.0f}% при λ-перевазі {rr:.1f}x — Пуассон при екстримі НЕ читати буквально")
            sp = res["state_p"]
            w(f"  статичні λ: {lh0:.1f}-{la0:.1f} (n={res['n'][0]}/{res['n'][1]})")
            w(f"  P(стан ПТ): дом-лідер {sp['H']*100:.0f}% | нічия {sp['D']*100:.0f}% | гість-лідер {sp['A']*100:.0f}%")
            w(f"  УМОВНІ λ (стан-калібровані): {lh:.1f}-{la:.1f} | очік. тотал {lh+la:.1f}")
            w(f"  ДУЕЛЬ (ум.): дом {w1*100:.0f}% / нічия {t1*100:.0f}% / гість {l1*100:.0f}%")
            # H2H по кутових: матчі пари у вікні (урок 21.11: кейс Alianza-Cajamarca, Spartak-Cherno)
            _h_, _a_ = res["home"], res["away"]
            # глибокий H2H: рядки з вікна + 2 попередні сезони (механіка агента)
            deep = []
            try:
                deep = h2h_deep(lid, cc, _h_, _a_)
            except Exception:
                deep = []
            merged = {}
            for r in rows:
                if ((r["home"] == _h_ and r["away"] == _a_) or (r["home"] == _a_ and r["away"] == _h_))                         and r.get("corh") is not None and r.get("cora") is not None:
                    merged[r["id"]] = r
            for d in deep:
                merged.setdefault(d["id"], d)
            pair = sorted(merged.values(), key=lambda r: r["ts"])[-8:]
            if pair:
                def _h(r): return (r["corh"], r["cora"]) if r["home"] == _h_ else (r["cora"], r["corh"])
                cells = [f"{str(r['ts'])[:10]} {'Д' if r['home'] == _h_ else 'Г'} {hh}:{aa}"
                         for r, (hh, aa) in zip(pair, map(_h, pair))]
                hw = sum(1 for (hh, aa) in map(_h, pair) if hh > aa)
                hw2 = sum(1 for (hh, aa) in map(_h, pair) if hh - aa >= 2)
                hw2a = sum(1 for (hh, aa) in map(_h, pair) if aa - hh >= 2)
                w(f"  H2H кутові ({len(pair)} матчів): " + " | ".join(cells)
                  + f" | дужі перемоги (≥2 кут/різниця): дом {hw2}, гість {hw2a}"
                  + "  (різниця в 1 кутовий = шум, див. урок Кілмарнок)")
                if (w1 >= l1 and hw == 0) or (l1 > w1 and hw == len(pair)):
                    w("  > ⚠ H2H СУПЕРЕЧИТЬ: прогнозований переможець дуелі НЕ виграв жодного H2H — сигнал знецінено, звір руками")
                elif max(w1, l1) >= 0.90:
                    w("  > ⓘ 90%+ дуель — екстрим на малому n: реальний діапазон ±8 п.п.; дуель ≠ фора")
            # тиск-проксі v1.5: кроси/удари/дотики/фланги по клубах (теза користувача 21.11)
            pn = league_pressure_norms(rows)
            ph = pressure_side(rows, _h_, "home")
            pa_ = pressure_side(rows, _a_, "away")
            pressure_line("дім", ph, pn, w)
            pressure_line("гість", pa_, pn, w)
            pressure_duel_block(ph, pa_, pn, w)
            dd = w1 - w0
            if abs(dd) >= 0.05:
                d_ = "НА КОРИСТЬ дом-дуелі" if dd > 0 else "НА КОРИСТЬ гостя-дуелі"
                w(f"  > ЗСУВ ВІД СЦЕНАРІЮ: {dd*100:+.0f} п.п. {d_}")
            if sp["H"] >= 0.45 and w0 > 0.55:
                w("  > ⚠ НЕБЕЗПЕКА: дом — імовірний лідер, а лідер у ПТ виграє кутову дуель лише ~48% "
                  "(ставка на фаворита за кутовими має систематичний мінус)")
            w("")
    print(f"\nЗВІТ: {out}", flush=True)


_PNCACHE = {}


def league_pressure_norms(rows):
    """Норми тиску ліги з кешем по id-рядків (щоб не перераховувати щоразу)."""
    key = id(rows)
    if key not in _PNCACHE:
        _PNCACHE[key] = pressure_norm(rows)
    return _PNCACHE[key]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest")
    b.add_argument("--leagues", required=True)
    b.add_argument("--days", type=int, default=S.SEASON_DAYS)
    m = sub.add_parser("model")
    m.add_argument("--leagues", default="all")
    m.add_argument("--hours", type=int, default=12)
    m.add_argument("--days", type=int, default=S.SEASON_DAYS)
    a = ap.parse_args()
    if a.cmd == "backtest":
        cmd_backtest(a)
    else:
        cmd_model(a)


if __name__ == "__main__":
    main()
