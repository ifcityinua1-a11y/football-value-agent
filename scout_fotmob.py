#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scout_fotmob.py — Фаза 8: статистичний скаут матчів на базі FotMob (безкоштовний signed API).
Повна перезбірка 20.11.2026 після втрати пісочниці (попередня версія ~1790 рядків загинула).

Команди:
  catalog                  — каталог національних ліг (cups, RUS/BLR/IRN — out) -> leagues_index.json
  scan    --hours 24 [--leagues all|1,2..] [--days 460] [--md-max 300]
                           — матчі у вікні + двотабличні звіти, патерни Δz/Welch, H2H
  tables  --leagues 1,2.. [--days 460] [--md-max 300]
                           — таблиці: історія матчів + matchDetails (кутові/ЖК/фоли/удари)
  elo     --leagues 1,2.. [--days 460]
                           — Elo-рейтинг команд з історії ліги
  odds-model --leagues ... --hours 24 [--days 460]
                           — fair-кефи = 1/ймовірність (Poisson+DC та Elo, фінал = середнє)
  odds-compare --file path — кефи юзера (Хазяїн - Гість; к1; кX; к2): де-маржа, edge, VALUE, лог CSV

Принципи: чесні відмови замість вигаданих даних; n<8 на команду-площадку = відмова;
усі повідомлення українською.
"""
import argparse, base64, csv, hashlib, json, os, sys, threading, time, unicodedata
import concurrent.futures as _fut
import urllib.request, urllib.error
from datetime import datetime, timezone, timedelta

BASE = "https://www.fotmob.com"
ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data", "fotmob")
P_DAY = os.path.join(D, "_dates")
P_MD = os.path.join(D, "md")
P_LG = os.path.join(D, "leagues")
P_TBL = os.path.join(D, "tables")
P_REP = os.path.join(D, "reports")
P_BKM = os.path.join(D, "bookmaker")
for _p in (D, P_DAY, P_MD, P_LG, P_TBL, P_REP, P_BKM):
    os.makedirs(_p, exist_ok=True)

SEASON_DAYS = 460
MIN_TEAM_MATCHES = 8
WORKERS = 6
PAUSE = 0.10
EDGE_MIN = 0.05        # VALUE-флаг від +5%
DISAGREE = 0.12        # розбіжність моделей > 12 п.п.
DC_RHO = -0.13
HA_ELO = 50.0
MAX_GOALS_P = 10
KYIV = timezone(timedelta(hours=2))

CUP_KEYWORDS = ["cup", "copa", "coppa", "coupe", "kupa", "pokal", "puchar", "pohar",
                "superkupa", "supercopa", "supercoppa", "supercup", "super cup",
                "trofee", "trofeo", "trophy", "trophee", "trofeu", "shield",
                "qualification", "playoff", "play-offs", "friendly", "club friendly",
                "taca de portugal", "taça de portugal", "finals", "championship round"]
CUP_IDS = {949116}     # Australian Championship — кубкова структура
CARDS_HYP = False  # ЖК-гіпотези вимкнено: шум, психологія, рефері — непрогнозоване (рішення 21.11.2026)
BLOCK_CC = {"RUS", "BLR", "IRN"}


def is_cup(name, lid=None):
    n = (name or "").lower()
    return any(k in n for k in CUP_KEYWORDS) or (lid in CUP_IDS)


def _name_norm(s):
    """Нормалізація назви (NFD, без діакритики, літери+цифри, нижній регістр)."""
    if not s:
        return ""
    s = unicodedata.normalize("NFD", str(s))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return "".join(c.lower() for c in s if c.isalnum())

# ---------------------------------------------------------------- HTTP/сигнатура


def xmas():
    b = base64.b64encode(json.dumps({"body": "", "code": int(time.time() * 1000), "foo": 4},
                                    separators=(",", ":")).encode()).decode()
    return b + ";" + hashlib.md5((b + "Three Lions").encode()).hexdigest().upper()


def _headers():
    return {
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
        "x-mas": xmas(),
        "origin": BASE,
        "referer": BASE + "/",
        "accept": "application/json",
    }


def api_get(url, tries=3):
    """GET з підписом x-mas; 404 одразу назовні."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=_headers())
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 404:
                raise
            time.sleep(0.7 * (i + 1))
        except Exception as e:
            last = e
            time.sleep(0.7 * (i + 1))
    raise last


def _jload(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _jsave(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)

# --------------------------------------------------------------------- день матчів


def fetch_day(date_s):
    p = os.path.join(P_DAY, date_s + ".json")
    if os.path.exists(p):
        recent = date_s >= (datetime.now(timezone.utc).date() - timedelta(days=3)).strftime("%Y%m%d")
        fresh = time.time() - os.path.getmtime(p) < 3600
        if not recent or fresh:
            j = _jload(p)
            if j:
                return j
    j = api_get(f"{BASE}/api/data/matches?date={date_s}")
    _jsave(p, j)
    return j


def collect_upcoming(hours=24, league_ids=None):
    """Матчі з [now, now+hours] по лігах каталогу (або по вказаних id)."""
    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=hours)
    allow = set(league_ids) if league_ids else None
    cat = load_catalog()
    cat_names = {(l["ccode"], _name_norm(l["name"])) for l in cat}
    out, seen = [], set()
    day0 = now.date()
    for off in range(hours // 24 + 2):
        dj = fetch_day((day0 + timedelta(days=off)).strftime("%Y%m%d"))
        for lg in dj.get("leagues", []):
            name, cc, lid = lg.get("name"), lg.get("ccode"), lg.get("id")
            if cc in BLOCK_CC or is_cup(name, lid):
                continue
            pid = lg.get("primaryId") or lid
            # day-кеш інколи видає тимчасові id (100000xxxx) — фільтр і по id, і по primaryId
            if allow is not None and lid not in allow and pid not in allow:
                continue
            if allow is None and cat and (cc, _name_norm(name)) not in cat_names:
                continue
            for m in lg.get("matches", []):
                st = m.get("status", {})
                try:
                    mid = int(m["id"])
                except Exception:
                    continue
                if st.get("cancelled") or mid in seen:
                    continue
                try:
                    t = datetime.fromisoformat(st["utcTime"].replace("Z", "+00:00"))
                except Exception:
                    continue
                if not (now <= t <= end):
                    continue
                seen.add(mid)
                out.append({"id": mid, "lg_id": lid, "lg_pid": lg.get("primaryId") or lid,
                            "lg_name": name, "cc": cc,
                            "ts": t, "home": m["home"]["name"], "away": m["away"]["name"],
                            "finished": bool(st.get("finished"))})
    out.sort(key=lambda x: x["ts"])
    return out

# ----------------------------------------------------------------------- каталог


def load_catalog():
    return _jload(os.path.join(D, "leagues_index.json")) or []


def catalog_map():
    return {l["id"]: (l["name"], l["ccode"]) for l in load_catalog()}


def _lg_meta(lid, cat):
    """(name, ccode, hist_id) для ліги: day-кеш має пріоритет (там primaryId)."""
    for djf in sorted(os.listdir(P_DAY), reverse=True):
        dj = _jload(os.path.join(P_DAY, djf)) or {}
        for lg in dj.get("leagues", []):
            if lg.get("id") == lid:
                return lg.get("name"), lg.get("ccode"), lg.get("primaryId") or lid
    nm, cc = cat.get(lid, ("?", "?"))
    return nm, cc, lid


def cmd_catalog(_a):
    j = api_get(f"{BASE}/api/data/allLeagues?ccode3=UKR&tz=Europe/Kyiv")
    rows, skipped = [], 0
    for c in j.get("countries", []):
        cc, cname = c.get("ccode"), c.get("name")
        if cc in BLOCK_CC:
            skipped += len(c.get("leagues", []))
            continue
        for lg in c.get("leagues", []):
            if is_cup(lg.get("name"), lg.get("id")):
                skipped += 1
                continue
            rows.append({"id": lg["id"], "name": lg["name"], "ccode": cc, "country": cname})
    leagues, idx = [], set()
    for r in rows:
        k = (r["ccode"], _name_norm(r["name"]))
        if k in idx:
            continue
        idx.add(k)
        leagues.append(r)
    _jsave(os.path.join(D, "leagues_index.json"), leagues)
    by_cc = {}
    for r in leagues:
        by_cc[r["ccode"]] = by_cc.get(r["ccode"], 0) + 1
    top = sorted(by_cc.items(), key=lambda kv: -kv[1])[:12]
    print(f"КАТАЛОГ: {len(leagues)} ліг -> leagues_index.json")
    print(f"Відкинуто: {skipped} (кубки/плей-оф + RUS/BLR/IRN)")
    print("Топ-країн:", ", ".join(f"{c}={n}" for c, n in top))

# ---------------------------------------------------------- історія ліги та md


def _fetch_league_page(lid, ccode, season=None):
    sq = "&season=" + urllib.parse.quote(str(season)) if season else ""
    q = f"id={lid}&ccode={ccode}&tz=Europe/Kyiv" if ccode else f"id={lid}&tz=Europe/Kyiv"
    last = Exception("нема даних ліги")
    for base_q in (q, f"id={lid}&tz=Europe/Kyiv"):
        try:
            jj = api_get(f"{BASE}/api/data/leagues?{base_q}{sq}")
            if jj and isinstance(jj, dict) and jj.get("fixtures") is not None:
                return jj
            last = Exception(f"порожня відповідь leagues?id={lid}")
        except Exception as e:
            last = e
        time.sleep(0.3)
    raise last


def _prev_season_labels(sel):
    """Мітки попереднього сезону.
    '2026/2027' -> ['2025/2026', '2026'];
    '2026' -> ['2025'];
    '2026/2027 - Apertura' -> ['2025/2026 - Apertura'];
    '2026 - Clausura' -> ['2026 - Apertura', '2025 - Clausura']."""
    sel = (sel or "").strip()
    base, suffix = sel, ""
    if " - " in sel:
        base, suffix = sel.split(" - ", 1)
        suffix = " - " + suffix
    sfx = suffix.strip().lower().lstrip("-").strip()
    out = []
    if "/" in base:
        try:
            y = int(base.split("/")[0])
            out.append(f"{y-1}/{y}{suffix}")
            if not suffix:
                out.append(f"{y-1}")
                out.append(f"{y}")
        except Exception:
            pass
    else:
        try:
            y = int(base)
            if sfx in ("clausura", "closing", "finalizacion"):
                out.append(f"{y} - Apertura")
                out.append(f"{y-1} - {suffix.strip()}")
            else:
                out.append(f"{y-1}{suffix}")
                out.append(f"{y-1}")
        except Exception:
            pass
    return [x for x in out if x]


def league_history(lid, ccode):
    """Історія ліги: поточний + попередній сезон (окно 460 дн). Кеш 24 год."""
    p = os.path.join(P_LG, f"{lid}.json")
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < 86400:
        j = _jload(p)
        if j:
            return j
    j = _fetch_league_page(lid, ccode)
    sel = (j.get("details", {}) or {}).get("selectedSeason", "")
    extra = []
    for sv in _prev_season_labels(sel):
        try:
            jp = _fetch_league_page(lid, ccode, sv)
            # Ендпоінт може проігнорувати невідому мітку сезону і повернути поточний —
            # така сторінка не є попереднім сезоном, беремо наступну мітку
            if (jp.get("details", {}) or {}).get("selectedSeason", "") == sel:
                continue
            extra.append(jp.get("fixtures", {}).get("allMatches", []) or [])
            break
        except Exception:
            pass
    if extra:
        seen_ids = {m.get("id") for m in j["fixtures"]["allMatches"]}
        for m in extra[0]:
            if m.get("id") not in seen_ids:
                j["fixtures"]["allMatches"].append(m)
                seen_ids.add(m.get("id"))
    _jsave(p, j)
    return j


def _played_from_history(j):
    out = []
    for m in j.get("fixtures", {}).get("allMatches", []):
        st = m.get("status", {})
        if not st.get("finished") or st.get("cancelled") or st.get("awarded"):
            continue
        # перервані/скасовані/відкладені: FotMob позначає їх finished з 0:0 — пастка
        rk = ((st.get("reason") or {}).get("longKey") or "")
        if any(k in rk for k in ("aborted", "cancel", "postpon", "suspend")):
            continue
        ss = str(st.get("scoreStr", "")).split("-")
        if len(ss) != 2:
            continue
        try:
            hg, ag = int(ss[0].strip()), int(ss[1].strip())
            ts = datetime.fromisoformat(st["utcTime"].replace("Z", "+00:00"))
        except Exception:
            continue
        out.append({"id": int(m["id"]), "ts": ts, "home": m["home"]["name"],
                    "away": m["away"]["name"], "hg": hg, "ag": ag})
    out.sort(key=lambda x: x["ts"])
    return out


_MD_LOCK = threading.Lock()


def _md_finished(j):
    """Перевірка: матч завершено? надійні прапорці: header.status.finished або general.finished."""
    if not j:
        return False
    f1 = ((j.get("header", {}) or {}).get("status", {}) or {}).get("finished")
    f2 = (j.get("general", {}) or {}).get("finished")
    return f1 is True or f2 is True


def fetch_md(mid):
    p = os.path.join(P_MD, f"{mid}.json")
    if os.path.exists(p):
        j = _jload(p)
        # захист від отруєного кешу: у кеші незавершений матч — перечитуємо
        # (раніше кешували не-розпочаті матчі з фейковим 0:0 — це брудні факти)
        if j and _md_finished(j):
            return j
    j = api_get(f"{BASE}/api/data/matchDetails?matchId={mid}")
    with _MD_LOCK:
        time.sleep(PAUSE)
    # КЕШУЄМО ЛИШЕ ЗАВЕРШЕНІ матчі: незавершений наступного разу перечитається
    if _md_finished(j):
        _jsave(p, j)
    return j


def md_extract(j):
    """Статистика з matchDetails: голи 1Т/2Т, кутові, ЖК, фоли, удари. None — якщо нема."""
    try:
        teams = j["header"]["teams"]
        hg, ag = teams[0].get("score"), teams[1].get("score")
        if hg is None or ag is None:
            return None
        per = (j.get("content", {}).get("stats", {}) or {}).get("Periods", {}) or {}

        def find(period, key):
            res = []

            def walk(o):
                if isinstance(o, dict):
                    if o.get("key") == key and isinstance(o.get("stats"), list) and len(o["stats"]) == 2:
                        res.append(o["stats"])
                    for v in o.values():
                        walk(v)
                elif isinstance(o, list):
                    for v in o:
                        walk(v)
            walk(per.get(period, []))
            return res[0] if res else None

        ev = (j.get("content", {}).get("matchFacts", {}).get("events", {}) or {}).get("events", []) or []
        hg1 = sum(1 for e in ev if e.get("type") == "Goal" and not e.get("isPenaltyShootoutEvent")
                  and e.get("isHome") and isinstance(e.get("time"), (int, float)) and e["time"] <= 45)
        ag1 = sum(1 for e in ev if e.get("type") == "Goal" and not e.get("isPenaltyShootoutEvent")
                  and not e.get("isHome") and isinstance(e.get("time"), (int, float)) and e["time"] <= 45)
        r = {"hg": hg, "ag": ag, "hg1": hg1, "ag1": ag1, "hg2": hg - hg1, "ag2": ag - ag1}
        if not per:
            return r  # ліга без детальної стати (напр., Уругвай) — тільки голи/тайми
        for key, nm in (("corners", "cor"), ("yellow_cards", "yel"), ("fouls", "foul"),
                        ("total_shots", "sh"), ("ShotsOnTarget", "sot")):
            v = find("All", key)
            if v and v[0] is not None and v[1] is not None:
                r[nm + "h"], r[nm + "a"] = int(v[0]), int(v[1])

        # проксі тиску (додано 21.11 за пропозицією користувача):
        # кроси (uspіх/усього), володіння, паси (усього + пів супротивника),
        # блоковані удари — прямий постачальник кутових, дотики до штрафної, виноси
        def find_block(key):
            res = []

            def walk2(o):
                if isinstance(o, dict):
                    if o.get("key") == key and isinstance(o.get("rawStats"), list) and len(o["rawStats"]) == 2:
                        res.append(o["rawStats"])
                    for v in o.values():
                        walk2(v)
                elif isinstance(o, list):
                    for v in o:
                        walk2(v)
            walk2(per.get("All", []) or [])
            # деякі ключі (passes, shots...) мають 2 блоки: перший — заголовок [null,null],
            # другий — з реальними числами. Беремо перший БЛОК З ЧИСЛАМИ, а не перший взагалі.
            for b in res:
                if not (isinstance(b, list) and len(b) == 2 and isinstance(b[0], dict) and isinstance(b[1], dict)):
                    continue
                if (isinstance(b[0].get("value"), (int, float)) and isinstance(b[1].get("value"), (int, float))):
                    return b
                if (isinstance(b[0].get("total"), (int, float)) and isinstance(b[1].get("total"), (int, float))):
                    return b
            return None

        def extract(raw, want_value=True, want_total=False):
            if not isinstance(raw, list) or len(raw) != 2 or not isinstance(raw[0], dict):
                return None
            if want_total:
                tv = raw[0].get("total")
                return tv if isinstance(tv, (int, float)) else None
            v = raw[0].get("value") if want_value else raw[0].get("total")
            return v if isinstance(v, (int, float)) else None

        for key, nm in (("BallPossesion", "poss"), ("passes", "pas"),
                        ("opposition_half_passes", "pasopp"), ("blocked_shots", "blk"),
                        ("touches_opp_box", "tob"), ("clearances", "clr")):
            b = find_block(key)
            if b is not None and isinstance(b[0], dict) and isinstance(b[1], dict):
                v0, v1 = b[0].get("value"), b[1].get("value")
                if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                    r[nm + "h"], r[nm + "a"] = int(v0), int(v1)
        bc = find_block("accurate_crosses")   # uspіх/усього → беремо УСЬОГО (total)
        if bc is not None and isinstance(bc[0], dict) and isinstance(bc[1], dict):
            t0, t1 = bc[0].get("total"), bc[1].get("total")
            if isinstance(t0, (int, float)) and isinstance(t1, (int, float)):
                r["croh"], r["croa"] = int(t0), int(t1)
        return r
    except Exception:
        return None

# ---------------------------------------------------------------------- таблиці


def build_rows(lid, ccode, days, md_max, log):
    """Рядки-матчі: fixtures (голи) + matchDetails (кутові/ЖК/фоли/удари) у вікні days."""
    j = league_history(lid, ccode)
    played = _played_from_history(j)
    cut = datetime.now(timezone.utc) - timedelta(days=days)
    in_win = [m for m in played if m["ts"] >= cut]
    need = [m["id"] for m in in_win if not os.path.exists(os.path.join(P_MD, f"{m['id']}.json"))]
    if need:
        tail = need[-md_max:]
        log(f"  md качаємо: {len(tail)} з {len(need)} відсутніх")
        with _fut.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = {ex.submit(fetch_md, mid): mid for mid in tail}
            done = 0
            for f in _fut.as_completed(futs):
                done += 1
                if done % 25 == 0:
                    log(f"    md {done}/{len(tail)}")
                try:
                    f.result()
                except Exception:
                    pass
    rows, cnt_md = [], 0
    for m in in_win:
        r = dict(m)
        md = _jload(os.path.join(P_MD, f"{m['id']}.json"))
        if md:
            # md знає правду: незавершений/перерваний матч не потрапляє в рядки
            if not _md_finished(md):
                continue
            rk = ((((md.get("header") or {}).get("status") or {}) .get("reason") or {}).get("longKey")) or ""
            if any(k in rk for k in ("aborted", "cancel", "postpon", "suspend")):
                continue
        ex = md_extract(md) if md else None
        if ex:
            r.update(ex)
            cnt_md += 1
        rows.append(r)
    log(f"  рядків: {len(rows)} (зі статами md: {cnt_md})")
    return rows


def load_rows(lid, ccode, days, md_max, log=print):
    """Кеш рядків таблиці (TTL 6 год); ts -> datetime."""
    p = os.path.join(P_TBL, f"{lid}_rows.json")
    raw = _jload(p)
    if raw is not None and time.time() - os.path.getmtime(p) < 21600:
        out = []
        for x in raw:
            try:
                x["ts"] = datetime.fromisoformat(x["ts"])
            except Exception:
                pass
            out.append(x)
        return out
    rows = build_rows(lid, ccode, days, md_max, log)
    for x in rows:
        x["_iso"] = x["ts"].isoformat()
    _jsave(p, [{"id": r["id"], "ts": r["ts"].isoformat(), "home": r["home"], "away": r["away"],
                "hg": r.get("hg"), "ag": r.get("ag"),
                **{k: r.get(k) for k in ("hg1", "ag1", "hg2", "ag2", "corh", "cora", "yelh", "yela",
                                          "foulh", "foula", "shh", "sha", "soth", "sota",
                                          "possh", "possa", "pash", "pasa", "pasopph", "pasoppa",
                                          "croh", "croa", "blkh", "blka", "tobh", "toba",
                                          "clrh", "clra")}} for r in rows])
    return rows


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5


def welch(a, b):
    va, vb = sd(a), sd(b)
    na, nb = len([x for x in a if x is not None]), len([x for x in b if x is not None])
    if not va or not vb or na < 2 or nb < 2:
        return None
    se = (va ** 2 / na + vb ** 2 / nb) ** 0.5
    if se == 0:
        return None
    return (mean(a) - mean(b)) / se


def fmt(v, d=2):
    return "—" if v is None else f"{v:.{d}f}"


def league_norms(rows):
    """Норми ліги по площадках (per-match пул усіх команд)."""
    norms = {}
    for sf in ("h", "a"):
        nms = {k: [] for k in ("gf", "ga", "gf1", "gf2", "cor_f", "yel_f", "foul_f", "sh_f",
                               "sot_f", "tot_g", "tot_cor")}
        for r in rows:
            hs = sf == "h"
            for k, src in (("gf", "hg" if hs else "ag"), ("ga", "ag" if hs else "hg"),
                           ("gf1", "hg1" if hs else "ag1"), ("gf2", "hg2" if hs else "ag2"),
                           ("cor_f", "cor" + sf), ("yel_f", "yel" + sf), ("foul_f", "foul" + sf),
                           ("sh_f", "sh" + sf), ("sot_f", "sot" + sf)):
                if r.get(src) is not None:
                    nms[k].append(r[src])
            if r.get("hg") is not None and r.get("ag") is not None:
                nms["tot_g"].append(r["hg"] + r["ag"])
            if r.get("corh") is not None and r.get("cora") is not None:
                nms["tot_cor"].append(r["corh"] + r["cora"])
        norms[sf] = {k: {"mean": mean(v), "sd": sd(v), "n": len(v)} for k, v in nms.items()}
    return norms


def team_venue_rows(rows, team, venue):
    out = []
    for r in rows:
        if venue == "home" and r["home"] == team:
            out.append(r)
        elif venue == "away" and r["away"] == team:
            out.append(r)
    return out


def team_tbl(sel_rows, venue):
    """Агрегати команди на площадці (n, середні, W-D-L, очки)."""
    n = len(sel_rows)
    if n == 0:
        return None
    hs = venue == "home"
    sfx = "h" if hs else "a"
    inv = "a" if hs else "h"
    t = {"n": n}
    for k, src in (("gf1", "hg1" if hs else "ag1"), ("ga1", "ag1" if hs else "hg1"),
                   ("gf2", "hg2" if hs else "ag2"), ("ga2", "ag2" if hs else "hg2"),
                   ("gf", "hg" if hs else "ag"), ("ga", "ag" if hs else "hg")):
        t[k] = [r[src] for r in sel_rows if r.get(src) is not None]
    for k in ("cor", "yel", "foul", "sh", "sot"):
        t[k + "_f"] = [r[k + sfx] for r in sel_rows if r.get(k + sfx) is not None]
        t[k + "_a"] = [r[k + inv] for r in sel_rows if r.get(k + inv) is not None]
    if not t["gf1"] and t["gf"]:
        t["gf1"] = list(t["gf"]); t["ga1"] = list(t["ga"])
    if not t["gf2"] and t["gf"]:
        t["gf2"] = [0] * len(t["gf"]); t["ga2"] = [0] * len(t["ga"])
    played = [(g1, g2) for g1, g2 in zip(t["gf"], t["ga"]) if g1 is not None and g2 is not None]
    t["pts"] = sum(3 if g1 > g2 else (1 if g1 == g2 else 0) for g1, g2 in played)
    t["pts_pg"] = t["pts"] / len(played) if played else 0.0
    t["w"] = sum(1 for g1, g2 in played if g1 > g2)
    t["d"] = sum(1 for g1, g2 in played if g1 == g2)
    t["l"] = sum(1 for g1, g2 in played if g1 < g2)
    for k in ("gf1", "ga1", "gf2", "ga2", "gf", "ga", "cor_f", "cor_a",
              "yel_f", "yel_a", "foul_f", "sh_f", "sot_f"):
        t[k + "_m"] = mean(t[k])
    return t


def cmd_tables(a):
    cat = catalog_map()
    for s in a.leagues.split(","):
        lid = int(s)
        nm, cc, hid = _lg_meta(lid, cat)
        print(f"ЛІГА {lid} {nm} ({cc}, hist_id={hid})", flush=True)
        try:
            rows = load_rows(hid, cc, a.days, a.md_max)
        except Exception as e:
            print(f"  ПОМИЛКА {e}", flush=True)
            continue
        nmd = sum(1 for r in rows if r.get("corh") is not None)
        print(f"  ГОТОВО: {len(rows)} матчів ({nmd} зі статами), вікно {a.days} дн.", flush=True)


def cmd_elo(a):
    cat = catalog_map()
    for s in a.leagues.split(","):
        lid = int(s)
        nm, cc, hid = _lg_meta(lid, cat)
        j = None
        for c2 in (({cc, ""}) if cc != "?" else {""}):
            try:
                j = league_history(hid, c2)
                break
            except Exception:
                pass
        if j is None:
            print(f"ЛІГА {lid}: нема історії -> пропускаю", flush=True)
            continue
        played = [m for m in _played_from_history(j)
                  if m["ts"] >= datetime.now(timezone.utc) - timedelta(days=a.days)]
        rating = {n: 1500.0 for m in played for n in (m["home"], m["away"])}
        for m in played:
            rh, ra = rating[m["home"]], rating[m["away"]]
            eh = 1.0 / (1.0 + 10 ** (-((rh + HA_ELO - ra) / 400.0)))
            sc = 1.0 if m["hg"] > m["ag"] else (0.0 if m["hg"] < m["ag"] else 0.5)
            delta = 20.0 * (sc - eh)
            rating[m["home"]] = rh + delta
            rating[m["away"]] = ra - delta
        _jsave(os.path.join(P_TBL, f"{lid}_elo.json"), rating)
        top = sorted(rating.items(), key=lambda kv: -kv[1])[:5]
        print(f"ЛІГА {lid} {nm}: {len(played)} матчів; топ-5: " +
              ", ".join(f"{n} {v:.0f}" for n, v in top), flush=True)

# -------------------------------------------------------------------------- скан


def pair_line(name, a, b):
    m1, m2 = mean(a), mean(b)
    if m1 is None or m2 is None:
        return f"    {name:<22} нема даних"
    z = welch(a, b)
    zs = f"z={z:+.2f}" if z is not None else "z=—"
    return f"    {name:<22} {m1:.2f} vs {m2:.2f}   Δ={m1-m2:+.2f}  {zs}"


def scan_match(u, rows, norms, elo):
    L, hyp = [], []
    hn, an = u["home"], u["away"]
    th = team_tbl(team_venue_rows(rows, hn, "home"), "home")
    ta = team_tbl(team_venue_rows(rows, an, "away"), "away")
    L.append(f"=== {u['lg_name']} ({u['cc']}) | {u['ts'].astimezone(KYIV).strftime('%d.%m %H:%M')} Київ | {hn} - {an} ===")
    if not th or not ta or th["n"] < MIN_TEAM_MATCHES or ta["n"] < MIN_TEAM_MATCHES:
        L.append(f"  [ВІДМОВА] замало матчів на площадці: {hn} n={th['n'] if th else 0}, "
                 f"{an} n={ta['n'] if ta else 0} (мін. {MIN_TEAM_MATCHES})")
        return L, []
    L.append(f"  {hn} (дома, n={th['n']}): форма {th['w']}-{th['d']}-{th['l']} ({th['pts']} оч., "
             f"{th['pts_pg']:.2f}/м) | голи {fmt(th['gf_m'])}-{fmt(th['ga_m'])} | 1Т {fmt(th['gf1_m'])}-{fmt(th['ga1_m'])} "
             f"| 2Т {fmt(th['gf2_m'])}-{fmt(th['ga2_m'])} | кут {fmt(th['cor_f_m'],1)}-{fmt(th['cor_a_m'],1)} "
             f"| ЖК {fmt(th['yel_f_m'],1)}" + ("" if th["foul_f_m"] is None else f" | фоли {fmt(th['foul_f_m'],1)}"))
    L.append(f"  {an} (гості, n={ta['n']}): форма {ta['w']}-{ta['d']}-{ta['l']} ({ta['pts']} оч., "
             f"{ta['pts_pg']:.2f}/м) | голи {fmt(ta['gf_m'])}-{fmt(ta['ga_m'])} | 1Т {fmt(ta['gf1_m'])}-{fmt(ta['ga1_m'])} "
             f"| 2Т {fmt(ta['gf2_m'])}-{fmt(ta['ga2_m'])} | кут {fmt(ta['cor_f_m'],1)}-{fmt(ta['cor_a_m'],1)} "
             f"| ЖК {fmt(ta['yel_f_m'],1)}" + ("" if ta["foul_f_m"] is None else f" | фоли {fmt(ta['foul_f_m'],1)}"))
    nh, na = norms["h"], norms["a"]
    L.append(f"  Норми ліги: голи {fmt(nh['gf']['mean'])}-{fmt(na['gf']['mean'])} "
             f"| 1Т {fmt(nh['gf1']['mean'])}/{fmt(na['gf1']['mean'])} | 2Т {fmt(nh['gf2']['mean'])}/{fmt(na['gf2']['mean'])} "
             f"| кут {fmt(nh['cor_f']['mean'],1)}/{fmt(na['cor_f']['mean'],1)} | ЖК {fmt(nh['yel_f']['mean'],1)}/{fmt(na['yel_f']['mean'],1)}")
    pairs = [("Кутові за", th["cor_f"], ta["cor_f"]),
             ("Кутові проти", th["cor_a"], ta["cor_a"]),
             ("Жовті за", th["yel_f"], ta["yel_f"]),
             ("Гол 1Т", th["gf1"], ta["gf1"]),
             ("Гол 2Т", th["gf2"], ta["gf2"]),
             ("Удари", th["sh_f"], ta["sh_f"]),
             ("Удари в ціль", th["sot_f"], ta["sot_f"])]
    if th["foul_f"] and ta["foul_f"]:
        pairs.append(("Фоли", th["foul_f"], ta["foul_f"]))
    L.append("  ПАРИ (наш-дома vs гість-гості):")
    for nm_, va, vb in pairs:
        if len(va) >= 4 and len(vb) >= 4:
            L.append(pair_line(nm_, va, vb))
    if th["cor_f"] and ta["cor_f"] and nh["tot_cor"]["sd"]:
        tot = mean(th["cor_f"]) + mean(ta["cor_f"])
        zt = (tot - nh["tot_cor"]["mean"]) / nh["tot_cor"]["sd"]
        line = f"    Кутові тотал: очік. {tot:.1f} vs норма {nh['tot_cor']['mean']:.1f} (z={zt:+.2f})"
        if abs(zt) >= 1.5:
            hyp.append(f"КУТОВІ ТОТАЛ {tot:.1f} проти норми {nh['tot_cor']['mean']:.1f} (z={zt:+.2f})")
            L.append(line + " [ПАТЕРН]")
        else:
            L.append(line)
    if th["cor_f"] and ta["cor_a"]:
        zd = welch(th["cor_f"], ta["cor_a"])
        if zd is not None and abs(zd) >= 1.5:
            d_ = "домінація господаря" if zd > 0 else "асиметрія проти господаря (гісти подають менше, ніж суперники господаря зазвичай беруть — confound розкладу, звір H2H!)"
            hyp.append(f"КУТОВІ ({d_}): {hn} подає {mean(th['cor_f']):.1f}, суперники {an} у гостях беруть {mean(ta['cor_a']):.1f} (z={zd:+.2f})")
            L.append(f"  ГІПОТЕЗА кутові {hn}: z={zd:+.2f} [{'ПАТЕРН' if zd > 0 else 'СУМНІВНО — confound розкладу'}]")
    if ta["cor_f"] and th["cor_a"]:
        za = welch(ta["cor_f"], th["cor_a"])
        if za is not None and abs(za) >= 1.5:
            d_ = "домінація гостя" if za > 0 else "асиметрія проти гостя (гість подає МЕНШЕ, ніж суперники господаря зазвичай беруть — confound розкладу, звір H2H!)"
            hyp.append(f"КУТОВІ ({d_}): {an} подає {mean(ta['cor_f']):.1f}, суперники {hn} вдома беруть {mean(th['cor_a']):.1f} (z={za:+.2f})")
            L.append(f"  ГІПОТЕЗА кутові {an}: z={za:+.2f} [{'ПАТЕРН' if za > 0 else 'СУМНІВНО — confound розкладу'}]")
    if th["yel_f"] and ta["yel_f"] and CARDS_HYP:
        zd = welch(th["yel_f"], ta["yel_f"])
        if zd is not None and abs(zd) >= 1.5:
            hyp.append(f"ЖК: {hn} {mean(th['yel_f']):.2f}/м vs {an} {mean(ta['yel_f']):.2f}/м (z={zd:+.2f})")
            L.append(f"  ГІПОТЕЗА ЖК-порівняння: z={zd:+.2f} [ПАТЕРН]")
    if th["yel_f"] and ta["yel_a"] and CARDS_HYP:
        zd = welch(th["yel_f"], ta["yel_a"])
        if zd is not None and abs(zd) >= 1.5:
            hyp.append(f"ЖК-домінація: {hn} {mean(th['yel_f']):.2f}, {an} отримує {mean(ta['yel_a']):.2f} (z={zd:+.2f})")
            L.append(f"  ГІПОТЕЗА ЖК {hn} тисне: z={zd:+.2f} [ПАТЕРН]")
    if ta["yel_f"] and th["yel_a"] and CARDS_HYP:
        za = welch(ta["yel_f"], th["yel_a"])
        if za is not None and abs(za) >= 1.5:
            hyp.append(f"ЖК-домінація (гість): {an} {mean(ta['yel_f']):.2f}, {hn} отримує {mean(th['yel_a']):.2f} (z={za:+.2f})")
            L.append(f"  ГІПОТЕЗА ЖК {an} тисне: z={za:+.2f} [ПАТЕРН]")
    for key, nm_, nnorm, side in (("gf1", "1Т ГОЛИ (дома)", nh, th), ("gf2", "2Т ГОЛИ (дома)", nh, th)):
        if side[key] and nnorm[key]["sd"]:
            z = (side[key + "_m"] - nnorm[key]["mean"]) / nnorm[key]["sd"]
            if abs(z) >= 1.5:
                hyp.append(f"{nm_}: {hn} {side[key + '_m']:.2f} (норма {nnorm[key]['mean']:.2f}, z={z:+.2f})")
                L.append(f"  ГІПОТЕЗА {nm_}: z={z:+.2f} [ПАТЕРН]")
    for key, nm_, nnorm, side in (("gf1", "1Т ГОЛИ (гості)", na, ta), ("gf2", "2Т ГОЛИ (гості)", na, ta)):
        if side[key] and nnorm[key]["sd"]:
            z = (side[key + "_m"] - nnorm[key]["mean"]) / nnorm[key]["sd"]
            if abs(z) >= 1.5:
                hyp.append(f"{nm_}: {an} {side[key + '_m']:.2f} (норма {nnorm[key]['mean']:.2f}, z={z:+.2f})")
                L.append(f"  ГІПОТЕЗА {nm_}: z={z:+.2f} [ПАТЕРН]")
    if hyp:
        L.append("  ГІПОТЕЗИ (|z|>=1.5, n>=8 на площадку):")
        for h in hyp:
            L.append("    * " + h)
    h2h = [r for r in rows if {r["home"], r["away"]} == {hn, an}][:6]
    if h2h:
        L.append(f"  H2H (останні {len(h2h)} у вікні):")
        for r in h2h:
            L.append(f"    {r['ts'].astimezone(KYIV).strftime('%d.%m.%y')} {r['home']} {r['hg']}:{r['ag']} {r['away']}")
    else:
        L.append("  H2H: нема зустрічей у вікні (1 сезон)")
    if elo:
        rh2, ra2 = elo.get(_name_norm(hn)), elo.get(_name_norm(an))
        if rh2 and ra2:
            dE = (rh2 + HA_ELO) - ra2
            L.append(f"  Elo: {hn} {rh2:.0f} - {an} {ra2:.0f} (Δ={dE:+.0f} -> перевага {'хазяїна' if dE > 0 else 'гостя'})")
    return L, hyp


def cmd_scan(a):
    ids = None if a.leagues == "all" else [int(s) for s in a.leagues.split(",")]
    up = collect_upcoming(a.hours, ids)
    print(f"Знайдено {len(up)} матчів у вікні {a.hours}г", flush=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    p_out = os.path.join(P_REP, f"scan_{ts}.txt")
    cat = catalog_map()
    cache = {}
    with open(p_out, "w") as f:
        def w(s):
            f.write(s + "\n")
            print(s, flush=True)
        for u in up:
            lid = u["lg_pid"]
            if lid not in cache:
                nm, cc = cat.get(lid, (u["lg_name"], u["cc"]))
                try:
                    rows = load_rows(lid, cc, a.days, a.md_max, log=lambda *_: None)
                    cache[lid] = (rows, league_norms(rows),
                                  _jload(os.path.join(P_TBL, f"{lid}_elo.json")) or {})
                except Exception as e:
                    w(f"=== ЛІГА {lid}: ПОМИЛКА {e} ===")
                    cache[lid] = None
                    continue
            if cache[lid] is None:
                continue
            rows, norms, elo = cache[lid]
            L, _ = scan_match(u, rows, norms, elo)
            f.write("\n".join(L) + "\n\n")
    print(f"\nЗВІТ: {p_out}", flush=True)

# -------------------------------------------------------------------- fair-кефи


def poisson(l):
    p = [1.0]
    for x in range(1, MAX_GOALS_P + 2):
        p.append(p[-1] * l / x)
    return p[:MAX_GOALS_P + 1]


def dc_score_p(lh, la):
    ph, pa = poisson(lh), poisson(la)
    m = [[ph[i] * pa[j] for j in range(MAX_GOALS_P + 1)] for i in range(MAX_GOALS_P + 1)]
    for i in range(MAX_GOALS_P + 1):
        for j in range(MAX_GOALS_P + 1):
            t = 1.0
            if i == 0 and j == 0:
                t = 1.0 - lh * la * DC_RHO
            elif i == 1 and j == 0:
                t = 1.0 + la * DC_RHO
            elif i == 0 and j == 1:
                t = 1.0 + lh * DC_RHO
            elif i == 1 and j == 1:
                t = 1.0 - DC_RHO
            m[i][j] *= t
    s = sum(sum(row) for row in m)
    if s <= 0:
        return None
    for i in range(MAX_GOALS_P + 1):
        for j in range(MAX_GOALS_P + 1):
            m[i][j] /= s
    return m


def model_poisson(th, ta, norms):
    ghh, gaa = norms["h"]["gf"]["mean"], norms["a"]["gf"]["mean"]
    if not ghh or not gaa or th["gf_m"] is None or ta["gf_m"] is None \
            or th["ga_m"] is None or ta["ga_m"] is None:
        return None
    lh = th["gf_m"] * (ta["ga_m"] / gaa)
    la = ta["gf_m"] * (th["ga_m"] / ghh)
    m = dc_score_p(lh, la)
    if not m:
        return None
    p1 = sum(m[i][j] for i in range(MAX_GOALS_P + 1) for j in range(MAX_GOALS_P + 1) if i > j)
    px = sum(m[i][i] for i in range(MAX_GOALS_P + 1))
    return {"l_home": lh, "l_away": la, "p1": p1, "px": px, "p2": 1.0 - p1 - px}


def model_elo_1x2(elo, hn, an):
    rh, ra = elo.get(_name_norm(hn)), elo.get(_name_norm(an))
    if not rh or not ra:
        return None
    d = (rh + HA_ELO) - ra
    E = 1.0 / (1.0 + 10 ** (-d / 400.0))
    p_draw = max(0.05, 0.29 * pow(2.718281828, -((abs(d) / 180.0) ** 2)))
    return {"p1": max(1e-4, E - 0.5 * p_draw), "px": p_draw,
            "p2": max(1e-4, 1.0 - E - 0.5 * p_draw), "d": d}


def _fair_table(up, days=SEASON_DAYS, md_max=300):
    recs, lg_cache = [], {}
    cat = catalog_map()
    for u in up:
        lid = u["lg_pid"]
        if lid not in lg_cache:
            nm, cc = cat.get(lid, (u["lg_name"], u["cc"]))
            try:
                rows = load_rows(lid, cc, days, md_max, log=lambda *_: None)
                lg_cache[lid] = (rows, league_norms(rows),
                                 _jload(os.path.join(P_TBL, f"{lid}_elo.json")) or {})
            except Exception:
                lg_cache[lid] = (None, None, None)
        rows, norms, elo = lg_cache[lid]
        if rows is None:
            recs.append({**u, "err": "нема таблиць"})
            continue
        th = team_tbl(team_venue_rows(rows, u["home"], "home"), "home")
        ta = team_tbl(team_venue_rows(rows, u["away"], "away"), "away")
        if not th or not ta or th["gf_m"] is None or ta["gf_m"] is None \
                or th["n"] < MIN_TEAM_MATCHES or ta["n"] < MIN_TEAM_MATCHES:
            recs.append({**u, "err": f"недостатньо історії (n={th['n'] if th else 0}/{ta['n'] if ta else 0})"})
            continue
        recs.append({**u, "pm": model_poisson(th, ta, norms),
                     "pe": model_elo_1x2(elo, u["home"], u["away"]),
                     "th_n": th["n"], "ta_n": ta["n"]})
    return recs


def _final_p(r):
    pm, pe = r.get("pm"), r.get("pe")
    if pm and pe:
        p1 = (pm["p1"] * (1 - pe["px"]) + pe["p1"]) / 2
        px = (pm["px"] + pe["px"]) / 2
        p2 = (pm["p2"] * (1 - pe["px"]) + pe["p2"]) / 2
    elif pm:
        return {"p1": pm["p1"], "px": pm["px"], "p2": pm["p2"]}
    elif pe:
        return {"p1": pe["p1"], "px": pe["px"], "p2": pe["p2"]}
    else:
        return None
    s = p1 + px + p2
    if s <= 0:
        return None
    return {"p1": p1 / s, "px": px / s, "p2": p2 / s}


def cmd_odds_model(a):
    ids = None if a.leagues == "all" else [int(s) for s in a.leagues.split(",")]
    up = collect_upcoming(a.hours, ids)
    recs = _fair_table(up, a.days, a.md_max)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    p_out = os.path.join(P_REP, f"odds_{ts}.txt")
    with open(p_out, "w") as f:
        def w(s):
            f.write(s + "\n")
            print(s, flush=True)
        w(f"FAIR-КЕФИ (1/p), вікно {a.hours}г. Моделі: Poisson+DC та Elo; фінал = середнє.")
        for r in recs:
            kk = r["ts"].astimezone(KYIV).strftime("%d.%m %H:%M")
            if "err" in r:
                w(f"{kk}  {r['home']} - {r['away']}  -> ВІДМОВА: {r['err']}")
                continue
            fp = _final_p(r)
            if not fp:
                w(f"{kk}  {r['home']} - {r['away']}  -> ВІДМОВА: моделі без даних")
                continue
            pm, pe = r["pm"], r["pe"]
            warn = "  [моделі розходяться]" if pm and pe and abs(pm["p1"] - pe["p1"]) > DISAGREE else ""
            w(f"{kk} Київ  {r['home']} - {r['away']}  ({r['lg_name']})")
            w(f"   Пуассон+DC λ {pm['l_home']:.2f}/{pm['l_away']:.2f}:  1={1/pm['p1']:.2f}  X={1/pm['px']:.2f}  2={1/pm['p2']:.2f}")
            if pe:
                w(f"   Elo Δ={pe['d']:+.0f}:                1={1/pe['p1']:.2f}  X={1/pe['px']:.2f}  2={1/pe['p2']:.2f}{warn}")
            w(f"   ФІНАЛ:  1={1/fp['p1']:.2f}  X={1/fp['px']:.2f}  2={1/fp['p2']:.2f}   (n={r['th_n']}/{r['ta_n']})")
            w("")
    _log_value_csv(ts, recs)
    print(f"ЗВІТ: {p_out}", flush=True)


def _log_value_csv(ts, recs):
    p_csv = os.path.join(P_REP, "value_log.csv")
    new = not os.path.exists(p_csv)
    with open(p_csv, "a", newline="") as f:
        wtr = csv.writer(f)
        if new:
            wtr.writerow(["log_ts", "kickoff", "match", "outcome", "bk_odd", "our_p", "edge", "value"])
        for r in recs:
            fp = _final_p(r)
            if not fp:
                continue
            wtr.writerow([ts, r["ts"].isoformat(), f"{r['home']} - {r['away']}", "1X2", "",
                          f"{fp['p1']:.3f}|{fp['px']:.3f}|{fp['p2']:.3f}", "", 0])


def _load_bookmaker(path):
    """Формат: Хазяїн - Гість; к1; кX; к2   (# — коментар; розділювач ; або таб)"""
    rows = []
    for line in open(path, encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = [p.strip() for p in s.replace("\t", ";").split(";")]
        if len(parts) != 4:
            continue
        try:
            odds = [float(p.replace(",", ".")) for p in parts[1:]]
        except ValueError:
            continue
        if any(o <= 1.0 for o in odds):
            continue
        rows.append({"match": parts[0], "o1": odds[0], "ox": odds[1], "o2": odds[2]})
    return rows


def cmd_odds_compare(a):
    lids = None
    if getattr(a, "leagues", None) and a.leagues.strip().lower() != "all":
        lids = []
        for spec in a.leagues.split(","):
            spec = spec.strip()
            if not spec:
                continue
            try:
                hid = int(spec)
            except Exception:
                continue
            if hid not in lids:
                lids.append(hid)

    up = collect_upcoming(30, league_ids=lids)
    recs = _fair_table(up, SEASON_DAYS, 300)
    by_norm = {}
    for r in recs:
        if "err" in r:
            continue
        for t in (r["home"], r["away"]):
            by_norm.setdefault(_name_norm(t), r)
    bk = _load_bookmaker(a.file)
    if not bk:
        print("У файлі нема валідних рядків (Хазяїн - Гість; к1; кX; к2)")
        return
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    p_csv = os.path.join(P_REP, "value_log.csv")
    new = not os.path.exists(p_csv)
    res, unmatched = [], []
    for b in bk:
        sides = b["match"].split("-")
        rh = None
        if len(sides) == 2:
            for cand in (_name_norm(sides[0]), _name_norm(sides[1])):
                rh = by_norm.get(cand)
                if rh:
                    break
        if not rh:
            unmatched.append(b["match"])
            continue
        fp = _final_p(rh)
        if not fp:
            unmatched.append(b["match"] + " (модель без даних)")
            continue
        inv = sum(1.0 / o for o in (b["o1"], b["ox"], b["o2"]))
        marg = inv - 1.0
        edges = {"1": fp["p1"] / inv * b["o1"] - 1,
                 "X": fp["px"] / inv * b["ox"] - 1,
                 "2": fp["p2"] / inv * b["o2"] - 1}
        res.append({"m": b["match"], "rec": rh, "o": b, "marg": marg, "fp": fp, "edges": edges,
                    "warn": bool(rh.get("pm") and rh.get("pe")
                                 and abs(rh["pm"]["p1"] - rh["pe"]["p1"]) > DISAGREE)})
        with open(p_csv, "a", newline="") as f:
            wtr = csv.writer(f)
            if new:
                wtr.writerow(["log_ts", "kickoff", "match", "outcome", "bk_odd", "our_p", "edge", "value"])
                new = False
            for oc in ("1", "X", "2"):
                pkey = "p1" if oc == "1" else ("px" if oc == "X" else "p2")
                wtr.writerow([ts, rh["ts"].isoformat(), b["match"], oc,
                              (b["o1"], b["ox"], b["o2"])[("1", "X", "2").index(oc)],
                              f"{fp[pkey]:.3f}", f"{edges[oc]:+.3f}", 1 if edges[oc] >= EDGE_MIN else 0])
    print(f"ЗВІТ {ts} | рядків: {len(bk)} | матчів: {len(res)} | нерозпізнано: {len(unmatched)}", flush=True)
    for m in unmatched:
        print(f"  НЕ ЗНАЙДЕНО: {m}")
    print()
    for r in res:
        fp = r["fp"]
        print(f"{r['m']} (маржа букмекера {r['marg']*100:.1f}%)")
        print(f"   наші p:   1={fp['p1']*100:.1f}%  X={fp['px']*100:.1f}%  2={fp['p2']*100:.1f}%")
        print(f"   edge:     1 {r['edges']['1']*100:+.1f}%   X {r['edges']['X']*100:+.1f}%   2 {r['edges']['2']*100:+.1f}%"
              + ("  [моделі розходяться]" if r["warn"] else ""))
        best = max(r["edges"].items(), key=lambda kv: kv[1])
        if best[1] >= EDGE_MIN:
            print(f"   >>> VALUE: {best[0]} (edge {best[1]*100:+.1f}%) -> флет 1%")
        print()
    print("Флет 1% лише на VALUE >= +5%. Це не фінансова порада.")


def main():
    ap = argparse.ArgumentParser(description="FotMob scout (фаза 8, rebuild 20.11.2026)")
    ap.add_argument("cmd", choices=["catalog", "scan", "tables", "elo", "odds-model", "odds-compare"])
    ap.add_argument("--leagues", default="all")
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--days", type=int, default=SEASON_DAYS)
    ap.add_argument("--md-max", dest="md_max", type=int, default=300)
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    if a.cmd == "catalog":
        cmd_catalog(a)
    elif a.cmd == "tables":
        cmd_tables(a)
    elif a.cmd == "elo":
        cmd_elo(a)
    elif a.cmd == "scan":
        cmd_scan(a)
    elif a.cmd == "odds-model":
        cmd_odds_model(a)
    elif a.cmd == "odds-compare":
        if not a.file:
            print("odds-compare потребує --file (шлях до файлу з кефами юзера)")
            sys.exit(2)
        cmd_odds_compare(a)


if __name__ == "__main__":
    main()
