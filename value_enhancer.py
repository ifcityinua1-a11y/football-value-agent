"""
value_enhancer.py — Модуль підвищення точності прогнозів для football-value-agent.

Поєднує 3 джерела даних із жорстким дисковим кешуванням (економія лімітів):
1. The Odds API (Pinnacle / EU лінії, de-vigging, пошук найкращого коефіцієнта)
2. API-Football (розклад/травми на дату)
3. FootballData.io (зовнішні ML-ймовірності для крос-перевірки)

Експортує готові прогнози у daily_picks.json для веб-додатку (index.html)
та веде журнал CLV у data/clv_log.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CACHE_DIR = Path("data/api_cache")
CLV_LOG_PATH = Path("data/clv_log.csv")

EDGE_MIN = 0.05   # Мінімальна перевага +5%
EDGE_MAX = 0.15   # Верхня межа +15% (вище — імовірна неврахована новина/травма)
DISAGREE_MAX = 0.12


def load_env_file(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _cache_file(namespace: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    d = CACHE_DIR / namespace
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{digest}.json"


def cached_get_json(
    namespace: str,
    url: str,
    headers: Optional[Dict[str, str]] = None,
    ttl_seconds: int = 14400,
    force: bool = False,
) -> Tuple[Any, Dict[str, str], bool]:
    path = _cache_file(namespace, url)
    if not force and path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - payload.get("ts", 0) < ttl_seconds:
                return payload["data"], payload.get("headers", {}), True
        except Exception:
            pass

    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code} для {url}: {body[:200]}") from exc

    try:
        path.write_text(
            json.dumps({"ts": time.time(), "headers": resp_headers, "data": data}, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass
    return data, resp_headers, False


def devig_outcomes(outcomes: List[Dict[str, Any]]) -> Dict[str, float]:
    inv = {o["name"]: 1.0 / max(1.01, float(o["price"])) for o in outcomes}
    total = sum(inv.values())
    if total <= 0:
        return {}
    return {name: p / total for name, p in inv.items()}


def fetch_odds_api(sport: str = "upcoming", force: bool = False) -> List[Dict[str, Any]]:
    api_key = os.getenv("ODDS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Не задано ODDS_API_KEY")

    url = (
        f"https://api.the-odds-api.com/v4/sports/{urllib.parse.quote(sport)}/odds/"
        f"?apiKey={urllib.parse.quote(api_key)}&regions=eu&markets=h2h,totals&oddsFormat=decimal"
    )
    data, headers, from_cache = cached_get_json("odds_api", url, ttl_seconds=14400, force=force)
    remaining = headers.get("x-requests-remaining", "?")
    print(f"[The Odds API] {'КЕШ' if from_cache else 'LIVE'} | Залишок кредитів: {remaining}")

    if sport == "upcoming" and isinstance(data, list):
        data = [ev for ev in data if str(ev.get("sport_key", "")).startswith("soccer_")]
    return data if isinstance(data, list) else []


def fetch_api_football_fixtures(date_str: str, force: bool = False) -> int:
    api_key = os.getenv("API_FOOTBALL_KEY", "").strip()
    if not api_key:
        return 0
    url = f"https://v3.football.api-sports.io/fixtures?date={urllib.parse.quote(date_str)}"
    try:
        data, _, from_cache = cached_get_json(
            "api_football_fix", url, headers={"x-apisports-key": api_key}, ttl_seconds=21600, force=force
        )
        count = len(data.get("response", [])) if isinstance(data, dict) else 0
        print(f"[API-Football] Розклад ({'КЕШ' if from_cache else 'LIVE'}): {count} матчів")
        return count
    except Exception as exc:
        print(f"[API-Football] Попередження: {exc}")
        return 0


def fetch_footballdata_predictions(force: bool = False) -> Dict[str, Dict[str, float]]:
    token = os.getenv("FOOTBALLDATA_KEY", "").strip()
    if not token:
        return {}
    url = "https://footballdata.io/api/v2/predictions"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        data, _, from_cache = cached_get_json("footballdata", url, headers=headers, ttl_seconds=43200, force=force)
        print(f"[FootballData.io] Прогнози ({'КЕШ' if from_cache else 'LIVE'})")
    except Exception as exc:
        print(f"[FootballData.io] Попередження: {exc}")
        return {}

    preds: Dict[str, Dict[str, float]] = {}
    items = data.get("data", []) if isinstance(data, dict) else []
    for item in items:
        home = str(item.get("home_team", "")).strip().lower()
        away = str(item.get("away_team", "")).strip().lower()
        probs = item.get("probabilities", {})
        if home and away and isinstance(probs, dict):
            preds[f"{home} vs {away}"] = {
                "1": float(probs.get("home", 0)),
                "X": float(probs.get("draw", 0)),
                "2": float(probs.get("away", 0)),
            }
    return preds


def analyze_matches(
    odds_events: List[Dict[str, Any]],
    fd_preds: Dict[str, Dict[str, float]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Повертає (picks_summary, web_matches_json) — суворо 1 найкращий прогноз на 1 матч."""
    best_picks: List[Dict[str, Any]] = []
    web_matches: List[Dict[str, Any]] = []

    for idx, ev in enumerate(odds_events):
        bms = ev.get("bookmakers") or []
        if not bms:
            continue

        home = ev.get("home_team", "")
        away = ev.get("away_team", "")
        match_key = f"{home.lower()} vs {away.lower()}"
        sharp = (
            next((b for b in bms if b.get("key") == "pinnacle"), None)
            or next((b for b in bms if b.get("key") == "betfair_ex_eu"), None)
            or bms[0]
        )

        ext_p = fd_preds.get(match_key)
        all_markets_for_web: List[Dict[str, Any]] = []
        best_for_match: Optional[Dict[str, Any]] = None

        for market_key, ua_type in (("h2h", "1X2"), ("totals", "Тотал")):
            sharp_m = next((m for m in sharp.get("markets", []) if m.get("key") == market_key), None)
            if not sharp_m:
                continue
            fair_map = devig_outcomes(sharp_m.get("outcomes", []))
            for o in sharp_m.get("outcomes", []):
                o_name = o["name"]
                sharp_prob = fair_map.get(o_name, 0.0)
                if sharp_prob <= 0:
                    continue

                if market_key == "h2h":
                    code = "X" if o_name == "Draw" else ("1" if o_name == home else "2")
                    weights = [(sharp_prob, 0.70)]
                    if ext_p and ext_p.get(code, 0) > 0:
                        weights.append((ext_p[code], 0.30))
                    w_sum = sum(w for _, w in weights)
                    model_prob = sum(p * w for p, w in weights) / w_sum
                    label = "Х (Нічия)" if o_name == "Draw" else (f"П1 ({home})" if o_name == home else f"П2 ({away})")
                else:
                    model_prob = sharp_prob
                    point = o.get("point", 2.5)
                    label = f"ТБ {point}" if o_name == "Over" else f"ТМ {point}"

                best_odds = float(o.get("price", 0))
                best_book = sharp.get("title", "")
                for bm in bms:
                    bm_m = next((m for m in bm.get("markets", []) if m.get("key") == market_key), None)
                    if not bm_m:
                        continue
                    for bo in bm_m.get("outcomes", []):
                        if bo.get("name") == o_name and bo.get("point") == o.get("point"):
                            if float(bo.get("price", 0)) > best_odds:
                                best_odds = float(bo["price"])
                                best_book = bm.get("title", "")

                if best_odds <= 1.01:
                    continue

                all_markets_for_web.append({
                    "type": ua_type,
                    "pick": f"{label} @ {best_book}",
                    "odds": round(best_odds, 2),
                    "modelProb": round(model_prob, 4),
                })

                edge = model_prob * best_odds - 1.0
                disagree = abs(model_prob - sharp_prob)
                if EDGE_MIN <= edge <= EDGE_MAX and disagree <= DISAGREE_MAX:
                    cand = {
                        "commence_time": ev.get("commence_time"),
                        "league": ev.get("sport_title", ""),
                        "match": f"{home} — {away}",
                        "pick": f"{ua_type}: {label}",
                        "best_odds": round(best_odds, 2),
                        "bookmaker": best_book,
                        "model_prob": round(model_prob, 4),
                        "sharp_prob": round(sharp_prob, 4),
                        "edge_pct": round(edge * 100, 2),
                    }
                    if best_for_match is None or cand["edge_pct"] > best_for_match["edge_pct"]:
                        best_for_match = cand

        if all_markets_for_web:
            dt_raw = ev.get("commence_time", "")
            time_str = dt_raw[11:16] if len(dt_raw) >= 16 else "20:00"
            web_matches.append({
                "id": 3000 + idx,
                "league": ev.get("sport_title", "Футбол"),
                "time": time_str,
                "home": home,
                "away": away,
                "markets": all_markets_for_web,
            })

        if best_for_match:
            best_picks.append(best_for_match)

    best_picks.sort(key=lambda x: x["edge_pct"], reverse=True)
    return best_picks[:30], web_matches[:30]


def log_clv_snapshot(picks: List[Dict[str, Any]], phase: str = "open") -> None:
    CLV_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = CLV_LOG_PATH.exists()
    with CLV_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["ts_utc", "phase", "match", "pick", "odds", "sharp_prob", "edge_pct"])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for p in picks:
            writer.writerow([now, phase, p["match"], p["pick"], p["best_odds"], p["sharp_prob"], p["edge_pct"]])
    print(f"[CLV] Записано {len(picks)} сигналів ({phase}) у {CLV_LOG_PATH}")


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Value Enhancer для football-value-agent")
    parser.add_argument("--sport", default="upcoming", help="Ключ ліги The Odds API або 'upcoming'")
    parser.add_argument("--force", action="store_true", help="Ігнорувати локальний кеш")
    parser.add_argument("--phase", choices=["open", "close"], default="open", help="Зріз для CLV-журналу")
    parser.add_argument("--export", default="daily_picks.json", help="Шлях для експорту JSON для веб-додатку")
    args = parser.parse_args()

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    odds_events = fetch_odds_api(sport=args.sport, force=args.force)
    _ = fetch_api_football_fixtures(today_str, force=args.force)
    fd_preds = fetch_footballdata_predictions(force=args.force)

    picks, web_matches = analyze_matches(odds_events, fd_preds)
    export_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "picks_count": len(picks),
        "matches": web_matches,
    }
    Path(args.export).write_text(json.dumps(export_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPORT] Збережено {len(web_matches)} матчів у {args.export}")

    if picks:
        log_clv_snapshot(picks, phase=args.phase)


if __name__ == "__main__":
    main()
