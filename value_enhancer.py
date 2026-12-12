from _future_ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CACHE_DIR = Path("data/api_cache")
CLV_LOG_PATH = Path("data/clv_log.csv")

EDGE_MIN = 0.01   # Мінімальна перевага +1%
EDGE_MAX = 0.15   # Верхня межа +15% (відсікає помилки/спайки)
MIN_ODDS = 1.25
MAX_ODDS = 4.50
EXCHANGE_KEYS = {"betfair_ex_eu", "matchbook", "smarkets", "betsson"}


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
    inv = {f"{o['name']}|{o.get('point', '')}": 1.0 / max(1.01, float(o["price"])) for o in outcomes}
    total = sum(inv.values())
    if total <= 0:
        return {}
    return {k: p / total for k, p in inv.items()}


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


def fetch_footballdata_predictions(force: bool = False) -> Dict[str, Dict[str, float]]:
    token = os.getenv("FOOTBALLDATA_KEY", "").strip()
    if not token:
        return {}
    url = "https://footballdata.io/api/v2/predictions"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    try:
        data, _, _ = cached_get_json("footballdata", url, headers=headers, ttl_seconds=43200, force=force)
    except Exception:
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
    best_picks: List[Dict[str, Any]] = []
    web_matches: List[Dict[str, Any]] = []
    now_utc = datetime.now(timezone.utc)

    for idx, ev in enumerate(odds_events):
        commence_raw = ev.get("commence_time", "")
        try:
            commence_dt = datetime.fromisoformat(commence_raw.replace("Z", "+00:00"))
            # Беремо лише майбутні матчі (до старту мінімум 10 хвилин)
            if commence_dt <= now_utc + timedelta(minutes=10):
                continue
        except Exception:
            continue

        bms = ev.get("bookmakers") or []
        # Ігноруємо біржі ставок для чистоти прематч-ліній
        classic_bms = [b for b in bms if b.get("key") not in EXCHANGE_KEYS]
        if len(classic_bms) < 2:
            classic_bms = bms
        if not classic_bms:
            continue

        home = ev.get("home_team", "")
        away = ev.get("away_team", "")
        ext_p = fd_preds.get(f"{home.lower()} vs {away.lower()}")
        filtered_markets_for_web: List[Dict[str, Any]] = []
        best_for_match: Optional[Dict[str, Any]] = None

        for market_key, ua_type in (("h2h", "1X2"), ("totals", "Тотал")):
            # Збираємо de-vigged ймовірності по всіх класичних букмекерах і беремо медіану
            prob_samples: Dict[str, List[float]] = {}
            best_offer: Dict[str, Tuple[float, str, Dict[str, Any]]] = {}

            for bm in classic_bms:
                bm_m = next((m for m in bm.get("markets", []) if m.get("key") == market_key), None)
                if not bm_m:
                    continue
                outcomes = bm_m.get("outcomes", [])
                fair_map = devig_outcomes(outcomes)
                for o in outcomes:
                    k = f"{o['name']}|{o.get('point', '')}"
                    price = float(o.get("price", 0))
                    if k in fair_map:
                        prob_samples.setdefault(k, []).append(fair_map[k])
                    if k not in best_offer or price > best_offer[k][0]:
                        best_offer[k] = (price, bm.get("title", ""), o)

            for k, samples in prob_samples.items():
                if len(samples) < 2 or k not in best_offer:
                    continue
                consensus_prob = statistics.median(samples)
                best_odds, best_book, o_obj = best_offer[k]
                if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                    continue

                o_name = o_obj["name"]
                if market_key == "h2h":
                    code = "X" if o_name == "Draw" else ("1" if o_name == home else "2")
                    if ext_p and ext_p.get(code, 0) > 0:
                        model_prob = 0.75 * consensus_prob + 0.25 * ext_p[code]
                    else:
                        model_prob = consensus_prob
                    label = "Х (Нічия)" if o_name == "Draw" else (f"П1 ({home})" if o_name == home else f"П2 ({away})")
                else:
                    model_prob = consensus_prob
                    point = o_obj.get("point", 2.5)
                    label = f"ТБ {point}" if o_name == "Over" else f"ТМ {point}"

                edge = model_prob * best_odds - 1.0
                if not (EDGE_MIN <= edge <= EDGE_MAX):
                    continue

                filtered_markets_for_web.append({
                    "type": ua_type,
                    "pick": f"{label} @ {best_book}",
                    "odds": round(best_odds, 2),
                    "modelProb": round(model_prob, 4),
                })

                cand = {
                    "commence_time": commence_raw,
                    "league": ev.get("sport_title", ""),
                    "match": f"{home} — {away}",
                    "pick": f"{ua_type}: {label}",
                    "best_odds": round(best_odds, 2),
                    "bookmaker": best_book,
                    "model_prob": round(model_prob, 4),
                    "sharp_prob": round(consensus_prob, 4),
                    "edge_pct": round(edge * 100, 2),
                }
                if best_for_match is None or cand["edge_pct"] > best_for_match["edge_pct"]:
                    best_for_match = cand

        if filtered_markets_for_web:
            kyiv_dt = commence_dt.astimezone(timezone(timedelta(hours=2)))
            web_matches.append({
                "id": 3000 + idx,
                "league": ev.get("sport_title", "Футбол"),
                "time": kyiv_dt.strftime("%d.%m %H:%M"),
                "home": home,
                "away": away,
                "markets": filtered_markets_for_web,
            })

        if best_for_match:
            best_picks.append(best_for_match)

    best_picks.sort(key=lambda x: x["edge_pct"], reverse=True)
    return best_picks[:30], web_matches[:30]


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Value Enhancer для football-value-agent")
    parser.add_argument("--sport", default="upcoming")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export", default="daily_picks.json")
    args = parser.parse_args()

    odds_events = fetch_odds_api(sport=args.sport, force=args.force)
    fd_preds = fetch_footballdata_predictions(force=args.force)

    picks, web_matches = analyze_matches(odds_events, fd_preds)
    export_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "picks_count": len(picks),
        "matches": web_matches,
    }
    Path(args.export).write_text(json.dumps(export_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPORT] Збережено {len(web_matches)} прематч-матчів у {args.export}")


if _name_ == "_main_":
    main()
