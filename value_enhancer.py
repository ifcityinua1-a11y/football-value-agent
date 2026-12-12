import argparse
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
EDGE_MIN = -0.02
EDGE_MAX = 0.15
MIN_ODDS = 1.25
MAX_ODDS = 4.50
EXCHANGE_KEYS = {"betfair_ex_eu", "matchbook", "smarkets", "betsson"}

TOP_15_LEAGUES = [
    "soccer_epl",
    "soccer_efl_champ",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
    "soccer_uefa_champs_league",
    "soccer_uefa_europa_league",
    "soccer_uefa_europa_conference_league",
    "soccer_netherlands_eredivisie",
    "soccer_portugal_primeira_liga",
    "soccer_belgium_first_div",
    "soccer_turkey_super_league",
    "soccer_poland_ekstraklasa",
    "soccer_brazil_campeonato",
]


def _cache_file(namespace: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    d = CACHE_DIR / namespace
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{digest}.json"


def cached_get_json(namespace: str, url: str, headers: Optional[Dict[str, str]] = None, ttl_seconds: int = 43200, force: bool = False) -> Tuple[Any, Dict[str, str], bool]:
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
            data = json.loads(resp.read().decode("utf-8"))
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code}: {body[:180]}") from exc

    try:
        path.write_text(json.dumps({"ts": time.time(), "headers": resp_headers, "data": data}, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return data, resp_headers, False


def devig_outcomes(outcomes: List[Dict[str, Any]]) -> Dict[str, float]:
    inv = {o["name"]: 1.0 / max(1.01, float(o["price"])) for o in outcomes}
    total = sum(inv.values())
    return {k: p / total for k, p in inv.items()} if total > 0 else {}


def fetch_odds_api_top15(force: bool = False) -> List[Dict[str, Any]]:
    api_key = os.getenv("ODDS_API_KEY", "").strip()
    if not api_key:
        return []

    all_events: List[Dict[str, Any]] = []
    for sport in TOP_15_LEAGUES:
        url = f"https://api.the-odds-api.com/v4/sports/{urllib.parse.quote(sport)}/odds/?apiKey={urllib.parse.quote(api_key)}&regions=eu&markets=h2h&oddsFormat=decimal"
        try:
            data, headers, from_cache = cached_get_json("odds_api", url, ttl_seconds=43200, force=force)
            rem = headers.get("x-requests-remaining", "?")
            print(f"[OddsAPI:{sport}] {'КЕШ' if from_cache else 'LIVE'} | Залишок: {rem}")
            if isinstance(data, list):
                all_events.extend(data)
        except Exception as exc:
            print(f"[OddsAPI:{sport}] Пропуск: {exc}")
    return all_events


def fetch_sharpapi_all(force: bool = False) -> List[Dict[str, Any]]:
    sharp_key = os.getenv("SHARPAPI_KEY", "").strip()
    if not sharp_key:
        return []
    url = "https://api.sharpapi.io/api/v1/odds?sport=soccer&market=moneyline&is_live=false&limit=200"
    headers = {"X-API-Key": sharp_key, "Accept": "application/json"}
    try:
        data, _, from_cache = cached_get_json("sharpapi", url, headers=headers, ttl_seconds=21600, force=force)
        items = data.get("data", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        print(f"[SharpAPI] {'КЕШ' if from_cache else 'LIVE'} | Подій: {len(items)}")
        return items
    except Exception as exc:
        print(f"[SharpAPI] Попередження: {exc}")
        return []


def analyze_all(odds_events: List[Dict[str, Any]], sharp_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    web_matches: List[Dict[str, Any]] = []
    seen_pairs = set()
    now_utc = datetime.now(timezone.utc)

    for idx, ev in enumerate(odds_events):
        commence_raw = ev.get("commence_time", "")
        try:
            commence_dt = datetime.fromisoformat(commence_raw.replace("Z", "+00:00"))
            if commence_dt <= now_utc + timedelta(minutes=10) or commence_dt > now_utc + timedelta(hours=24):
                continue
        except Exception:
            continue

        home = ev.get("home_team", "")
        away = ev.get("away_team", "")
        pair_key = f"{home.lower()}|{away.lower()}"
        if pair_key in seen_pairs:
            continue

        bms = ev.get("bookmakers") or []
        classic_bms = [b for b in bms if b.get("key") not in EXCHANGE_KEYS]
        if len(classic_bms) < 2:
            classic_bms = bms
        if not classic_bms:
            continue

        prob_samples: Dict[str, List[float]] = {}
        best_offer: Dict[str, Tuple[float, str]] = {}

        for bm in classic_bms:
            bm_m = next((m for m in bm.get("markets", []) if m.get("key") == "h2h"), None)
            if not bm_m:
                continue
            outcomes = bm_m.get("outcomes", [])
            fair_map = devig_outcomes(outcomes)
            for o in outcomes:
                k = o["name"]
                price = float(o.get("price", 0))
                if k in fair_map:
                    prob_samples.setdefault(k, []).append(fair_map[k])
                if k not in best_offer or price > best_offer[k][0]:
                    best_offer[k] = (price, bm.get("title", ""))

        filtered_markets: List[Dict[str, Any]] = []
        for k, samples in prob_samples.items():
            if len(samples) < 2 or k not in best_offer:
                continue
            consensus_prob = statistics.median(samples)
            best_odds, best_book = best_offer[k]
            if not (MIN_ODDS <= best_odds <= MAX_ODDS):
                continue
            edge = consensus_prob * best_odds - 1.0
            if EDGE_MIN <= edge <= EDGE_MAX:
                label = "Х (Нічия)" if k == "Draw" else (f"П1 ({home})" if k == home else f"П2 ({away})")
                filtered_markets.append({
                    "type": "1X2",
                    "pick": f"{label} @ {best_book}",
                    "odds": round(best_odds, 2),
                    "modelProb": round(consensus_prob, 4),
                })

        if filtered_markets:
            seen_pairs.add(pair_key)
            kyiv_dt = commence_dt.astimezone(timezone(timedelta(hours=2)))
            web_matches.append({
                "id": 3000 + idx,
                "league": ev.get("sport_title", "Футбол"),
                "time": kyiv_dt.strftime("%d.%m %H:%M"),
                "sort_ts": commence_dt.timestamp(),
                "home": home,
                "away": away,
                "markets": filtered_markets,
            })

    for s_idx, sev in enumerate(sharp_events):
        home = str(sev.get("home_team", "")).strip()
        away = str(sev.get("away_team", "")).strip()
        if not home or not away:
            continue
        pair_key = f"{home.lower()}|{away.lower()}"
        if pair_key in seen_pairs:
            continue
        try:
            o1 = float(sev.get("home_odds") or sev.get("odds_1") or 0)
            ox = float(sev.get("draw_odds") or sev.get("odds_X") or 0)
            o2 = float(sev.get("away_odds") or sev.get("odds_2") or 0)
        except Exception:
            continue
        if o1 <= 1.05 or ox <= 1.05 or o2 <= 1.05:
            continue
        inv_sum = 1 / o1 + 1 / ox + 1 / o2
        mkts = []
        for lbl, odd in ((f"П1 ({home})", o1), ("Х (Нічия)", ox), (f"П2 ({away})", o2)):
            if MIN_ODDS <= odd <= MAX_ODDS:
                mkts.append({"type": "1X2", "pick": f"{lbl} @ SharpAPI", "odds": round(odd, 2), "modelProb": round((1 / odd) / inv_sum, 4)})
        if mkts:
            seen_pairs.add(pair_key)
            web_matches.append({
                "id": 6000 + s_idx,
                "league": str(sev.get("league", "Інша ліга")),
                "time": str(sev.get("start_time", "Сьогодні"))[:16],
                "sort_ts": now_utc.timestamp() + 3600,
                "home": home,
                "away": away,
                "markets": mkts,
            })

    web_matches.sort(key=lambda m: m.get("sort_ts", 0))
    return web_matches[:30]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sport", default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export", default="daily_picks.json")
    args = parser.parse_args()

    odds_events = fetch_odds_api_top15(force=args.force)
    sharp_events = fetch_sharpapi_all(force=args.force)
    web_matches = analyze_all(odds_events, sharp_events)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "picks_count": len(web_matches),
        "matches": web_matches,
    }
    Path(args.export).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[EXPORT] Збережено {len(web_matches)} матчів у {args.export}")


main()
