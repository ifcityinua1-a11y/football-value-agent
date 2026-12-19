import csv
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CLV_LOG_PATH = Path("data/clv_log.csv")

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


def norm_team(name: str) -> str:
    return " ".join(name.lower().strip().split())


def fetch_scores_for_league(api_key: str, sport: str, days_from: int = 3) -> List[dict]:
    url = (
        f"https://api.the-odds-api.com/v4/sports/{urllib.parse.quote(sport)}/scores/"
        f"?apiKey={urllib.parse.quote(api_key)}&daysFrom={days_from}"
    )
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, list) else []
    except Exception as exc:
        print(f"[Scores:{sport}] Пропуск: {exc}")
        return []


def build_scores_index(api_key: str, days_from: int = 3) -> Dict[Tuple[str, str, str], Tuple[int, int]]:
    """
    Повертає словник: (home_norm, away_norm, date_yyyy_mm_dd) -> (home_score, away_score)
    """
    index: Dict[Tuple[str, str, str], Tuple[int, int]] = {}
    for sport in TOP_15_LEAGUES:
        events = fetch_scores_for_league(api_key, sport, days_from=days_from)
        for ev in events:
            if not ev.get("completed"):
                continue
            home = ev.get("home_team", "")
            away = ev.get("away_team", "")
            commence_raw = ev.get("commence_time", "")
            scores = ev.get("scores") or []
            if not home or not away or len(scores) < 2:
                continue
            score_map = {}
            for s in scores:
                try:
                    score_map[norm_team(s.get("name", ""))] = int(s.get("score"))
                except (TypeError, ValueError):
                    pass
            h_norm, a_norm = norm_team(home), norm_team(away)
            if h_norm not in score_map or a_norm not in score_map:
                continue
            date_str = commence_raw[:10]  # YYYY-MM-DD
            index[(h_norm, a_norm, date_str)] = (score_map[h_norm], score_map[a_norm])
    return index


def evaluate_pick(pick: str, home_score: int, away_score: int, odds_taken: float) -> Tuple[str, float]:
    """
    Повертає (result, pnl) для флета 1.0 одиниці на ринку 1X2.
    """
    p = pick.strip()
    if p.startswith("П1"):
        won = home_score > away_score
    elif p.startswith("П2"):
        won = away_score > home_score
    elif p.startswith("Х") or p.startswith("X"):
        won = home_score == away_score
    else:
        return "UNKNOWN", 0.0

    if won:
        return f"WIN ({home_score}:{away_score})", round(odds_taken - 1.0, 4)
    return f"LOSS ({home_score}:{away_score})", -1.0


def settle_log(log_path: Path = CLV_LOG_PATH, days_from: int = 3) -> None:
    if not log_path.exists():
        print(f"[SETTLE] Файл {log_path} ще не створено.")
        return

    api_key = os.getenv("ODDS_API_KEY", "").strip()
    if not api_key:
        print("[SETTLE] Немає ODDS_API_KEY у змінних середовища.")
        return

    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        print("[SETTLE] Лог порожній.")
        return

    scores_index = build_scores_index(api_key, days_from=days_from)
    print(f"[SETTLE] Завантажено завершених матчів: {len(scores_index)}")

    updated = 0
    for row in rows:
        if row.get("result", "").strip():
            continue  # вже розраховано
        h_norm = norm_team(row.get("home", ""))
        a_norm = norm_team(row.get("away", ""))
        date_str = row.get("kickoff_utc", "")[:10]
        score = scores_index.get((h_norm, a_norm, date_str))
        if not score:
            continue

        try:
            odds_taken = float(row.get("odds_taken", 0))
        except ValueError:
            continue

        res, pnl = evaluate_pick(row.get("pick", ""), score[0], score[1], odds_taken)
        if res != "UNKNOWN":
            row["result"] = res
            row["pnl"] = pnl
            # Якщо пізніше додасте odds_close — CLV рахуватиметься автоматично
            odds_close_raw = row.get("odds_close", "").strip()
            if odds_close_raw:
                try:
                    oc = float(odds_close_raw)
                    if oc > 0:
                        row["clv"] = round(odds_taken / oc - 1.0, 4)
                except ValueError:
                    pass
            updated += 1

    if updated > 0:
        with log_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    # Зведена статистика
    settled = [r for r in rows if r.get("result", "").startswith(("WIN", "LOSS"))]
    total_pnl = sum(float(r.get("pnl", 0) or 0) for r in settled)
    wins = sum(1 for r in settled if r.get("result", "").startswith("WIN"))
    roi = (total_pnl / len(settled) * 100.0) if settled else 0.0
    print(
        f"[SETTLE] Оновлено: {updated} | Всього розраховано: {len(settled)} "
        f"| Перемог: {wins} | PnL: {total_pnl:+.2f} u | ROI: {roi:+.2f}%"
    )


if __name__ == "__main__":
    settle_log()
