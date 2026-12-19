from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CSV_FIELDS = [
    "generated_at",
    "league",
    "kickoff_utc",
    "time_kyiv",
    "home",
    "away",
    "market_type",
    "pick",
    "odds_taken",
    "model_prob",
    "edge",
    "books_count",
    "odds_close",
    "result",
    "pnl",
    "clv",
]


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _to_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(str(val).replace(",", ".").strip())
    except ValueError:
        return None


def filter_fresh_picks(
    payload: dict[str, Any],
    min_lead_minutes: int = 5,
    keep_previous_on_empty: bool = True,
    previous_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Прибирає матчі, що вже стартували або стартують менш ніж за min_lead_minutes."""
    now = datetime.now(timezone.utc)
    cutoff = now + timedelta(minutes=min_lead_minutes)
    matches = payload.get("matches") or []

    fresh: list[dict[str, Any]] = []
    for m in matches:
        ko = _parse_iso(m.get("kickoff_utc") or m.get("commence_time"))
        if ko is None or ko > cutoff:
            fresh.append(m)

    if not fresh and keep_previous_on_empty and previous_payload:
        prev_matches = previous_payload.get("matches") or []
        if prev_matches:
            return previous_payload

    out = dict(payload)
    out["matches"] = fresh
    return out


def settle_pick_result(row: dict[str, str], scores: dict[str, tuple[int, int]]) -> str | None:
    """
    Очікує словник scores: {(home, away): (home_goals, away_goals)}.
    Повертає 'won', 'lost', 'push' або None, якщо матч ще не зіграно.
    """
    key = (row.get("home", "").strip(), row.get("away", "").strip())
    if key not in scores:
        return None
    hg, ag = scores[key]
    pick = (row.get("pick") or "").lower()
    market = (row.get("market_type") or "").lower()

    if "1x2" in market or market == "":
        if "п1" in pick or key[0].lower() in pick:
            return "won" if hg > ag else "lost"
        if "п2" in pick or key[1].lower() in pick:
            return "won" if ag > hg else "lost"
        if pick.startswith("x") or "нічия" in pick:
            return "won" if hg == ag else "lost"
    return None


def update_clv_log(
    csv_path: Path,
    closing_odds_map: dict[tuple[str, str, str], float],
    scores: dict[tuple[str, str], tuple[int, int]] | None = None,
) -> dict[str, int]:
    """
    closing_odds_map ключ: (kickoff_utc, home, away) -> odds_close.
    Оновлює odds_close, clv, result та pnl без перезапису вже розрахованих рядків.
    """
    if not csv_path.exists():
        return {"rows": 0, "closed": 0, "settled": 0}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    closed_cnt = 0
    settled_cnt = 0
    scores = scores or {}

    for row in rows:
        taken = _to_float(row.get("odds_taken"))
        key = (
            (row.get("kickoff_utc") or "").strip(),
            (row.get("home") or "").strip(),
            (row.get("away") or "").strip(),
        )

        close_odds = _to_float(row.get("odds_close"))
        if close_odds is None and key in closing_odds_map:
            close_odds = float(closing_odds_map[key])
            row["odds_close"] = f"{close_odds:.2f}"
            closed_cnt += 1

        if taken and close_odds and close_odds > 1.0 and not (row.get("clv") or "").strip():
            clv = (taken / close_odds) - 1.0
            row["clv"] = f"{clv:.4f}"

        current_res = (row.get("result") or "").strip().lower()
        if not current_res:
            res = settle_pick_result(row, scores)
            if res and taken:
                row["result"] = res
                if res == "won":
                    pnl = taken - 1.0
                elif res == "lost":
                    pnl = -1.0
                else:
                    pnl = 0.0
                row["pnl"] = f"{pnl:.2f}"
                settled_cnt += 1

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return {"rows": len(rows), "closed": closed_cnt, "settled": settled_cnt}


def save_daily_picks_safely(json_path: Path, new_payload: dict[str, Any], min_lead_minutes: int = 5) -> int:
    prev = None
    if json_path.exists():
        try:
            prev = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            prev = None

    filtered = filter_fresh_picks(
        new_payload,
        min_lead_minutes=min_lead_minutes,
        keep_previous_on_empty=True,
        previous_payload=prev,
    )
    json_path.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(filtered.get("matches") or [])
