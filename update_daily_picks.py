from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pipeline_guards import save_daily_picks_safely

DAILY_PICKS_PATH = Path("daily_picks.json")
MIN_LEAD_MINUTES = 5


def main() -> None:
    if not DAILY_PICKS_PATH.exists():
        print("daily_picks.json не знайдено — нічого не змінюємо.")
        return

    raw_text = DAILY_PICKS_PATH.read_text(encoding="utf-8")
    payload = json.loads(raw_text)

    if not isinstance(payload, dict):
        print("Неочікуваний формат daily_picks.json — пропущено.")
        return

    payload.setdefault("generated_at", datetime.now(timezone.utc).isoformat())
    kept = save_daily_picks_safely(
        DAILY_PICKS_PATH,
        payload,
        min_lead_minutes=MIN_LEAD_MINUTES,
    )
    print(f"OK: у daily_picks.json залишилось актуальних матчів: {kept}")


if __name__ == "__main__":
    main()
