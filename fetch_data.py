"""Завантаження історичних CSV з football-data.co.uk."""

import os
import requests

from config import (DATA_DIR, LEAGUES, NICHE_LEAGUES, TRAIN_SEASONS,
                    TEST_SEASONS)

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"


def fetch_all():
    os.makedirs(DATA_DIR, exist_ok=True)
    leagues = {**LEAGUES, **NICHE_LEAGUES}
    # для нішових ліг історія з 1920 (раніше лінія ще бідніша, а моделі треба вікно)
    seasons = TRAIN_SEASONS + TEST_SEASONS
    for league in leagues:
        for season in seasons:
            path = os.path.join(DATA_DIR, f"{league}_{season}.csv")
            if os.path.exists(path) and os.path.getsize(path) > 1000:
                continue
            url = BASE_URL.format(season=season, league=league)
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                f.write(r.content)
            print(f"OK  {league} {season}  {len(r.content)} bytes")


if __name__ == "__main__":
    fetch_all()
