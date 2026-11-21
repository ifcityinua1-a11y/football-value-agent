"""Збірка матчевого xG з shot-level даних 11footy (fm-devlab/11footy-dataset).

Кожен zip містить matches.csv, teams.csv і shots.csv з per-shot xg.
Агрегуємо xG по (матч, команда) і мапимо назви команд на формат
football-data.co.uk, щоб джойнити з лінією букмекерів.
"""

import glob
import os
import zipfile

import pandas as pd

from config import DATA_DIR, XG_SOURCES

# football-data -> 11footy
NAME_MAP = {
    # EPL
    "Bournemouth": "AFC Bournemouth",
    "Brighton": "Brighton & Hove Albion",
    "Cardiff": "Cardiff City",
    "Huddersfield": "Huddersfield Town",
    "Ipswich": "Ipswich Town",
    "Leeds": "Leeds United",
    "Leicester": "Leicester City",
    "Man City": "Manchester City",
    "Man United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Norwich": "Norwich City",
    "Nott'm Forest": "Nottingham Forest",
    "Tottenham": "Tottenham Hotspur",
    "West Brom": "West Bromwich Albion",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
    "Luton": "Luton Town",
    # La Liga
    "Alaves": "Alavés",
    "Almeria": "Almería",
    "Ath Bilbao": "Athletic Club",
    "Ath Madrid": "Atlético Madrid",
    "Betis": "Real Betis",
    "Cadiz": "Cádiz",
    "Celta": "Celta Vigo",
    "Espanol": "Espanyol",
    "Leganes": "Leganés",
    "Malaga": "Málaga",
    "Sociedad": "Real Sociedad",
    "Valladolid": "Real Valladolid",
    "Vallecano": "Rayo Vallecano",
    # Bundesliga
    "Augsburg": "FC Augsburg",
    "Bielefeld": "Arminia Bielefeld",
    "Bochum": "VfL Bochum",
    "Darmstadt": "SV Darmstadt 98",
    "Dortmund": "Borussia Dortmund",
    "Ein Frankfurt": "Eintracht Frankfurt",
    "FC Koln": "FC Cologne",
    "Fortuna Dusseldorf": "Fortuna Düsseldorf",
    "Freiburg": "SC Freiburg",
    "Greuther Furth": "SpVgg Greuther Fürth",
    "Hannover": "Hannover 96",
    "Heidenheim": "1. FC Heidenheim 1846",
    "Hertha": "Hertha Berlin",
    "Hoffenheim": "TSG Hoffenheim",
    "Leverkusen": "Bayer Leverkusen",
    "M'gladbach": "Borussia Mönchengladbach",
    "Nurnberg": "1. FC Nürnberg",
    "Paderborn": "SC Paderborn 07",
    "St Pauli": "St. Pauli",
    "Stuttgart": "VfB Stuttgart",
    "Union Berlin": "1. FC Union Berlin",
    "Wolfsburg": "VfL Wolfsburg",
    # Serie A
    "Inter": "Internazionale",
    "Milan": "AC Milan",
    "Roma": "AS Roma",
    "Spal": "SPAL",
    "Verona": "Hellas Verona",
    # Ligue 1
    "Clermont": "Clermont Foot",
    "St Etienne": "Saint-Étienne",
    "Amiens": "SC Amiens",
    "Auxerre": "AJ Auxerre",
    "Dijon": "Dijon FCO",
    "Le Havre": "Le Havre AC",
    "Monaco": "AS Monaco",
    "Paris SG": "Paris Saint-Germain",
    "Reims": "Stade de Reims",
    "Rennes": "Stade Rennais",
    "Saint Etienne": "Saint-Étienne",
}

OUT = "xg_matches.csv"


def build_league(league, zip_path):
    z = zipfile.ZipFile(zip_path)
    matches = pd.read_csv(z.open("matches.csv"), low_memory=False)
    teams = pd.read_csv(z.open("teams.csv"))
    shots = pd.read_csv(z.open("shots.csv"), usecols=["match_id", "team_id", "xg"], low_memory=False)

    matches = matches[matches.status == "played"].copy()
    tname = dict(zip(teams.team_id, teams["name"]))

    agg = (shots.dropna(subset=["xg"])
           .groupby(["match_id", "team_id"]).xg.sum()
           .unstack(fill_value=0.0))

    rows = []
    for m in matches.itertuples():
        if m.match_id not in agg.index:
            continue
        xh = agg.loc[m.match_id].get(m.home_team_id, 0.0)
        xa = agg.loc[m.match_id].get(m.away_team_id, 0.0)
        rows.append({
            "league": league,
            "date": m.local_date,
            "home": tname.get(m.home_team_id),
            "away": tname.get(m.away_team_id),
            "xg_home": float(xh), "xg_away": float(xa),
        })
    return pd.DataFrame(rows)


def main():
    frames = []
    for league, src in XG_SOURCES.items():
        zips = glob.glob(f"xg_raw/{src}.csv.zip")
        if not zips:
            print("нема zip для", league)
            continue
        df = build_league(league, zips[0])
        frames.append(df)
        print(league, len(df), "матчів з xG")
    xg = pd.concat(frames, ignore_index=True)

    reverse = {v: k for k, v in NAME_MAP.items()}
    xg["home_fd"] = xg.home.map(lambda n: reverse.get(n, n))
    xg["away_fd"] = xg.away.map(lambda n: reverse.get(n, n))

    xg.to_csv(OUT, index=False)
    print("saved", OUT, len(xg))

    # звіт про невідповідності назв
    import pandas as pd2
    unmapped = set()
    for league in XG_SOURCES:
        names = set()
        for p in glob.glob(os.path.join(DATA_DIR, f"{league}_*.csv")):
            try:
                df = pd.read_csv(p, usecols=["HomeTeam", "AwayTeam"])
            except ValueError:
                continue
            names |= set(df.HomeTeam.dropna()) | set(df.AwayTeam.dropna())
        sub = xg[xg.league == league]
        have = set(sub.home_fd) | set(sub.away_fd)
        unmapped |= (have - names)
    print("назви xG без пари в football-data:", sorted(unmapped) or "нема")


if __name__ == "__main__":
    main()
