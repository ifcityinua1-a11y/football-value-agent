"""Конфігурація агента value-ставок."""

LEAGUES = {
    "E0": "England Premier League",
    "SP1": "Spain La Liga",
    "D1": "Germany Bundesliga",
    "I1": "Italy Serie A",
    "F1": "France Ligue 1",
    "E1": "England Championship",
    "SP2": "Spain Segunda",
    "D2": "Germany 2.Bundesliga",
    "I2": "Italy Serie B",
    "F2": "France Ligue 2",
    "SC0": "Scotland Premiership",
}

# Портфель після порівняння у бектесті: топ-4 з xG + E1/SP2 (goals-only).
# УВАГА: відбір зроблений за результатами того самого бектесту (data snooping) —
# реальний edge на майбутніх даних буде нижчим за бектестовий.
EXCLUDED_LEAGUES = ["F1", "F2", "I2", "D2", "SC0"]

# Ліги з xG у 11footy (кодування 11footy -> football-data)
XG_SOURCES = {
    "E0": "england.premier-league",
    "SP1": "spain.la-liga",
    "D1": "germany.bundesliga",
    "I1": "italy.serie-a",
    "F1": "france.ligue-1",
}

# Режим xG (дані 11footy, shot-level):
#   "only"  — модель навчається на xG (найкращий результат у бектесті)
#   "joint" — спільний фіт на голах + xG
#   "off"   — тільки голи (базова модель)
XG_MODE = "only"

# Ensemble «модель + ринок»: фінальна ймовірність = (1-w)*модель + w*ринок (de-vig).
# w=0 — чиста модель. Ринок беремо з найгостріших джерел за пріоритетом.
ENSEMBLE_W = 0.0
MARKET_SOURCES = ["PS", "Avg", "B365", "Max"]

# Isotonic-калібрування ймовірностей на out-of-sample передісторії.
# У бектесті 2022-2025 не покращило ROI (трохи погіршило) — вимкнено.
CALIBRATE = False
MIN_CALIB = 300      # мін. матчевих прогнозів у калібрувальному наборі

# Джерело коефіцієнтів, за яким приймається рішення про ставку (B365/Avg/Max/PS).
# У бектесті для кожної ставки все одно записуються ціни ВСІХ джерел + closings,
# тому «де насправді вигідніше ставити» можна порахувати офлайн.
BET_SOURCE = "B365"
BET_OU = True         # чи розглядати ринок O/U 2.5 поряд із 1X2

# Нішові ліги (football-data.co.uk) для пошуку edge на слабкій лінії.
# УВАГА: у football-data.co.uk є ЛИШЕ ці європейські ліги; календарні чемпіонати
# (Норвегія, Швеція, Бразилія, Китай, Данія тощо) доступні в new/{CODE}.csv
# але тільки із закриваючими коефіцієнтами — для бектесту value-ставок непридатні.
NICHE_LEAGUES = {
    "E2": "England League One",
    "E3": "England League Two",
    "EC": "England Conference",
    "SC1": "Scotland League One",
    "SC2": "Scotland League Two",
    "SC3": "Scotland Highland/Lowland",
    "N1": "Netherlands Eredivisie",
    "B1": "Belgium Pro League",
    "P1": "Portugal Primeira Liga",
    "T1": "Turkey Super Lig",
    "G1": "Greece Super League",
}

# Сезони у форматі football-data.co.uk (рік початку)
TRAIN_SEASONS = ["1819", "1920", "2021", "2122"]
TEST_SEASONS = ["2223", "2324", "2425", "2526"]  # 2526 — чистий out-of-sample

# Модель
XI = 0.0022          # швидкість затухання ваги старих матчів (на день)
MAX_GOALS = 10       # глибина матриці рахунків
MIN_HISTORY_MATCHES = 200  # мін. матчів у вікні тренування

# Стратегія
EDGE_THRESHOLD = 0.05      # ставимо тільки якщо model_p * odds - 1 >= 5%
MAX_EDGE = 0.12            # edge вище цього = підозра на помилку моделі, пропуск
MAX_ODDS = 6.0             # не ставимо на коефіцієнти вище (найшумніша зона)
STAKE_FRACTION = 0.01      # flat: 1% банку на ставку
START_BANK = 1000.0
REFIT_DAYS = 21            # період переобучення моделі
TRAIN_WINDOW_DAYS = 1100   # вікно тренування (~3 сезони)

DATA_DIR = "data"
