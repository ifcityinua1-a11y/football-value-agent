"""Пошук value-ставок: порівняння ймовірностей моделі з лінією букмекера."""

import numpy as np

from config import EDGE_THRESHOLD, MAX_EDGE, MAX_ODDS


def implied_probs(oh, od, oa):
    """Прибираємо маржу букмекера пропорційним нормуванням."""
    inv = [1 / oh, 1 / od, 1 / oa]
    s = sum(inv)
    return [x / s for x in inv]


def edge(p_model, odds):
    return p_model * odds - 1.0


def blend(pred, mkt, w):
    """Ensemble: p = (1-w)*модель + w*ринок (de-vig).

    mkt = (p_home, p_draw, p_away, p_over25, p_under25) ринку; OU блендиться
    лише за наявності ринкових тоталів. w=0 — чиста модель.
    """
    if w <= 0 or mkt is None:
        return pred
    ih, id_, ia, po, pu = mkt
    if ih is None or np.isnan(ih):
        return pred
    p = dict(pred)
    for k, m in (("p_home", ih), ("p_draw", id_), ("p_away", ia)):
        p[k] = (1 - w) * pred[k] + w * m
    if po is not None and not np.isnan(po):
        p["p_over25"] = (1 - w) * pred["p_over25"] + w * po
        p["p_under25"] = (1 - w) * pred["p_under25"] + w * pu
    return p


def evaluate_match(pred, hda, ou=None, threshold=EDGE_THRESHOLD,
                   max_edge=MAX_EDGE, max_odds=MAX_ODDS):
    """Повертає список value-ставок для матчу (може бути порожнім).

    hda = (odds_1, odds_X, odds_2); ou = (odds_over25, odds_under25) | None.
    Кандидати — 1X2 і, за наявності коефіцієнтів, O/U 2.5; береться максимум
    одна ставка на матч (найкращий edge).

    max_edge відсікає підозріливо великі розбіжності: вони майже завжди
    означають помилку моделі, а не реальну цінність.
    """
    cands = [("H", pred["p_home"], hda[0]),
             ("D", pred["p_draw"], hda[1]),
             ("A", pred["p_away"], hda[2])]
    if ou is not None:
        cands += [("O25", pred["p_over25"], ou[0]),
                  ("U25", pred["p_under25"], ou[1])]
    bets = []
    for sel, p, odds in cands:
        if odds is None or odds <= 1 or odds > max_odds:
            continue
        e = edge(p, odds)
        if threshold <= e <= max_edge:
            bets.append({"selection": sel, "p_model": p, "odds": odds, "edge": e})
    bets.sort(key=lambda b: -b["edge"])
    return bets[:1]  # максимум одна ставка на матч
