"""Модель Dixon-Coles: атаки/оборони команд + домашня перевага + поправка rho.

Ймовірність голів ~ Пуассон, поправка Dixon-Coles для низьких рахунків,
експоненційне затухання ваги старих матчів.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from config import MAX_GOALS, XI


def _tau(x, y, lam, mu, rho):
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


def _poisson_pmf(k, lam):
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))



class DixonColes:
    def __init__(self, xi=XI, max_goals=MAX_GOALS):
        self.xi = xi
        self.max_goals = max_goals
        self.teams_ = []
        self.params_ = None

    def fit(self, df, tau=True):
        self.tau_ = tau
        teams = sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))
        self.teams_ = teams
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        home = df["HomeTeam"].map(idx).to_numpy()
        away = df["AwayTeam"].map(idx).to_numpy()
        hg = df["FTHG"].to_numpy(float)
        ag = df["FTAG"].to_numpy(float)
        days = df["days_ago"].to_numpy(float)
        w = np.exp(-self.xi * days)
        w = w / w.mean()

        ks = np.arange(self.max_goals + 1)
        def unpack(p):
            att_raw = p[:n]
            att = att_raw - att_raw.mean()
            deff = p[n:2 * n]
            gamma = p[2 * n]
            rho = p[2 * n + 1]
            return att, deff, gamma, rho, att_raw

        def neg_ll(p):
            att, deff, gamma, rho, att_raw = unpack(p)
            lam = np.exp(np.clip(att[home] + deff[away] + gamma, -6, 4))
            mu = np.exp(np.clip(att[away] + deff[home], -6, 4))

            def safe_tau(x, y):
                t = np.ones_like(lam)
                m00 = (x == 0) & (y == 0)
                m01 = (x == 0) & (y == 1)
                m10 = (x == 1) & (y == 0)
                m11 = (x == 1) & (y == 1)
                t[m00] = 1 - lam[m00] * mu[m00] * rho
                t[m01] = 1 + lam[m01] * rho
                t[m10] = 1 + mu[m10] * rho
                t[m11] = 1 - rho
                return np.clip(t, 1e-10, None)

            ll = hg * np.log(lam) - lam + ag * np.log(mu) - mu
            if "apply_tau" in df:
                tau_mask = df["apply_tau"].to_numpy()
            else:
                tau_mask = np.ones(len(df)) if self.tau_ else np.zeros(len(df))
            if tau_mask.any():
                ll = ll + tau_mask * np.log(safe_tau(hg.astype(int), ag.astype(int)))
            ll = ll * w
            penalty = 1e4 * (att_raw.sum()) ** 2
            return -ll.sum() + penalty

        p0 = np.zeros(2 * n + 2)
        p0[2 * n] = 0.25
        bounds = [(-2.0, 2.0)] * (2 * n) + [(0.05, 0.8), (-0.2, 0.2)]
        res = minimize(neg_ll, p0, method="L-BFGS-B", bounds=bounds)
        if not np.all(np.isfinite(res.x)):
            res = minimize(neg_ll, p0, method="Nelder-Mead",
                           options={"maxiter": 4000, "fatol": 1e-6})
        self.params_ = res.x
        att, deff, gamma, rho, _ = unpack(res.x)
        self.attack_ = dict(zip(teams, att))
        self.defense_ = dict(zip(teams, deff))
        self.home_adv_ = gamma
        self.rho_ = rho
        return self

    def _lam_mu(self, home, away):
        att = self.attack_.get(home, 0.0)
        deff_h = self.defense_.get(home, 0.0)
        att_a = self.attack_.get(away, 0.0)
        deff_a = self.defense_.get(away, 0.0)
        lam = float(np.exp(att + deff_a + self.home_adv_))
        mu = float(np.exp(att_a + deff_h))
        return lam, mu

    def score_matrix(self, home, away):
        lam, mu = self._lam_mu(home, away)
        ks = np.arange(self.max_goals + 1)
        ph = _poisson_pmf(ks, lam)
        pa = _poisson_pmf(ks, mu)
        m = np.outer(ph, pa)
        if self.tau_:
            rho = self.rho_
            m[0, 0] *= 1 - lam * mu * rho
            m[0, 1] *= 1 + lam * rho
            m[1, 0] *= 1 + mu * rho
            m[1, 1] *= 1 - rho
        s = m.sum()
        return m / s if s > 0 else m

    def predict(self, home, away):
        m = self.score_matrix(home, away)
        ks = np.arange(self.max_goals + 1)
        p_home = float(np.tril(m, -1).sum())
        p_draw = float(np.trace(m))
        p_away = float(np.triu(m, 1).sum())
        total = np.add.outer(ks, ks)
        p_over25 = float(m[total >= 3].sum())
        p_btts = float(m[1:, 1:].sum())
        return {
            "home": home, "away": away,
            "lambda": self._lam_mu(home, away)[0],
            "mu": self._lam_mu(home, away)[1],
            "p_home": p_home, "p_draw": p_draw, "p_away": p_away,
            "p_over25": p_over25, "p_under25": 1 - p_over25,
            "p_btts": p_btts,
        }
