"""Modèle : LightGBM LambdaRank -> scores de force -> Plackett-Luce / Monte-Carlo -> probabilités.

1. Un classeur LambdaRank (un groupe = une course) donne un score de force par pilote.
2. Une simulation Monte-Carlo (astuce de Gumbel = tirage Plackett-Luce) transforme ces scores
   en probabilités de victoire et de podium, avec une probabilité d'abandon par pilote.
3. Une température unique (calibration) est ajustée sur des prédictions *walk-forward*
   pour que les probabilités finales soient bien calibrées.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import ndcg_score

from features import FEATURES

EVAL_VERSION = 1          # à incrémenter si le modèle ou les variables changent (invalide le cache d'évaluation)
MIN_TRAIN_RACES = 30
WIN_FLOOR = 0.002         # plancher de probabilité pour le log-loss
T_GRID = np.exp(np.linspace(np.log(0.12), np.log(4.0), 40))


# --------------------------------------------------------------------------- entraînement
def relevance(finish_order) -> np.ndarray:
    """Pertinence graduée : plus la place est bonne, plus la pertinence est forte."""
    o = np.asarray(finish_order, float)
    rel = np.zeros(len(o), dtype=int)
    for limit, value in ((10, 1), (6, 2), (3, 3), (2, 4), (1, 5)):
        rel[o <= limit] = value
    return rel


def make_ranker() -> lgb.LGBMRanker:
    # Petits arbres et forte régularisation : on n'a que quelques milliers de lignes (~20 pilotes x ~24 courses
    # par saison). Avec 15 feuilles / 220 arbres le modèle sur-apprenait nettement lors des essais.
    return lgb.LGBMRanker(
        objective="lambdarank", n_estimators=120, learning_rate=0.04, num_leaves=4,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_lambda=5.0, lambdarank_truncation_level=10, label_gain=[0, 1, 3, 7, 15, 31],
        random_state=42, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1,
    )


def fit_ranker(train: pd.DataFrame) -> lgb.LGBMRanker:
    train = train.sort_values(["season", "round"], kind="stable")
    groups = train.groupby(["season", "round"], sort=True).size().to_numpy()
    model = make_ranker()
    model.fit(train[FEATURES], relevance(train["finish_order"]), group=groups)
    return model


def dnf_prior(train: pd.DataFrame) -> float:
    return float(1.0 - train["finished"].astype(float).mean())


def dnf_probs(rows: pd.DataFrame, prior: float) -> np.ndarray:
    drv = rows["drv_dnf_rate"].fillna(prior).to_numpy(float)
    team = rows["team_dnf_rate"].fillna(prior).to_numpy(float)
    return np.clip(0.4 * drv + 0.4 * team + 0.2 * prior, 0.02, 0.40)


# --------------------------------------------------------------------------- simulation
def simulate(scores: np.ndarray, p_dnf: np.ndarray, temperature: float,
             n_sims: int = 20000, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Retourne (P(victoire), P(top 3)) par pilote.

    Ordre Plackett-Luce : trier score/T + bruit de Gumbel. Un pilote qui abandonne finit derrière tous
    ceux qui finissent et ne peut ni gagner ni monter sur le podium.
    """
    rng = np.random.default_rng(seed)
    n = len(scores)
    keys = scores[None, :] / temperature + rng.gumbel(size=(n_sims, n))
    dnf = rng.random((n_sims, n)) < p_dnf[None, :]
    keys = np.where(dnf, -1e9, keys)
    order = np.argsort(-keys, axis=1)[:, :3]
    rows = np.arange(n_sims)[:, None]
    alive = ~dnf[rows, order]
    p_win = np.bincount(order[:, 0][alive[:, 0]], minlength=n) / n_sims
    top = order[alive]
    p_top3 = np.bincount(top, minlength=n) / n_sims
    return p_win, p_top3


def fit_temperature(records: list[dict], score_key: str, n_sims: int = 2000) -> float:
    """Température qui minimise le log-loss du vainqueur (nombres aléatoires communs -> objectif lisse)."""
    prepared = []
    for i, r in enumerate(records):
        win_idx = np.flatnonzero(r["finish_order"] == 1)
        if len(win_idx) != 1:
            continue
        rng = np.random.default_rng(1000 + i)
        n = len(r["finish_order"])
        prepared.append((r[score_key], rng.gumbel(size=(n_sims, n)),
                         rng.random((n_sims, n)) < r["p_dnf"][None, :], int(win_idx[0])))
    best_t, best_loss = 1.0, np.inf
    for t in T_GRID:
        loss = 0.0
        for scores, gumbel, dnf, w in prepared:
            keys = np.where(dnf, -1e9, scores[None, :] / t + gumbel)
            p = np.mean(keys.argmax(axis=1) == w)
            loss -= np.log(max(p, WIN_FLOOR))
        loss /= len(prepared)
        if loss < best_loss:
            best_t, best_loss = float(t), loss
    return best_t


# --------------------------------------------------------------------------- évaluation walk-forward
def walk_forward(feat: pd.DataFrame, min_train: int = MIN_TRAIN_RACES, refit_every: int = 4,
                 progress=None) -> list[dict]:
    """Pour chaque course N : entraînement sur les courses < N uniquement, prédiction de la course N."""
    done = feat[feat["has_result"]]
    keys = sorted(done["race_key"].unique())
    records, model, prior, last_fit = [], None, 0.12, -10**9
    for idx, key in enumerate(keys):
        if idx < min_train:
            continue
        if model is None or idx - last_fit >= refit_every:
            train = done[done["race_key"] < key]
            model, prior, last_fit = fit_ranker(train), dnf_prior(train), idx
        rows = done[done["race_key"] == key]
        records.append({
            "race_key": int(key),
            "score": model.predict(rows[FEATURES]),
            "grid_score": -rows["grid"].to_numpy(float),
            "grid": rows["grid"].to_numpy(float),
            "finish_order": rows["finish_order"].to_numpy(float),
            "p_dnf": dnf_probs(rows, prior),
        })
        if progress and idx % 5 == 0:
            progress(f"Évaluation walk-forward : course {idx + 1}/{len(keys)}", idx / len(keys))
    return records


def _metrics(records: list[dict], score_key: str, temperature: float) -> dict:
    n_races = ll = brier_w = brier_3 = acc = overlap = ndcg = 0.0
    n_driver_races = 0
    preds_win, obs_win = [], []
    for i, r in enumerate(records):
        win_idx = np.flatnonzero(r["finish_order"] == 1)
        if len(win_idx) != 1:
            continue
        w = int(win_idx[0])
        pw, p3 = simulate(r[score_key], r["p_dnf"], temperature, n_sims=4000, seed=500 + i)
        y_w = (r["finish_order"] == 1).astype(float)
        y_3 = (r["finish_order"] <= 3).astype(float)
        n_races += 1
        ll += -np.log(max(pw[w], WIN_FLOOR))
        brier_w += float(((pw - y_w) ** 2).sum())
        brier_3 += float(((p3 - y_3) ** 2).sum())
        n_driver_races += len(pw)
        acc += float(np.argmax(pw) == w)
        overlap += len(set(np.argsort(-p3)[:3]) & set(np.flatnonzero(y_3))) / 3.0
        ndcg += ndcg_score(relevance(r["finish_order"])[None, :], r[score_key][None, :], k=3)
        preds_win.append(pw)
        obs_win.append(y_w)
    pw_all, y_all = np.concatenate(preds_win), np.concatenate(obs_win)
    bins = [0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0001]
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pw_all >= lo) & (pw_all < hi)
        if m.sum():
            calib.append({"range": f"{lo * 100:.0f}-{min(hi, 1) * 100:.0f} %", "n": int(m.sum()),
                          "predicted": float(pw_all[m].mean()), "observed": float(y_all[m].mean())})
    return {
        "winner_accuracy": acc / n_races, "winner_logloss": ll / n_races,
        "winner_brier": brier_w / n_races, "podium_brier": brier_3 / n_driver_races,
        "podium_overlap": overlap / n_races, "ndcg_at_3": ndcg / n_races,
        "temperature": temperature, "calibration": calib,
    }


def evaluate(records: list[dict]) -> dict:
    """Modèle vs baseline « la grille décide » (même procédure de calibration pour les deux)."""
    t_model = fit_temperature(records, "score")
    t_grid = fit_temperature(records, "grid_score")
    model = _metrics(records, "score", t_model)
    grid = _metrics(records, "grid_score", t_grid)
    valid = [r for r in records if (r["finish_order"] == 1).sum() == 1]
    pole_acc = float(np.mean([r["grid"][r["finish_order"] == 1][0] == 1 for r in valid]))
    grid["winner_accuracy_pole"] = pole_acc
    # top 3 de la baseline : les 3 premiers de la grille
    grid["podium_overlap"] = float(np.mean([
        len(set(np.argsort(r["grid"])[:3]) & set(np.flatnonzero(r["finish_order"] <= 3))) / 3.0
        for r in valid]))
    keys = [r["race_key"] for r in records]
    return {
        "n_races": len(valid), "first_race": min(keys), "last_race": max(keys),
        "model": model, "baseline_grid": grid, "temperature": t_model,
    }
