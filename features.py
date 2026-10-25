"""Construction des variables, course par course, sans fuite de données.

Règle d'or : les variables d'une course R n'utilisent que
  - les résultats des courses strictement antérieures à R,
  - les qualifications / la grille de R (connues avant le départ).
Les résultats de R ne servent qu'à mettre à jour l'état APRÈS avoir produit les variables de R.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

ALPHA = 0.25          # lissage exponentiel de la forme
ELO_K = 32.0
NEUTRAL_POS = 10.5    # position moyenne d'un plateau de 20 voitures
NEUTRAL_GAP = 1.0     # écart moyen (%) en qualifications d'une écurie "moyenne"

FEATURES = [
    # qualifications / grille
    "grid", "quali_pos", "quali_gap_pct", "grid_minus_quali", "front_row",
    "grid_vs_teammate", "quali_gap_vs_teammate",
    # forme du pilote
    "drv_ewma_finish", "drv_ewma_pts", "drv_dnf_rate", "drv_win_rate", "drv_gain_avg",
    "drv_elo", "elo_rel", "drv_races", "drv_season_avg_finish", "form_rank",
    "drv_circuit_avg_finish", "drv_circuit_n",
    # forme de l'écurie
    "team_ewma_finish", "team_ewma_gap", "team_dnf_rate", "team_season_avg_finish",
    "drv_vs_team_finish", "team_pace_rank",
    # championnat
    "champ_rank", "champ_pts_share", "team_pts_share", "round_no",
    # circuit
    "circ_grid_corr", "circ_volatility", "circ_dnf_rate", "circ_n",
]

FEATURE_LABELS = {
    "grid": "Position sur la grille",
    "quali_pos": "Position en qualifications",
    "quali_gap_pct": "Écart au poleman",
    "grid_minus_quali": "Pénalité de grille",
    "front_row": "Première ligne",
    "grid_vs_teammate": "Grille vs coéquipier",
    "quali_gap_vs_teammate": "Écart quali vs coéquipier",
    "drv_ewma_finish": "Forme récente (arrivées)",
    "drv_ewma_pts": "Forme récente (points)",
    "drv_dnf_rate": "Taux d'abandon du pilote",
    "drv_win_rate": "Victoires récentes",
    "drv_gain_avg": "Places gagnées en course",
    "drv_elo": "Niveau Elo du pilote",
    "elo_rel": "Elo vs le plateau",
    "drv_races": "Expérience (courses)",
    "drv_season_avg_finish": "Arrivée moyenne cette saison",
    "form_rank": "Rang de forme",
    "drv_circuit_avg_finish": "Historique sur ce circuit",
    "drv_circuit_n": "Courses sur ce circuit",
    "team_ewma_finish": "Forme de l'écurie (arrivées)",
    "team_ewma_gap": "Vitesse de l'écurie en quali",
    "team_dnf_rate": "Fiabilité de l'écurie",
    "team_season_avg_finish": "Arrivée moyenne de l'écurie",
    "drv_vs_team_finish": "Pilote vs écurie",
    "team_pace_rank": "Rang de vitesse de l'écurie",
    "champ_rank": "Rang au championnat",
    "champ_pts_share": "Points au championnat",
    "team_pts_share": "Points de l'écurie",
    "round_no": "Avancement de la saison",
    "circ_grid_corr": "Importance de la grille ici",
    "circ_volatility": "Imprévisibilité du circuit",
    "circ_dnf_rate": "Abandons sur ce circuit",
    "circ_n": "Éditions connues du circuit",
}


def format_feature(name: str, v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/d"
    if name in ("grid", "quali_pos", "champ_rank"):
        return f"P{int(v)}"
    if name == "quali_gap_pct":
        return f"+{v:.2f} %"
    if name == "quali_gap_vs_teammate":
        return f"{v:+.2f} %"
    if name in ("grid_minus_quali", "grid_vs_teammate", "drv_gain_avg"):
        return f"{v:+.1f}"
    if name == "front_row":
        return "oui" if v else "non"
    if name in ("drv_dnf_rate", "team_dnf_rate", "circ_dnf_rate", "drv_win_rate",
                "champ_pts_share", "team_pts_share"):
        return f"{v * 100:.0f} %"
    if name in ("drv_elo", "elo_rel"):
        return f"{v:+.0f}" if name == "elo_rel" else f"{v:.0f}"
    if name in ("drv_races", "drv_circuit_n", "circ_n", "round_no", "form_rank", "team_pace_rank"):
        return f"{int(v)}"
    return f"{v:.2f}"


# --------------------------------------------------------------------------- état
def _new_driver():
    return {"ewma_finish": np.nan, "ewma_pts": np.nan, "dnf": deque(maxlen=10),
            "gain": deque(maxlen=10), "win": deque(maxlen=20), "elo": 1500.0, "n": 0,
            "season_pos": [], "circuit": defaultdict(list)}


def _new_team():
    return {"ewma_finish": np.nan, "ewma_gap": np.nan, "dnf": deque(maxlen=20), "season_pos": []}


def _mean(seq) -> float:
    return float(np.mean(seq)) if len(seq) else np.nan


def _ew(prev: float, x: float) -> float:
    return x if np.isnan(prev) else ALPHA * x + (1 - ALPHA) * prev


def _season_reset(drv: dict, team: dict) -> None:
    """Nouvelle saison : les voitures changent (parfois toute la réglementation), on atténue le passé."""
    for d in drv.values():
        d["elo"] = 1500.0 + 0.75 * (d["elo"] - 1500.0)
        if not np.isnan(d["ewma_finish"]):
            d["ewma_finish"] = 0.7 * d["ewma_finish"] + 0.3 * NEUTRAL_POS
        d["season_pos"] = []
    for t in team.values():
        if not np.isnan(t["ewma_finish"]):
            t["ewma_finish"] = 0.5 * t["ewma_finish"] + 0.5 * NEUTRAL_POS
        if not np.isnan(t["ewma_gap"]):
            t["ewma_gap"] = 0.5 * t["ewma_gap"] + 0.5 * NEUTRAL_GAP
        t["season_pos"] = []


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return np.nan
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------- variables dérivées de la grille
def recompute_grid_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recalcule les variables qui dépendent de `grid` (utile quand on corrige la grille après pénalités)."""
    df = df.copy()
    df["grid_minus_quali"] = df["grid"] - df["quali_pos"]
    df["front_row"] = (df["grid"] <= 2).astype(float)
    s = df.groupby("constructor_id")["grid"]
    others = (s.transform("sum") - df["grid"]) / (s.transform("count") - 1).replace(0, np.nan)
    df["grid_vs_teammate"] = df["grid"] - others
    return df


# --------------------------------------------------------------------------- construction
def build_features(master: pd.DataFrame) -> pd.DataFrame:
    master = master.sort_values(["season", "round"], kind="stable").reset_index(drop=True)
    drv: dict = defaultdict(_new_driver)
    team: dict = defaultdict(_new_team)
    circuits: dict = defaultdict(list)
    pts_d: dict = defaultdict(float)
    pts_t: dict = defaultdict(float)
    season_cur = None
    races_done = 0
    blocks = []

    for (season, rnd), g in master.groupby(["season", "round"], sort=True):
        if season != season_cur:
            if season_cur is not None:
                _season_reset(drv, team)
            pts_d.clear()
            pts_t.clear()
            races_done = 0
            season_cur = season

        g = g.copy()
        n = len(g)
        grid = g["grid"].to_numpy(float)
        if np.isnan(grid).any():  # départ des stands : derrière tout le monde
            grid = np.where(np.isnan(grid), (np.nanmax(grid) if not np.isnan(grid).all() else n) + 1, grid)
        g["grid"] = grid
        g["quali_pos"] = g["quali_pos"].fillna(g["grid"])

        circuit = g["circuit_id"].iloc[0]
        hist = circuits[circuit][-5:]
        leader_d = max(pts_d.values(), default=0.0)
        leader_t = max(pts_t.values(), default=0.0)
        ranked = sorted(pts_d.values(), reverse=True)

        feats = []
        for r in g.itertuples(index=False):
            d, t = drv[r.driver_id], team[r.constructor_id]
            pts = pts_d.get(r.driver_id, 0.0)
            feats.append({
                "drv_ewma_finish": d["ewma_finish"], "drv_ewma_pts": d["ewma_pts"],
                "drv_dnf_rate": _mean(d["dnf"]), "drv_win_rate": _mean(d["win"]),
                "drv_gain_avg": _mean(d["gain"]), "drv_elo": d["elo"], "drv_races": d["n"],
                "drv_season_avg_finish": _mean(d["season_pos"]),
                "drv_circuit_avg_finish": _mean(d["circuit"][circuit]),
                "drv_circuit_n": len(d["circuit"][circuit]),
                "team_ewma_finish": t["ewma_finish"], "team_ewma_gap": t["ewma_gap"],
                "team_dnf_rate": _mean(t["dnf"]), "team_season_avg_finish": _mean(t["season_pos"]),
                "drv_vs_team_finish": d["ewma_finish"] - t["ewma_finish"],
                "champ_rank": (1 + sum(p > pts for p in ranked)) if races_done else np.nan,
                "champ_pts_share": (pts / leader_d) if leader_d > 0 else np.nan,
                "team_pts_share": (pts_t.get(r.constructor_id, 0.0) / leader_t) if leader_t > 0 else np.nan,
                "round_no": rnd,
                "circ_grid_corr": _mean([h["corr"] for h in hist if not np.isnan(h["corr"])]),
                "circ_volatility": _mean([h["vol"] for h in hist]),
                "circ_dnf_rate": _mean([h["dnf"] for h in hist]),
                "circ_n": len(circuits[circuit]),
            })
        g = pd.concat([g.reset_index(drop=True), pd.DataFrame(feats)], axis=1)

        # variables relatives au plateau et au coéquipier
        g["elo_rel"] = g["drv_elo"] - g["drv_elo"].mean()
        g["form_rank"] = g["drv_ewma_finish"].rank(method="min")
        g["team_pace_rank"] = g["team_ewma_gap"].rank(method="min")
        s = g.groupby("constructor_id")["quali_gap_pct"]
        others = (s.transform("sum") - g["quali_gap_pct"]) / (s.transform("count") - 1).replace(0, np.nan)
        g["quali_gap_vs_teammate"] = g["quali_gap_pct"] - others
        g = recompute_grid_features(g)
        blocks.append(g)

        # --- mise à jour de l'état APRÈS la course (uniquement si elle a été courue)
        if not g["finish_order"].notna().all():
            continue
        order = g["finish_order"].to_numpy(float)
        ids = g["driver_id"].tolist()
        finished = g["finished"].astype(bool).to_numpy()

        elo = np.array([drv[i]["elo"] for i in ids])
        ahead = (order[:, None] < order[None, :]).astype(float)
        expected = 1.0 / (1.0 + 10 ** ((elo[None, :] - elo[:, None]) / 400.0))
        mask = 1.0 - np.eye(n)
        delta = ELO_K * (((ahead - expected) * mask).sum(axis=1)) / max(n - 1, 1)

        for k, r in enumerate(g.itertuples(index=False)):
            d = drv[r.driver_id]
            d["elo"] += delta[k]
            d["ewma_finish"] = _ew(d["ewma_finish"], order[k])
            d["ewma_pts"] = _ew(d["ewma_pts"], r.points / 25.0)
            d["dnf"].append(0 if finished[k] else 1)
            d["win"].append(1 if order[k] == 1 else 0)
            if finished[k]:
                d["gain"].append(r.grid - order[k])
            d["season_pos"].append(order[k])
            d["circuit"][circuit].append(order[k])
            d["n"] += 1
            pts_d[r.driver_id] += r.points
            pts_t[r.constructor_id] += r.points

        for cid, tg in g.assign(_o=order, _f=finished).groupby("constructor_id"):
            t = team[cid]
            t["ewma_finish"] = _ew(t["ewma_finish"], float(tg["_o"].mean()))
            if tg["quali_gap_pct"].notna().any():
                t["ewma_gap"] = _ew(t["ewma_gap"], float(tg["quali_gap_pct"].min()))
            t["dnf"].extend(0 if f else 1 for f in tg["_f"])
            t["season_pos"].append(float(tg["_o"].mean()))

        classified = finished
        circuits[circuit].append({
            "corr": _spearman(grid, order),
            "vol": float(np.abs(grid - order)[classified].mean()) if classified.any() else np.nan,
            "dnf": float(1.0 - classified.mean()),
        })
        races_done += 1

    feat = pd.concat(blocks, ignore_index=True)
    feat["has_result"] = feat["finish_order"].notna()
    return feat
