"""Couche service : charge les données, construit les variables, entraîne, évalue et prédit."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import data
import model as mdl
from features import FEATURES, FEATURE_LABELS, build_features, format_feature, recompute_grid_features


class NotReady(Exception):
    pass


class Predictor:
    def __init__(self, start_season: int = data.START_SEASON, end_season: int | None = None):
        self.start_season = start_season
        self.end_season = end_season
        self.lock = threading.RLock()
        self.status = {"state": "idle", "message": "En attente", "progress": 0.0}
        self.master = self.calendar = self.feat = None
        self.metrics: dict | None = None
        self.temperature = 1.0
        self._models: dict[int, tuple] = {}
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ statut
    def _set(self, state: str, message: str, progress: float = 0.0) -> None:
        with self.lock:
            self.status = {"state": state, "message": message, "progress": round(float(progress), 3)}

    def get_status(self) -> dict:
        with self.lock:
            return dict(self.status)

    # ------------------------------------------------------------------ chargement
    def start_refresh(self, force: bool = False) -> bool:
        """Lance le chargement en arrière-plan. Retourne False si un chargement est déjà en cours."""
        with self.lock:
            if self._thread and self._thread.is_alive():
                return False
            self.status = {"state": "loading", "message": "Démarrage…", "progress": 0.0}
            self._thread = threading.Thread(target=self._run, args=(force,), daemon=True)
            self._thread.start()
            return True

    def _run(self, force: bool) -> None:
        try:
            self.refresh(force)
        except Exception as e:  # on affiche l'erreur dans l'interface au lieu de planter le serveur
            self._set("error", f"{type(e).__name__} : {e}")

    def refresh(self, force: bool = False) -> None:
        end = self.end_season or datetime.now().year
        master, calendar = data.build_tables(
            self.start_season, end, force=force,
            progress=lambda m, p: self._set("loading", m, p * 0.5))
        self._set("loading", "Construction des variables…", 0.5)
        feat = build_features(master)
        done = feat[feat["has_result"]]
        n_done = done["race_key"].nunique()
        if n_done < mdl.MIN_TRAIN_RACES + 5:
            raise RuntimeError(f"Seulement {n_done} courses terminées : pas assez d'historique.")

        metrics = self._load_or_eval(feat, n_done)
        with self.lock:
            self.master, self.calendar, self.feat = master, calendar, feat
            self.metrics, self.temperature = metrics, metrics["temperature"]
            self._models = {}
        self._set("loading", "Entraînement du modèle final…", 0.95)
        self._model_for(int(done["race_key"].max()) + 1)  # prépare le modèle utilisé pour la prochaine course
        self._set("ready", "Prêt", 1.0)

    def _load_or_eval(self, feat: pd.DataFrame, n_done: int) -> dict:
        data.CACHE_DIR.mkdir(exist_ok=True)
        last = int(feat.loc[feat["has_result"], "race_key"].max())
        f = data.CACHE_DIR / f"eval_v{mdl.EVAL_VERSION}_{self.start_season}_{n_done}_{last}.json"
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        records = mdl.walk_forward(
            feat, progress=lambda m, p: self._set("loading", m, 0.5 + p * 0.45))
        metrics = mdl.evaluate(records)
        f.write_text(json.dumps(metrics), encoding="utf-8")
        for old in data.CACHE_DIR.glob("eval_v*.json"):  # nettoie les anciennes évaluations
            if old != f:
                old.unlink(missing_ok=True)
        return metrics

    def _require_ready(self) -> None:
        if self.get_status()["state"] != "ready" or self.feat is None:
            raise NotReady("Le modèle n'est pas encore prêt.")

    # ------------------------------------------------------------------ modèles
    def _model_for(self, race_key: int):
        """Modèle entraîné uniquement sur les courses terminées strictement avant `race_key`."""
        with self.lock:
            done = self.feat[self.feat["has_result"] & (self.feat["race_key"] < race_key)]
            n_train = done["race_key"].nunique()
            if n_train < mdl.MIN_TRAIN_RACES:
                raise ValueError("Pas assez d'historique avant cette course pour la prédire.")
            if n_train not in self._models:
                self._models[n_train] = (mdl.fit_ranker(done), mdl.dnf_prior(done), n_train)
            return self._models[n_train]

    # ------------------------------------------------------------------ calendrier
    def races(self, season: int | None = None) -> dict:
        self._require_ready()
        cal = self.calendar
        seasons = sorted(int(s) for s in cal["season"].unique())
        season = season if season in seasons else seasons[-1]
        sub = cal[cal["season"] == season].sort_values("round")
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        out, default_round = [], None
        for r in sub.itertuples(index=False):
            if r.has_result:
                status = "result"
            elif r.has_quali:
                status = "quali"
            elif r.date < today - pd.Timedelta(days=1):
                status = "pending"       # course passée, données pas encore publiées
            else:
                status = "upcoming"
            out.append({"round": int(r.round), "name": r.race_name, "country": r.country,
                        "circuit": r.circuit_name, "date": r.date.strftime("%Y-%m-%d"), "status": status})
        quali_ready = [x for x in out if x["status"] == "quali"]
        if quali_ready:
            default_round = quali_ready[-1]["round"]
        else:
            upcoming = [x for x in out if x["status"] in ("upcoming", "pending")]
            default_round = upcoming[0]["round"] if upcoming else out[-1]["round"]
        return {"seasons": seasons, "season": season, "races": out, "default_round": default_round}

    # ------------------------------------------------------------------ prédiction
    @staticmethod
    def _apply_overrides(rows: pd.DataFrame, overrides: dict[str, float]) -> pd.DataFrame:
        """Pénalités : l'utilisateur donne la position voulue ; on remet la grille en ordre 1..n."""
        rows = rows.copy()
        key = rows["grid"].astype(float).copy()
        for did, val in overrides.items():
            m = rows["driver_id"] == did
            if m.any() and val is not None and not np.isnan(val):
                orig = float(rows.loc[m, "grid"].iloc[0])
                key[m] = val + (0.5 if val > orig else -0.5)   # recule : derrière celui qui occupait la place
        rows["grid"] = key.rank(method="first")
        return recompute_grid_features(rows)

    def predict(self, season: int, rnd: int, overrides: dict[str, float] | None = None) -> dict:
        self._require_ready()
        race_key = season * 100 + rnd
        with self.lock:
            rows = self.feat[self.feat["race_key"] == race_key].reset_index(drop=True)
            cal = self.calendar[self.calendar["race_key"] == race_key]
        if rows.empty or cal.empty:
            raise ValueError("Les qualifications de ce Grand Prix ne sont pas encore disponibles.")
        meta = cal.iloc[0]
        completed = bool(rows["has_result"].all())

        edited = False
        if overrides:
            clean = {k: float(v) for k, v in overrides.items() if v is not None}
            base = rows[["driver_id", "grid"]].set_index("driver_id")["grid"]
            if any(abs(base.get(k, v) - v) > 1e-9 for k, v in clean.items()):
                rows, edited = self._apply_overrides(rows, clean), True

        ranker, prior, n_train = self._model_for(race_key)
        X = rows[FEATURES]
        scores = ranker.predict(X)
        p_dnf = mdl.dnf_probs(rows, prior)
        p_win, p_top3 = mdl.simulate(scores, p_dnf, self.temperature, n_sims=20000, seed=7)

        factors = self._factors(ranker, X)
        drivers = []
        for i, r in rows.iterrows():
            item = {
                "driver_id": r["driver_id"], "code": r["driver_code"], "name": r["driver_name"],
                "team": r["constructor_name"], "grid": int(r["grid"]),
                "quali_pos": None if np.isnan(r["quali_pos"]) else int(r["quali_pos"]),
                "p_win": float(p_win[i]), "p_top3": float(p_top3[i]), "p_dnf": float(p_dnf[i]),
                "factors": factors[i],
            }
            if completed:
                item["actual_finish"] = int(r["finish_order"])
                item["actual_status"] = r["status"]
            drivers.append(item)
        drivers.sort(key=lambda d: (-d["p_win"], -d["p_top3"]))
        podium = sorted(drivers, key=lambda d: -d["p_top3"])[:3]

        result = {
            "race": {"season": season, "round": rnd, "name": meta["race_name"], "circuit": meta["circuit_name"],
                     "country": meta["country"], "date": meta["date"].strftime("%Y-%m-%d"),
                     "completed": completed},
            "grid_source": "grille modifiée à la main" if edited else
                           ("grille officielle" if completed else "résultats des qualifications (avant pénalités)"),
            "trained_on_races": int(n_train),
            "winner": {k: drivers[0][k] for k in ("driver_id", "code", "name", "team", "p_win")},
            "podium": [{k: d[k] for k in ("driver_id", "code", "name", "team", "p_top3")} for d in podium],
            "drivers": drivers,
            "sum_win": float(p_win.sum()), "sum_top3": float(p_top3.sum()),
        }
        if completed:
            win = next((d for d in drivers if d["actual_finish"] == 1), None)
            result["actual_winner"] = {"code": win["code"], "name": win["name"]} if win else None
            result["backtest_note"] = ("Course déjà courue : prédiction rétrospective, modèle entraîné "
                                       "uniquement sur les courses précédentes.")
        return result

    @staticmethod
    def _factors(ranker, X: pd.DataFrame) -> list[list[dict]]:
        """Trois variables qui expliquent le plus l'écart de ce pilote avec le reste du plateau (SHAP)."""
        try:
            contrib = ranker.predict(X, pred_contrib=True)[:, :-1]
        except Exception:
            return [[] for _ in range(len(X))]
        rel = contrib - contrib.mean(axis=0, keepdims=True)
        out = []
        for i in range(len(X)):
            top = np.argsort(-np.abs(rel[i]))[:3]
            out.append([{"label": FEATURE_LABELS[FEATURES[j]],
                         "value": format_feature(FEATURES[j], X.iloc[i][FEATURES[j]]),
                         "impact": float(rel[i, j])}
                        for j in top if abs(rel[i, j]) > 1e-3])
        return out

    def get_metrics(self) -> dict:
        self._require_ready()
        return self.metrics
