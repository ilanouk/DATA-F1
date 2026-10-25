"""Ingestion des données F1 via l'API Jolpica (successeur d'Ergast), avec cache disque.

Trois jeux de données par saison : calendrier, résultats de course, résultats de qualification.
Les saisons terminées sont mises en cache définitivement ; la saison en cours est rafraîchie
régulièrement (TTL) ou à la demande.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://api.jolpi.ca/ergast/f1"
CACHE_DIR = Path(__file__).parent / "cache"
START_SEASON = 2018
PAGE_SIZE = 100
CURRENT_SEASON_TTL_HOURS = 3.0

_session = requests.Session()
_session.headers["User-Agent"] = "f1-predictor/1.0 (projet personnel)"


# --------------------------------------------------------------------------- réseau
def _get_json(url: str, params: dict | None = None, retries: int = 6) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=30)
            if r.status_code == 429:  # limite de débit : on attend et on réessaie
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last_error = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Échec de l'appel à {url} : {last_error}")


_PATHS = {
    "calendar": "{season}.json",
    "results": "{season}/results.json",
    "qualifying": "{season}/qualifying.json",
}


def fetch_races(season: int, kind: str) -> list[dict]:
    """Télécharge toutes les courses d'une saison (pagination gérée, courses coupées recollées)."""
    path = _PATHS[kind].format(season=season)
    races: dict[int, dict] = {}
    offset = 0
    while True:
        payload = _get_json(f"{BASE_URL}/{path}", {"limit": PAGE_SIZE, "offset": offset})["MRData"]
        for race in payload["RaceTable"]["Races"]:
            rnd = int(race["round"])
            if rnd in races:  # une course peut être coupée entre deux pages
                for key in ("Results", "QualifyingResults"):
                    if key in race:
                        races[rnd].setdefault(key, []).extend(race[key])
            else:
                races[rnd] = race
        offset += PAGE_SIZE
        if offset >= int(payload["total"]):
            break
        time.sleep(0.3)  # reste sous la limite de débit de l'API
    return [races[r] for r in sorted(races)]


# --------------------------------------------------------------------------- cache
def get_season_data(season: int, kind: str, force: bool = False,
                    ttl_hours: float = CURRENT_SEASON_TTL_HOURS) -> list[dict]:
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / f"{season}_{kind}.json"
    cached = None
    if f.exists():
        try:
            cached = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
    if cached:
        fetched_at = cached["fetched_at"]
        final = datetime.fromtimestamp(fetched_at).year > season  # téléchargé après la fin de la saison
        age_h = (time.time() - fetched_at) / 3600
        if final or (not force and age_h < ttl_hours):
            return cached["races"]
    try:
        races = fetch_races(season, kind)
    except Exception:
        if cached:  # mieux vaut des données un peu anciennes que rien
            return cached["races"]
        raise
    f.write_text(json.dumps({"fetched_at": time.time(), "races": races}), encoding="utf-8")
    return races


# --------------------------------------------------------------------------- parsing
def parse_time(s: str | None) -> float | None:
    """'1:29.708' -> 89.708 ; None si absent."""
    if not s:
        return None
    m = re.match(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$", s.strip())
    if not m:
        return None
    return int(m.group(1) or 0) * 60 + float(m.group(2))


def is_finished(status: str) -> bool:
    return status == "Finished" or status.startswith("+") or status == "Lapped"


def _quali_table(quali_race: dict | None) -> dict[str, tuple[float, float]]:
    """driverId -> (position, écart en % au meilleur temps de la séance)."""
    if not quali_race or not quali_race.get("QualifyingResults"):
        return {}
    best: dict[str, tuple[int, float | None]] = {}
    for item in quali_race["QualifyingResults"]:
        times = [t for t in (parse_time(item.get(k)) for k in ("Q1", "Q2", "Q3")) if t]
        best[item["Driver"]["driverId"]] = (int(item["position"]), min(times) if times else None)
    pole = min((t for _, t in best.values() if t), default=None)
    out = {}
    for did, (pos, t) in best.items():
        gap = (t / pole - 1.0) * 100.0 if (t and pole) else np.nan
        out[did] = (float(pos), gap)
    return out


def _driver_fields(item: dict) -> dict:
    d, c = item["Driver"], item["Constructor"]
    return {
        "driver_id": d["driverId"],
        "driver_code": d.get("code") or d["driverId"][:3].upper(),
        "driver_name": f'{d.get("givenName", "")} {d.get("familyName", "")}'.strip(),
        "constructor_id": c["constructorId"],
        "constructor_name": c.get("name", c["constructorId"]),
    }


def parse_season(season: int, cal: list[dict], res: list[dict], qua: list[dict]):
    res_by = {int(r["round"]): r for r in res}
    qua_by = {int(r["round"]): r for r in qua}
    cal_rows, rows = [], []
    for race in cal:
        rnd = int(race["round"])
        loc = race["Circuit"].get("Location", {})
        meta = {
            "season": season,
            "round": rnd,
            "race_name": race["raceName"],
            "circuit_id": race["Circuit"]["circuitId"],
            "circuit_name": race["Circuit"].get("circuitName", race["Circuit"]["circuitId"]),
            "country": loc.get("country", ""),
            "date": pd.Timestamp(race["date"]),
        }
        results = (res_by.get(rnd) or {}).get("Results") or []
        quali_items = (qua_by.get(rnd) or {}).get("QualifyingResults") or []
        cal_rows.append({**meta, "has_result": bool(results), "has_quali": bool(quali_items)})
        qt = _quali_table(qua_by.get(rnd))

        if results:
            for idx, item in enumerate(results):
                did = item["Driver"]["driverId"]
                pos_txt = str(item.get("position", ""))
                grid = int(item.get("grid") or 0)
                q_pos, q_gap = qt.get(did, (np.nan, np.nan))
                status = item.get("status", "")
                rows.append({
                    **meta, **_driver_fields(item),
                    "grid": float(grid) if grid > 0 else np.nan,  # 0 = départ des stands
                    "quali_pos": q_pos, "quali_gap_pct": q_gap,
                    "finish_order": float(int(pos_txt) if pos_txt.isdigit() else idx + 1),
                    "points": float(item.get("points", 0) or 0),
                    "status": status, "finished": is_finished(status),
                })
        elif quali_items:  # qualifications terminées, course pas encore courue
            for item in quali_items:
                did = item["Driver"]["driverId"]
                q_pos, q_gap = qt[did]
                rows.append({
                    **meta, **_driver_fields(item),
                    "grid": q_pos, "quali_pos": q_pos, "quali_gap_pct": q_gap,
                    "finish_order": np.nan, "points": np.nan, "status": "", "finished": np.nan,
                })
    return cal_rows, rows


def build_tables(start: int, end: int, force: bool = False,
                 progress: Callable[[str, float], None] | None = None):
    """Retourne (master, calendar) pour les saisons start..end."""
    cal_all, rows_all = [], []
    seasons = list(range(start, end + 1))
    for i, season in enumerate(seasons):
        def say(txt: str) -> None:
            if progress:
                progress(f"Saison {season} : {txt}", i / len(seasons))
        say("calendrier")
        cal = get_season_data(season, "calendar", force)
        if not cal:
            continue
        say("résultats")
        res = get_season_data(season, "results", force)
        say("qualifications")
        qua = get_season_data(season, "qualifying", force)
        c, r = parse_season(season, cal, res, qua)
        cal_all += c
        rows_all += r
    if not rows_all:
        raise RuntimeError("Aucune donnée récupérée : vérifie la connexion internet.")
    master = pd.DataFrame(rows_all)
    master["race_key"] = master["season"] * 100 + master["round"]
    calendar = pd.DataFrame(cal_all)
    calendar["race_key"] = calendar["season"] * 100 + calendar["round"]
    return master, calendar
