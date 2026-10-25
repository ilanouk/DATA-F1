# F1 Predictor

Prédit le vainqueur (probabilité) et le podium (top 3) d'un Grand Prix de F1, **après les qualifications**.
Tu choisis le Grand Prix, tout le reste est automatique : téléchargement des données, variables, modèle, simulation.

## Lancer

Prérequis : Python 3.10+ et une connexion internet.

```bash
pip install -r requirements.txt
python main.py
```

Le navigateur s'ouvre sur http://127.0.0.1:8000. Au **premier lancement** (quelques minutes) l'historique 2018 → aujourd'hui
est téléchargé (dossier `cache/`) et le modèle est évalué ; les lancements suivants sont quasi instantanés.
Le bouton **Actualiser** retélécharge la saison en cours et réentraîne le modèle (à faire après chaque course).

Variables d'environnement : `F1_PORT` (port, défaut 8000), `F1_NO_BROWSER=1` (ne pas ouvrir le navigateur).

## Utilisation

- Le Grand Prix dont les qualifications viennent de se terminer est sélectionné et prédit automatiquement.
- **Pénalités de grille** : modifie les numéros de la colonne « Grille » puis clique sur *Recalculer*
  (Jolpica ne publie la grille officielle qu'après la course ; avant, on part du classement des qualifications).
- Tu peux aussi choisir une course passée : la prédiction est alors rétrospective (modèle entraîné uniquement
  sur les courses précédentes) et comparée au résultat réel.
- Le panneau **Fiabilité du modèle** donne les performances en walk-forward face à la référence « la grille décide ».

## Comment ça marche

| Étape | Fichier | Détail |
|---|---|---|
| Données | `data.py` | API Jolpica-F1 (résultats, qualifications, calendrier), cache disque |
| Variables | `features.py` | ~33 variables : grille et écart au poleman, forme lissée du pilote et de l'écurie, Elo, fiabilité, historique sur le circuit, importance de la grille sur ce circuit, championnat… Uniquement du passé : un test vérifie l'absence de fuite |
| Modèle | `model.py` | LightGBM LambdaRank (un groupe par course) → score de force → simulation Monte-Carlo Plackett-Luce avec probabilité d'abandon → P(victoire) et P(top 3) cohérentes (somme = 1 et 3) |
| Calibration | `model.py` | Une température ajustée sur des prédictions walk-forward |
| Service / API | `service.py`, `main.py` | FastAPI, chargement en arrière-plan |
| Interface | `index.html` | Un seul fichier : Tailwind + Alpine.js par CDN, aucun npm ni build |

Nouvelle saison : les états des écuries et des pilotes sont atténués (nouvelles voitures, parfois nouvelle réglementation).

## Limites à connaître

- **Pas d'essais libres, de météo ni de stratégie** : seules les données Jolpica sont utilisées. Les ajouter (FastF1 pour le rythme
  en long run, Open-Meteo pour la pluie) est l'évolution la plus utile.
- Les hyperparamètres ont été réglés sur des données synthétiques, pas sur la vraie F1 : regarde le panneau « Fiabilité »
  après le premier lancement, et compare le modèle à la référence « grille seule ».
- La F1 est très aléatoire (abandons, safety car, stratégie) : même un bon modèle donne souvent 25-50 % au favori.
- Le premier lancement dépend de l'API Jolpica (limite de débit) ; en cas d'erreur, clique sur *Réessayer*.
- Hors ligne : télécharge `@tailwindcss/browser@4` et `alpinejs@3` et remplace les deux balises `<script>` de `index.html`.

## Tests

```bash
pip install httpx        # uniquement pour le test de l'API
python tests/test_pipeline.py
```

Les tests utilisent un monde F1 synthétique au format Jolpica (`tests/synthetic.py`) : parsing, pagination, cache,
absence de fuite de données, cohérence des probabilités, modèle vs référence, pénalités de grille, API.
