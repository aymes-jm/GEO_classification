# Classification des satellites géostationnaires

Script Python qui récupère le catalogue des satellites géostationnaires de Celestrak, filtre ceux maintenus à poste, calcule leur âge et produit des visualisations par tranche d'âge.

Les dates de lancement Satbeams sont utilisées au jour lorsqu'elles sont disponibles. Pour les satellites absents de Satbeams, une estimation à partir de l'année TLE est conservée et explicitement marquée `annee` dans le CSV ; aucune date précise n'est inventée. Le CSV indique aussi les bandes et le nombre de transpondeurs sous la forme `C:5,Ku:10`.

## Aperçus

### Nombre de satellites par tranche d'âge

![Histogramme des satellites géostationnaires par tranche d'âge](geo_age_histogramme.png)

### Vue polaire par secteur de longitude de 5°

![Vue de la Terre vue du pôle Nord avec les satellites classés par âge](geo_secteurs_age.png)

## Installation

Python 3.10 ou supérieur est requis. Pour installer les versions verrouillées :

```bash
python3 -m pip install -r requirements.lock
```

`requirements.txt` conserve les contraintes minimales pour une installation plus flexible. `pyproject.toml` déclare les dépendances et la version Python.

## Utilisation

```bash
python3 geo_satellites.py            # téléchargements et génération des sorties
python3 geo_satellites.py --show     # ouvre aussi les graphiques interactifs
python3 geo_satellites.py --refresh-satbeams  # force l'actualisation Satbeams et des bandes
python3 geo_satellites.py --offline  # aucun téléchargement, fichiers locaux uniquement
python3 geo_satellites.py --allow-stale  # autorise un repli obsolète si le réseau échoue
```

Par défaut, un échec de téléchargement Celestrak est une erreur. Le cache Satbeams est réutilisé seulement s'il est au schéma courant et âgé de moins de 24 h. Un cache ou un catalogue plus ancien n'est utilisé qu'avec `--offline` ou `--allow-stale`, avec un avertissement explicite. Les bandes/transpondeurs ont leur propre cache `satbeams_bands_cache.json`, réutilisé sans nouvel appel réseau ; `--refresh-satbeams` force aussi leur actualisation. `--offline` ne peut pas être combiné avec `--refresh-satbeams`.

## Traitement

1. Téléchargement et validation de `geo.txt` depuis Celestrak (`GROUP=geo`, format TLE).
2. Lecture des TLE avec Skyfield puis filtrage :
   - élimination des satellites d'inclinaison supérieure à 15° ;
   - élimination des satellites dont le dérapage en longitude dépasse 0,1°/jour.
3. Récupération de l'opérateur, du constructeur et de la date de lancement depuis l'API Satbeams, appariés par NORAD ou COSPAR et mis en cache dans `satbeams_geo_metadata.json`.
4. Récupération des transpondeurs via `api/v1/channels?norad=<NORAD>`, comptage des identifiants uniques par bande et formatage en `C:5,Ku:10`. Les compteurs décrivent les transpondeurs présents dans la liste des canaux Satbeams, pas nécessairement toute la charge utile physique. Les résultats, y compris les listes vides, sont mis en cache dans `satbeams_bands_cache.json`.
5. Calcul de l'âge : date Satbeams au jour si possible, sinon estimation au 1er juillet de l'année TLE avec précision `annee`.
6. Classement par tranches d'âge : 0–1, 1–2, 2–3, 3–5, 5–7, 7–10, 10–15 et plus de 15 ans.

## Fichiers produits

- `geo.txt` : catalogue TLE téléchargé depuis Celestrak ;
- `geo_age_histogramme.png` : nombre de satellites par tranche d'âge ;
- `geo_secteurs_age.png` : vue polaire par secteur de 5°, avec les satellites ordonnés radialement du plus jeune au plus ancien ;
- `geo_satellites.csv` : satellites triés par âge croissant, avec les colonnes `nom_satellite`, `norad_id`, `age_annees` (3 décimales), `age_precision` (`jour` ou `annee`), `date_lancement`, `annee_lancement`, `longitude_deg`, `inclinaison_deg`, `operateur`, `constructeur` et `bandes_transpondeurs` ;
- `satbeams_geo_metadata.json` : cache versionné des métadonnées Satbeams, daté et indexé par NORAD ;
- `satbeams_bands_cache.json` : cache des chaînes de bandes/transpondeurs, indexé par NORAD Satbeams.

`ne_110m_land.geojson` contient les terres émergées Natural Earth. En cas de fichier absent, invalide ou indisponible, un avertissement est affiché et la carte est générée sans continents ; en mode `--offline`, aucun téléchargement n'est tenté. Si aucun satellite est retenu, un PNG vide est généré au lieu de laisser un ancien graphique. En mode hors ligne, les bandes absentes du cache restent vides et sont signalées.

## Tests et CI

```bash
python3 -m unittest discover -s tests -v
```

La suite est indépendante du réseau. Le workflow `.github/workflows/tests.yml` installe le lockfile et exécute ces tests sous Python 3.10 et 3.12.

Pour régénérer le lockfile avec `uv` :

```bash
uv pip compile pyproject.toml --output-file requirements.lock \
  --python-version 3.10 --universal --generate-hashes
```
