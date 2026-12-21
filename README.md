# Classification des satellites géostationnaires

Script Python qui récupère le catalogue des satellites géostationnaires de Celestrak, filtre ceux maintenus à poste, calcule leur âge à partir de leur TLE et produit des visualisations par tranche d'âge.

## Aperçus

### Nombre de satellites par tranche d'âge

![Histogramme des satellites géostationnaires par tranche d'âge](geo_age_histogramme.png)

### Vue polaire par secteur de longitude de 5°

![Vue de la Terre vue du pôle Nord avec les satellites classés par âge](geo_secteurs_age.png)

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python3 geo_satellites.py          # génère les fichiers de sortie
python3 geo_satellites.py --show   # ouvre aussi les fenêtres des graphiques
python3 geo_satellites.py --refresh-satbeams  # force la mise à jour des métadonnées Satbeams
```

## Traitement

1. Téléchargement de `geo.txt` depuis Celestrak (`GROUP=geo`, format TLE).
2. Lecture des TLE avec Skyfield puis filtrage :
   - élimination des satellites d'inclinaison supérieure à 15° ;
   - élimination des satellites dont le dérapage en longitude dépasse 0,1°/jour.
3. Récupération de l'opérateur et du constructeur depuis l'API publique de Satbeams, appariés par numéro NORAD et mis en cache dans `satbeams_geo_metadata.json` (les satellites absents de Satbeams restent avec des champs vides).
4. Calcul de l'âge à partir de l'année de lancement du numéro international du TLE.
5. Classement par tranches d'âge : 0–1, 1–2, 2–3, 3–5, 5–7, 7–10, 10–15 et plus de 15 ans.

## Fichiers produits

- `geo.txt` : catalogue TLE téléchargé depuis Celestrak ;
- `geo_age_histogramme.png` : nombre de satellites par tranche d'âge ;
- `geo_secteurs_age.png` : vue polaire de la Terre par secteur de longitude de 5°, satellites ordonnés radialement du plus jeune au plus ancien sur le rayon médiateur de chaque secteur ;
- `geo_satellites.csv` : liste des satellites triés par âge croissant (nom, âge, longitude, inclinaison, opérateur, constructeur) ; les inclinaisons inférieures à 0,01° sont affichées avec 4 décimales pour rester visibles ;
- `satbeams_geo_metadata.json` : cache local des métadonnées Satbeams par numéro NORAD.

`ne_110m_land.geojson` contient les polygones des terres émergées (Natural Earth, domaine public) utilisés pour dessiner la Terre vue du pôle Nord ; le script le télécharge automatiquement s'il est absent.
