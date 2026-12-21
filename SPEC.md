# Classification des satellites géostationnaires

L'objectif est de créer un script Python qui affiche le nombre de satellites géostationnaires présents dans chaque tranche d'âge.

## Étape 1 : lecture du fichier geo.txt

Récupère et valide le fichier spécifique aux satellites géostationnaires `geo.txt` sur Celestrak (`GROUP=geo`, format TLE). En mode normal, un échec réseau est une erreur. Les fichiers locaux ne sont utilisés qu'en mode `--offline` ou avec `--allow-stale`.

## Étape 2 : chargement des satellites et tri

Lit le fichier avec Skyfield. Élimine les satellites dont l'inclinaison est supérieure à 15 degrés et ceux dont le dérapage en longitude dépasse 0,1 degré par jour.

## Étape 3 : métadonnées et âge des satellites

Récupère les métadonnées Satbeams (opérateur, constructeur et date de lancement) et les apparie par NORAD ou COSPAR. Le cache est versionné, daté et expiré après 24 heures. Récupère également les transpondeurs via l'endpoint `channels` de Satbeams, compte les identifiants uniques par bande et stocke le résultat dans `satbeams_bands_cache.json`.

Calcule l'âge à partir de la date de lancement Satbeams au jour lorsqu'elle est disponible. Sinon, utilise une estimation à partir de l'année de lancement du TLE et marque explicitement la précision `annee` dans le CSV.

## Étape 4 : présentation des résultats

Fournit un graphique présentant le nombre de satellites par tranches d'âge :

- 0 à 1 an,
- 1 à 2 ans,
- 2 à 3 ans,
- 3 à 5 ans,
- 5 à 7 ans,
- 7 à 10 ans,
- 10 à 15 ans,
- plus de 15 ans.

Produis également une vue polaire par secteurs de longitude et un CSV traçable contenant le NORAD, la date de lancement, la précision de l'âge et la chaîne `bandes_transpondeurs` (par exemple `C:5,Ku:10`). Les fichiers invalides sont signalés et le cas sans satellite produit des sorties vides plutôt que de conserver d'anciens graphiques.
