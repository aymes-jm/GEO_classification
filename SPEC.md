# Classification des satellites géostationnaires

L'objectif est de créer un script python qui affiche le nb de satellites géostationnaires présent dans une tranche d'âge.

## Etape 1 : lecture du fichier geo.txt

Récupère le fichier spécifique aux satellites géostationnaires "geo.txt" sur le site web Celestrak.

# Etape 2 : chargement des satellites et tri

Lit le fichier à l'aide de la librairie Skyfield.
Elimine les satellites dont l'inclinaison est supérieure à 15 degrés.
Elimine les satellites qui présente un dérapage en longitude trop rapide pour être considérés comme des satellites maintenus à poste.

# Etape 3 : âge des satellites

A l'aide des informations TLE de chaque satellite courant (date de lancement), calcule l'âge de chaque satellite.

# Etape 4 : présentation des résultats

Fournis un graphique présentant le nb de satellites par tranches d'âge:

 - 0 à 1 an,
 - 1 à 2 ans,
 - 2 à 3 ans,
 - 3 à 5 ans,
 - 5 à 7 ans,
 - 7 à 10 ans,
 - 10 à 15 ans,
 - plus de 15 ans.
 
