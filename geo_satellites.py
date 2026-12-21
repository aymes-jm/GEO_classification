#!/usr/bin/env python3
"""Classification des satellites géostationnaires par tranche d'âge.

Étapes :
1. Téléchargement du fichier ``geo.txt`` (groupe GEO) depuis Celestrak.
2. Lecture du fichier avec Skyfield et filtrage :
   - suppression des satellites d'inclinaison > 15° ;
   - suppression des satellites dont le dérapage en longitude est trop rapide
     pour être considérés comme maintenus à poste.
3. Récupération des noms d'opérateur et de constructeur depuis Satbeams
   (API publique, mise en cache locale).
4. Calcul de l'âge de chaque satellite à partir de l'année de lancement
   contenue dans le numéro international de catalogue du TLE.
5. Affichage (et enregistrement) d'un histogramme par tranches d'âge.
6. Vue polaire « Terre vue de dessus » : secteurs de longitude de 5°, satellites
   du secteur disposés radialement du plus jeune au plus ancien, colorés par
   tranche d'âge.
7. Export CSV des satellites triés par âge croissant (nom, âge, longitude,
   inclinaison, opérateur, constructeur).

Usage :
    python3 geo_satellites.py          # enregistre le graphique PNG
    python3 geo_satellites.py --show   # affiche aussi la fenêtre interactive
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

# Backend non interactif sauf demande explicite d'affichage (--show).
if "--show" not in sys.argv or (
    sys.platform.startswith("linux")
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import requests
from matplotlib.lines import Line2D
from skyfield.api import EarthSatellite, load

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
GEO_FILE = BASE_DIR / "geo.txt"
OUTPUT_IMAGE = BASE_DIR / "geo_age_histogramme.png"
OUTPUT_SECTORS_IMAGE = BASE_DIR / "geo_secteurs_age.png"
OUTPUT_CSV = BASE_DIR / "geo_satellites.csv"
LAND_GEOJSON = BASE_DIR / "ne_110m_land.geojson"
SATBEAMS_CACHE = BASE_DIR / "satbeams_geo_metadata.json"
SATBEAMS_API_URL = "https://satbeams.com/api/v1/satellites"
NATURAL_EARTH_LAND_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_110m_land.geojson"
)
CELESTRAK_GEO_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP=geo&FORMAT=tle"

# Durée du jour sidéral : vitesse de rotation de la Terre en tours/jour.
SIDEREAL_REV_PER_DAY = 1.00273790935

# Critères de sélection des satellites géostationnaires maintenus à poste.
MAX_INCLINATION_DEG = 15.0
MAX_DRIFT_DEG_PER_DAY = 0.1  # dérapage longitudinal maximal toléré

# Tranches d'âge (en années) : borne inférieure incluse, borne supérieure exclue.
AGE_BINS = [0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, np.inf]
AGE_LABELS = [
    "0 à 1 an",
    "1 à 2 ans",
    "2 à 3 ans",
    "3 à 5 ans",
    "5 à 7 ans",
    "7 à 10 ans",
    "10 à 15 ans",
    "plus de 15 ans",
]

# Vue polaire par secteurs de longitude.
SECTOR_WIDTH_DEG = 5.0
EARTH_RADIUS = 1.0
FIRST_RADIUS = 1.68
RADIUS_STEP = 0.155


@dataclass
class GeoInfo:
    """Informations retenues pour un satellite géostationnaire."""

    name: str
    norad_id: int
    inclination_deg: float
    drift_deg_per_day: float
    longitude_deg: float
    launch_year: int
    age_years: float
    operator_name: str = ""
    manufacturer_name: str = ""


# ---------------------------------------------------------------------------
# Étape 1 : récupération du fichier geo.txt
# ---------------------------------------------------------------------------


def download_geo_file(
    url: str = CELESTRAK_GEO_URL,
    destination: Path = GEO_FILE,
    timeout: float = 30.0,
) -> Path:
    """Télécharge le catalogue GEO de Celestrak dans ``destination``.

    En cas d'échec réseau, un fichier local déjà présent est utilisé en secours.
    """
    headers = {"User-Agent": "geo-satellites-age-classifier/1.0"}
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        content = response.text
        if "1 " not in content or "2 " not in content:
            raise ValueError("Réponse Celestrak vide ou invalide")
        destination.write_text(content, encoding="utf-8")
        print(f"[1/7] Fichier {destination.name} téléchargé depuis Celestrak "
              f"({len(content.splitlines()) // 3} satellites).")
        return destination
    except (requests.RequestException, ValueError) as exc:
        if destination.exists():
            print(f"[1/7] Téléchargement impossible ({exc}) ; "
                  f"utilisation du fichier local existant {destination.name}.")
            return destination
        raise RuntimeError(
            f"Impossible de récupérer {url} et aucun fichier local {destination} n'est disponible."
        ) from exc


# ---------------------------------------------------------------------------
# Étape 2 : chargement Skyfield et filtrage
# ---------------------------------------------------------------------------


def launch_year_from_intldesg(intldesg: str) -> int | None:
    """Extrait l'année de lancement du numéro international (ex. ``88091B`` -> 1988).

    Convention NORAD sur deux chiffres : 57-99 => 1957-1999, 00-56 => 2000-2056.
    """
    designator = (intldesg or "").strip()
    if len(designator) < 2 or not designator[:2].isdigit():
        return None
    yy = int(designator[:2])
    return 1900 + yy if yy >= 57 else 2000 + yy


def load_and_filter_satellites(
    path: Path,
    now: datetime,
    max_inclination_deg: float = MAX_INCLINATION_DEG,
    max_drift_deg_per_day: float = MAX_DRIFT_DEG_PER_DAY,
) -> tuple[list[GeoInfo], int, int, int]:
    """Charge les TLE avec Skyfield et applique les filtres géostationnaires.

    Le dérapage en longitude (degrés/jour) est déduit de l'écart entre le moyen
    mouvement du TLE et la vitesse de rotation sidérale de la Terre :
        dérive = (n_TLE - n_sidéral) * 360.

    La longitude de positionnement est la longitude du point subsatellite
    calculée avec Skyfield à l'instant ``now``.
    """
    satellites: list[EarthSatellite] = load.tle_file(str(path))
    ts = load.timescale()
    t_now = ts.from_datetime(now)
    total = len(satellites)

    rejected_inclination = 0
    rejected_drift = 0
    kept: list[GeoInfo] = []

    for sat in satellites:
        model = sat.model
        inclination_deg = float(np.degrees(model.inclo))
        if inclination_deg > max_inclination_deg:
            rejected_inclination += 1
            continue

        mean_motion_rev_per_day = float(model.no) * 1440.0 / (2.0 * np.pi)
        drift_deg_per_day = (mean_motion_rev_per_day - SIDEREAL_REV_PER_DAY) * 360.0
        if abs(drift_deg_per_day) > max_drift_deg_per_day:
            rejected_drift += 1
            continue

        launch_year = launch_year_from_intldesg(model.intldesg)
        if launch_year is None:
            continue

        # Le TLE ne fournit que l'année de lancement : on prend le 1er juillet
        # (milieu d'année) pour estimer l'âge avec une erreur maximale de ±6 mois.
        launch_estimate = datetime(launch_year, 7, 1, tzinfo=timezone.utc)
        age_years = max(0.0, (now - launch_estimate).total_seconds() / (365.25 * 86400.0))

        longitude_deg = float(sat.at(t_now).subpoint().longitude.degrees)

        kept.append(
            GeoInfo(
                name=sat.name,
                norad_id=int(model.satnum),
                inclination_deg=inclination_deg,
                drift_deg_per_day=drift_deg_per_day,
                longitude_deg=longitude_deg,
                launch_year=launch_year,
                age_years=age_years,
            )
        )

    return kept, total, rejected_inclination, rejected_drift


# ---------------------------------------------------------------------------
# Étape 3 : métadonnées Satbeams (opérateur et constructeur)
# ---------------------------------------------------------------------------


def load_satbeams_metadata(
    cache_path: Path = SATBEAMS_CACHE,
    refresh: bool = False,
    timeout: float = 60.0,
) -> dict[int, dict[str, str]]:
    """Charge les métadonnées Satbeams des satellites GEO (opérateur, constructeur).

    Le résultat est mis en cache dans ``cache_path``. Sans ``refresh``, le cache
    local est utilisé s'il existe ; sinon la liste GEO publique de Satbeams est
    interrogée (``/api/v1/satellites?orbit=GEO``) et indexée par numéro NORAD.
    """
    if cache_path.exists() and not refresh:
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return {int(norad): entry for norad, entry in payload.get("satellites", {}).items()}
        except (OSError, ValueError, TypeError):
            pass

    headers = {"User-Agent": "geo-satellites-age-classifier/1.0", "Accept": "application/json"}
    metadata: dict[int, dict[str, str]] = {}
    offset = 0
    try:
        while True:
            response = requests.get(
                SATBEAMS_API_URL,
                params={"orbit": "GEO", "limit": 500, "offset": offset},
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json().get("data") or {}
            batch = data.get("satellites") or []
            if not batch:
                break
            for item in batch:
                norad = item.get("norad_number")
                if norad is None:
                    continue
                metadata[int(norad)] = {
                    "satbeams_name": item.get("name") or "",
                    "operator": (item.get("operator_name") or "").strip(),
                    "manufacturer": (item.get("manufacturer_name") or "").strip(),
                    "model": (item.get("model_name") or "").strip(),
                }
            offset += len(batch)
            total = data.get("total")
            if (total is not None and offset >= int(total)) or len(batch) < 500:
                break

        cache_payload = {
            "source": "https://satbeams.com/satellites (API /api/v1/satellites?orbit=GEO)",
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "satellites": {str(norad): entry for norad, entry in sorted(metadata.items())},
        }
        cache_path.write_text(
            json.dumps(cache_payload, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"[3/7] Métadonnées Satbeams récupérées pour {len(metadata)} satellites GEO.")
        return metadata
    except (requests.RequestException, ValueError, TypeError) as exc:
        if cache_path.exists():
            print(f"[3/7] API Satbeams indisponible ({exc}) ; utilisation du cache local.")
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return {int(norad): entry for norad, entry in payload.get("satellites", {}).items()}
        print(f"[3/7] avertissement : métadonnées Satbeams indisponibles ({exc}).")
        return metadata


def enrich_with_satbeams(
    satellites: list[GeoInfo],
    metadata: dict[int, dict[str, str]],
) -> int:
    """Renseigne opérateur et constructeur de chaque satellite via son NORAD."""
    matched = 0
    for sat in satellites:
        entry = metadata.get(sat.norad_id)
        if not entry:
            continue
        sat.operator_name = entry.get("operator", "")
        sat.manufacturer_name = entry.get("manufacturer", "")
        if sat.operator_name or sat.manufacturer_name:
            matched += 1
    return matched


# ---------------------------------------------------------------------------
# Étape 4 : âges et répartition par tranches
# ---------------------------------------------------------------------------


def bin_ages(satellites: list[GeoInfo]) -> list[int]:
    """Compte le nombre de satellites dans chaque tranche d'âge."""
    ages = np.array([sat.age_years for sat in satellites], dtype=float)
    counts: list[int] = []
    for lower, upper in zip(AGE_BINS[:-1], AGE_BINS[1:]):
        if np.isinf(upper):
            counts.append(int(np.sum(ages >= lower)))
        else:
            counts.append(int(np.sum((ages >= lower) & (ages < upper))))
    return counts


# ---------------------------------------------------------------------------
# Étape 4 : graphique
# ---------------------------------------------------------------------------


def plot_histogram(
    counts: list[int],
    output_path: Path = OUTPUT_IMAGE,
    show: bool = False,
) -> None:
    """Trace et enregistre l'histogramme du nombre de satellites par tranche d'âge."""
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(
        AGE_LABELS,
        counts,
        color="#3b82f6",
        edgecolor="#1e3a8a",
        linewidth=1.2,
        zorder=3,
    )
    ax.bar_label(bars, padding=3, fontweight="bold", fontsize=11)

    ax.set_title(
        "Répartition des satellites géostationnaires par âge",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Tranche d'âge", fontsize=12)
    ax.set_ylabel("Nombre de satellites", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_count = max(counts) if counts else 0
    ax.set_ylim(0, max_count * 1.15 if max_count else 1)

    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"[4/7] Graphique enregistré dans {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Étape 5 : vue polaire par secteurs de longitude
# ---------------------------------------------------------------------------


def age_bin_index(age_years: float) -> int:
    """Retourne l'indice de la tranche d'âge contenant ``age_years``."""
    edges = np.asarray(AGE_BINS[1:])
    index = int(np.searchsorted(edges, age_years, side="right"))
    return min(index, len(AGE_LABELS) - 1)


def age_bin_colors() -> list:
    """Palette ordonnée : du jaune (jeune) au violet foncé (ancien)."""
    cmap = plt.get_cmap("viridis")
    return [cmap(value) for value in np.linspace(0.92, 0.08, len(AGE_LABELS))]


def ensure_land_geojson(
    path: Path = LAND_GEOJSON,
    url: str = NATURAL_EARTH_LAND_URL,
    timeout: float = 30.0,
) -> Path:
    """Retourne le fichier de polygones continentaux Natural Earth (téléchargé si absent)."""
    if path.exists():
        return path
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
    except requests.RequestException as exc:
        print(f"      avertissement : impossible de télécharger les terres émergées ({exc}).")
    return path


def load_land_rings(path: Path = LAND_GEOJSON) -> list[list[tuple[float, float]]]:
    """Charge les anneaux (lon, lat) des terres émergées depuis le GeoJSON Natural Earth."""
    data_path = ensure_land_geojson(path)
    if not data_path.exists():
        return []
    data = json.loads(data_path.read_text(encoding="utf-8"))
    rings: list[list[tuple[float, float]]] = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        geom_type = geometry.get("type")
        coords = geometry.get("coordinates") or []
        if geom_type == "Polygon":
            polygons = [coords]
        elif geom_type == "MultiPolygon":
            polygons = coords
        else:
            continue
        for polygon in polygons:
            for ring in polygon:
                rings.append([(float(point[0]), float(point[1])) for point in ring])
    return rings


def clip_ring_to_north(ring: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Découpe un anneau (lon, lat) à l'hémisphère Nord (lat >= 0, visible de dessus)."""
    if not ring:
        return []
    clipped: list[tuple[float, float]] = []
    prev_lon, prev_lat = ring[-1]
    prev_inside = prev_lat >= 0.0
    for cur_lon, cur_lat in ring:
        cur_inside = cur_lat >= 0.0
        if cur_inside != prev_inside:
            delta_lat = cur_lat - prev_lat
            ratio = (0.0 - prev_lat) / delta_lat if delta_lat != 0.0 else 0.0
            clipped.append((prev_lon + ratio * (cur_lon - prev_lon), 0.0))
        if cur_inside:
            clipped.append((cur_lon, cur_lat))
        prev_lon, prev_lat, prev_inside = cur_lon, cur_lat, cur_inside
    return clipped


def project_north_pole(
    lon_deg: np.ndarray, lat_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Projection orthographique de la Terre vue du pôle Nord (hémisphère Nord).

    Le pôle Nord est au centre (rayon 0), l'équateur forme le bord du disque
    (rayon ``EARTH_RADIUS``), et la longitude donne l'angle polaire.
    """
    theta = np.deg2rad(lon_deg)
    radius = EARTH_RADIUS * np.cos(np.deg2rad(np.clip(lat_deg, 0.0, 90.0)))
    return theta, radius


def draw_earth_surface(ax, rings: list[list[tuple[float, float]]]) -> None:
    """Dessine le disque terrestre : océans bleus + terres émergées projetées."""
    ocean_color = "#1d4ed8"
    land_color = "#86b96b"
    coast_color = "#3f6b3a"

    # Océans (disque).
    ax.bar(
        0.0,
        EARTH_RADIUS,
        width=2.0 * np.pi,
        bottom=0.0,
        align="edge",
        color=ocean_color,
        edgecolor="none",
        linewidth=0.0,
        zorder=3.0,
    )

    # Terres émergées (hémisphère Nord projeté en orthographique).
    for ring in rings:
        clipped = clip_ring_to_north(ring)
        if len(clipped) < 3:
            continue
        lons = np.array([point[0] for point in clipped])
        lats = np.array([point[1] for point in clipped])
        theta, radius = project_north_pole(lons, lats)
        ax.fill(
            theta,
            radius,
            facecolor=land_color,
            edgecolor=coast_color,
            linewidth=0.35,
            closed=True,
            zorder=3.1,
        )

    # Graticule discret (parallèles 30°/60° et méridiens tous les 30°).
    for lat_deg in (30.0, 60.0):
        circle_theta = np.linspace(0.0, 2.0 * np.pi, 361)
        circle_radius = EARTH_RADIUS * np.cos(np.deg2rad(lat_deg))
        ax.plot(
            circle_theta,
            np.full_like(circle_theta, circle_radius),
            color="white",
            linewidth=0.45,
            alpha=0.3,
            zorder=3.2,
        )
    for lon_deg in range(0, 360, 30):
        theta = np.deg2rad(lon_deg)
        ax.plot(
            [theta, theta],
            [0.0, EARTH_RADIUS],
            color="white",
            linewidth=0.4,
            alpha=0.22,
            zorder=3.2,
        )

    # Contour du globe et repère du pôle Nord.
    earth_outline_theta = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(
        earth_outline_theta,
        np.full_like(earth_outline_theta, EARTH_RADIUS),
        color="#0f172a",
        linewidth=1.5,
        zorder=3.3,
    )
    ax.scatter([0.0], [0.0], s=10, color="white", edgecolors="#0f172a",
               linewidths=0.4, zorder=3.4)


def plot_sector_view(
    satellites: list[GeoInfo],
    counts: list[int],
    output_path: Path = OUTPUT_SECTORS_IMAGE,
    show: bool = False,
) -> None:
    """Trace la Terre vue du pôle Nord avec les satellites par secteur de 5°.

    Chaque secteur est centré sur un multiple de 5° : le secteur 0° regroupe les
    longitudes comprises entre -2,5° et +2,5°, le secteur 5° entre +2,5° et
    +7,5°, etc. Dans chaque secteur, les satellites sont alignés sur le rayon
    médiateur du secteur et empilés radialement du plus jeune (près de la Terre)
    au plus ancien (vers l'extérieur). Leur couleur indique leur tranche d'âge.
    """
    if not satellites:
        return

    n_sectors = int(round(360.0 / SECTOR_WIDTH_DEG))
    half_sector = SECTOR_WIDTH_DEG / 2.0
    colors = age_bin_colors()
    land_rings = load_land_rings()

    # Regroupement par secteur de 5° centré sur les multiples de 5°.
    sectors: dict[int, list[GeoInfo]] = {k: [] for k in range(n_sectors)}
    for sat in satellites:
        lon360 = sat.longitude_deg % 360.0
        # Décalage de +2,5° : le secteur k couvre [k*5 - 2,5 ; k*5 + 2,5[.
        sector = int(((lon360 + half_sector) % 360.0) // SECTOR_WIDTH_DEG) % n_sectors
        sectors[sector].append(sat)

    max_count = max((len(group) for group in sectors.values()), default=1)
    outer_data_radius = FIRST_RADIUS + max(0, max_count - 1) * RADIUS_STEP
    r_limit = outer_data_radius + 0.35

    fig = plt.figure(figsize=(14, 9.5), facecolor="white")
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")  # 0° à droite
    ax.set_theta_direction(1)        # longitudes croissantes dans le sens anti-horaire
    ax.set_ylim(0, r_limit)
    ax.set_facecolor("white")
    ax.grid(False)

    # Fond alterné des secteurs de 5° centrés sur 0°, 5°, 10°... (hors Terre).
    for k in range(n_sectors):
        if k % 2 == 0:
            ax.bar(
                np.deg2rad(k * SECTOR_WIDTH_DEG),
                r_limit - EARTH_RADIUS,
                width=np.deg2rad(SECTOR_WIDTH_DEG),
                bottom=EARTH_RADIUS,
                color="#f1f5f9",
                edgecolor="none",
                align="center",
                zorder=0,
            )

    # Limites des secteurs : demi-multiples de 5° (2,5°, 7,5°, ...).
    for k in range(n_sectors):
        theta = np.deg2rad(k * SECTOR_WIDTH_DEG + half_sector)
        ax.plot(
            [theta, theta],
            [EARTH_RADIUS, r_limit],
            color="#cbd5e1",
            linewidth=0.4,
            alpha=0.8,
            zorder=1,
        )

    # Graduations de longitude tous les 30°.
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 30)))
    ax.set_xticklabels([f"{deg}°" for deg in range(0, 360, 30)], fontsize=10)
    ax.tick_params(axis="x", pad=6)
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)

    # Disque terrestre : océans + terres émergées projetées.
    draw_earth_surface(ax, land_rings)

    # Cercles des satellites : tri par âge croissant dans chaque secteur,
    # tous alignés sur le rayon médiateur (angle central) du secteur.
    for sector_index, group in enumerate(sectors.values()):
        ordered = sorted(group, key=lambda sat: (sat.age_years, sat.name))
        theta = np.deg2rad(sector_index * SECTOR_WIDTH_DEG)
        for rank, sat in enumerate(ordered):
            radius = FIRST_RADIUS + rank * RADIUS_STEP
            color = colors[age_bin_index(sat.age_years)]
            ax.scatter(
                [theta],
                [radius],
                s=78,
                color=color,
                edgecolors="#0f172a",
                linewidths=0.55,
                zorder=5,
            )

    # Légende des tranches d'âge (avec effectifs).
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=9,
            markerfacecolor=colors[idx],
            markeredgecolor="#0f172a",
            markeredgewidth=0.6,
            label=f"{AGE_LABELS[idx]} ({counts[idx]})",
        )
        for idx in range(len(AGE_LABELS))
    ]
    legend = ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        title="Tranche d'âge (nombre de satellites)",
        frameon=True,
        fontsize=10,
        title_fontsize=11,
    )
    legend.get_frame().set_edgecolor("#cbd5e1")

    fig.subplots_adjust(left=0.04, right=0.76, top=0.98, bottom=0.05)

    fig.savefig(output_path, dpi=150)
    print(f"[5/7] Vue par secteurs enregistrée dans {output_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Étape 6 : export CSV
# ---------------------------------------------------------------------------


def format_inclination(value: float) -> str:
    """Formate l'inclinaison sans masquer les très faibles valeurs par 0.00.

    Deux décimales au-dessus de 0,01°, quatre décimales en dessous pour que les
    faibles inclinaisons restent visibles dans le CSV.
    """
    if 0.0 < abs(value) < 0.01:
        return f"{value:.4f}"
    return f"{value:.2f}"


def write_csv(
    satellites: list[GeoInfo],
    output_path: Path = OUTPUT_CSV,
) -> None:
    """Écrit un CSV des satellites triés par âge croissant.

    Colonnes : nom du satellite, âge (années, 1 décimale), longitude de
    positionnement (degrés, 2 décimales), inclinaison (degrés, 2 décimales, ou
    4 décimales pour les valeurs inférieures à 0,01°), opérateur et
    constructeur (d'après Satbeams).
    """
    ordered = sorted(satellites, key=lambda sat: (sat.age_years, sat.name))
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "nom_satellite",
                "age_annees",
                "longitude_deg",
                "inclinaison_deg",
                "operateur",
                "constructeur",
            ]
        )
        for sat in ordered:
            writer.writerow(
                [
                    sat.name,
                    f"{sat.age_years:.1f}",
                    f"{sat.longitude_deg:.2f}",
                    format_inclination(sat.inclination_deg),
                    sat.operator_name,
                    sat.manufacturer_name,
                ]
            )
    print(f"[7/7] Fichier CSV enregistré dans {output_path}")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classe les satellites géostationnaires par tranche d'âge."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="affiche le graphique dans une fenêtre interactive (bloquant)",
    )
    parser.add_argument(
        "--refresh-satbeams",
        action="store_true",
        help="force le rechargement des métadonnées opérateur/constructeur depuis Satbeams",
    )
    args = parser.parse_args()

    # Étape 1
    geo_path = download_geo_file()

    # Étape 2
    now = datetime.now(timezone.utc)
    satellites, total, rejected_inc, rejected_drift = load_and_filter_satellites(geo_path, now)
    print(f"[2/7] {total} satellites chargés avec Skyfield.")
    print(f"      - éliminés (inclinaison > {MAX_INCLINATION_DEG:g}°) : {rejected_inc}")
    print(f"      - éliminés (dérapage > {MAX_DRIFT_DEG_PER_DAY:g}°/jour) : {rejected_drift}")
    print(f"      - satellites géostationnaires maintenus à poste retenus : {len(satellites)}")

    # Étape 3 : opérateur et constructeur (Satbeams)
    satbeams_metadata = load_satbeams_metadata(refresh=args.refresh_satbeams)
    matched = enrich_with_satbeams(satellites, satbeams_metadata)
    print(f"      - satellites appariés à une fiche Satbeams : {matched}/{len(satellites)}")

    # Étapes 4 à 7
    counts = bin_ages(satellites)
    print(f"[4/7] Âges calculés au {now.date().isoformat()} ; répartition :")
    for label, count in zip(AGE_LABELS, counts):
        print(f"      {label:<16s} : {count:3d}")

    plot_histogram(counts, show=args.show)
    plot_sector_view(satellites, counts, show=args.show)
    write_csv(satellites)


if __name__ == "__main__":
    main()
