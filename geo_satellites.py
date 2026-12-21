#!/usr/bin/env python3
"""Classification des satellites géostationnaires par tranche d'âge.

Étapes :
1. Téléchargement du fichier ``geo.txt`` (groupe GEO) depuis Celestrak.
2. Lecture du fichier avec Skyfield et filtrage :
   - suppression des satellites d'inclinaison > 15° ;
   - suppression des satellites dont le dérapage en longitude est trop rapide
     pour être considérés comme maintenus à poste.
3. Récupération de l'opérateur, du constructeur, de la date de lancement et
   des bandes/transpondeurs depuis Satbeams (API publique, caches locaux).
4. Calcul de l'âge de chaque satellite à partir de la date de lancement
   Satbeams lorsqu'elle est disponible, sinon d'une estimation annuelle
   explicitement identifiée dans le CSV.
5. Affichage (et enregistrement) d'un histogramme par tranches d'âge.
6. Vue polaire « Terre vue de dessus » : secteurs de longitude de 5°, satellites
   du secteur disposés radialement du plus jeune au plus ancien, colorés par
   tranche d'âge.
7. Export CSV des satellites triés par âge croissant, avec NORAD, date de
   lancement, précision de l'âge et bandes/transpondeurs.

Usage :
    python3 geo_satellites.py          # enregistre les graphiques et le CSV
    python3 geo_satellites.py --show   # affiche aussi les fenêtres interactives
    python3 geo_satellites.py --offline  # utilise uniquement les fichiers locaux
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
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
BANDS_CACHE = BASE_DIR / "satbeams_bands_cache.json"
SATBEAMS_API_URL = "https://satbeams.com/api/v1/satellites"
SATBEAMS_CHANNELS_URL = "https://satbeams.com/api/v1/channels"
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

# Conversion des durées en années et fraîcheur du cache Satbeams.
YEAR_SECONDS = 365.25 * 86400.0
SATBEAMS_CACHE_VERSION = 2
SATBEAMS_CACHE_MAX_AGE = timedelta(hours=24)
BANDS_CACHE_VERSION = 1
BANDS_PAGE_SIZE = 500
BAND_ORDER = ["C", "Ku", "Ka", "L", "S", "X", "K", "Q", "V", "E"]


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
    launch_date: date | None = None
    age_precision: str = "annee"  # ``jour`` ou ``annee``
    cospar_number: str = ""
    operator_name: str = ""
    manufacturer_name: str = ""
    satbeams_norad_id: int | None = None
    bands: str = ""


# ---------------------------------------------------------------------------
# Étape 1 : récupération du fichier geo.txt
# ---------------------------------------------------------------------------


def validate_tle_content(content: str) -> int:
    """Valide un catalogue TLE à trois lignes et retourne son nombre de satellites."""
    lines = [line for line in content.splitlines() if line.strip()]
    if not lines or len(lines) % 3:
        raise ValueError("le catalogue Celestrak ne contient pas de blocs TLE complets")
    for offset in range(0, len(lines), 3):
        if not lines[offset + 1].startswith("1 ") or not lines[offset + 2].startswith("2 "):
            raise ValueError(f"bloc TLE invalide à la ligne {offset + 1}")
    return len(lines) // 3


def download_geo_file(
    url: str = CELESTRAK_GEO_URL,
    destination: Path = GEO_FILE,
    timeout: float = 30.0,
    *,
    offline: bool = False,
    allow_stale: bool = False,
) -> Path:
    """Télécharge le catalogue GEO, sans utiliser de fichier obsolète implicitement.

    ``offline`` impose l'utilisation du fichier local. ``allow_stale`` autorise
    explicitement ce repli lorsque le téléchargement échoue.
    """
    if offline:
        if not destination.exists():
            raise RuntimeError(
                f"Mode hors ligne : le fichier local {destination} est introuvable."
            )
        try:
            validate_tle_content(destination.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Fichier TLE local invalide {destination} : {exc}") from exc
        print(f"[1/7] Mode hors ligne : utilisation explicite de {destination.name}.")
        return destination

    headers = {"User-Agent": "geo-satellites-age-classifier/1.0"}
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        content = response.text
        count = validate_tle_content(content)
        destination.write_text(content, encoding="utf-8")
        print(f"[1/7] Fichier {destination.name} téléchargé depuis Celestrak "
              f"({count} satellites).")
        return destination
    except (requests.RequestException, ValueError, OSError) as exc:
        if allow_stale and destination.exists():
            try:
                validate_tle_content(destination.read_text(encoding="utf-8"))
            except (OSError, ValueError) as local_exc:
                raise RuntimeError(
                    f"Le fichier TLE local {destination} est invalide : {local_exc}"
                ) from local_exc
            print(
                f"[1/7] AVERTISSEMENT : téléchargement impossible ({exc}) ; "
                f"utilisation explicite et potentiellement obsolète de {destination.name}."
            )
            return destination
        raise RuntimeError(
            f"Impossible de récupérer un catalogue valide depuis {url} : {exc}. "
            "Utilisez --offline ou --allow-stale pour autoriser le fichier local."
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


def cospar_from_intldesg(intldesg: str) -> str:
    """Convertit un identifiant international TLE en COSPAR ``AAAA-NNNX``."""
    designator = (intldesg or "").strip().upper()
    if len(designator) < 5 or not designator[:5].isdigit():
        return ""
    year = launch_year_from_intldesg(designator)
    if year is None:
        return ""
    return f"{year:04d}-{int(designator[2:5]):03d}{designator[5:].strip()}"


def parse_launch_date(value: object) -> date | None:
    """Convertit une date ISO Satbeams en date, sans lever d'exception."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.date()


def parse_datetime(value: object) -> datetime | None:
    """Convertit une date ISO en datetime UTC, ou retourne ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def calculate_age(
    now: datetime,
    launch_year: int,
    launch_date: date | None = None,
) -> tuple[float, str]:
    """Retourne ``(âge en années, précision)`` pour une date ou une année.

    Une date Satbeams donne une précision au jour. Sans date exacte, le 1er
    juillet de l'année TLE est utilisé et la précision est ``annee``.
    """
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    if launch_date is None:
        launch = datetime(launch_year, 7, 1, tzinfo=timezone.utc)
        precision = "annee"
    else:
        launch = datetime.combine(launch_date, time.min, tzinfo=timezone.utc)
        precision = "jour"
    age = max(0.0, (now - launch).total_seconds() / YEAR_SECONDS)
    return age, precision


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
    # Les tables internes garantissent aussi l'absence de téléchargement en mode hors ligne.
    ts = load.timescale(builtin=True)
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

        # Estimation initiale ; l'enrichissement Satbeams peut la remplacer par
        # une date de lancement exacte et passer la précision à ``jour``.
        age_years, age_precision = calculate_age(now, launch_year)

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
                age_precision=age_precision,
                cospar_number=cospar_from_intldesg(model.intldesg),
            )
        )

    return kept, total, rejected_inclination, rejected_drift


# ---------------------------------------------------------------------------
# Étape 3 : métadonnées Satbeams (opérateur, constructeur et lancement)
# ---------------------------------------------------------------------------


def _text(value: object) -> str:
    """Normalise une chaîne JSON sans propager de ``None``."""
    if value is None:
        return ""
    return value.strip() if isinstance(value, str) else str(value).strip()


def read_satbeams_cache(
    cache_path: Path,
) -> tuple[dict[int, dict[str, str]], datetime | None, int | None]:
    """Lit et valide un cache Satbeams.

    Retourne les métadonnées indexées par NORAD, leur date de collecte et la
    version du schéma. Une erreur de structure est signalée par ``ValueError``.
    """
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("satellites"), dict):
        raise ValueError("le cache Satbeams doit contenir un objet 'satellites'")
    fetched_at = parse_datetime(payload.get("fetched_at"))
    version = payload.get("version")
    if version is not None and (not isinstance(version, int) or isinstance(version, bool)):
        raise ValueError("la version du cache Satbeams doit être un entier")

    fields = ("satbeams_name", "operator", "manufacturer", "model", "cospar_number", "launch_date")
    metadata: dict[int, dict[str, str]] = {}
    for raw_norad, entry in payload["satellites"].items():
        try:
            norad = int(raw_norad)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"numéro NORAD de cache invalide : {raw_norad!r}") from exc
        if not isinstance(entry, dict):
            raise ValueError(f"fiche Satbeams invalide pour NORAD {norad}")
        normalized: dict[str, str] = {}
        for field in fields:
            value = entry.get(field, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise ValueError(f"champ '{field}' invalide pour NORAD {norad}")
            normalized[field] = value.strip()
        metadata[norad] = normalized
    return metadata, fetched_at, version


def satbeams_cache_is_fresh(
    fetched_at: datetime | None,
    version: int | None,
    now: datetime,
) -> bool:
    """Indique si le cache est assez récent et au schéma courant."""
    if version != SATBEAMS_CACHE_VERSION or fetched_at is None:
        return False
    return timedelta(0) <= now - fetched_at <= SATBEAMS_CACHE_MAX_AGE


def fetch_satbeams_metadata(
    timeout: float = 60.0,
) -> dict[int, dict[str, str]]:
    """Récupère les fiches GEO Satbeams et valide leur structure."""
    headers = {"User-Agent": "geo-satellites-age-classifier/1.0", "Accept": "application/json"}
    metadata: dict[int, dict[str, str]] = {}
    offset = 0
    while True:
        response = requests.get(
            SATBEAMS_API_URL,
            params={"orbit": "GEO", "limit": 500, "offset": offset},
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise ValueError("réponse Satbeams sans objet 'data'")
        data = payload["data"]
        batch = data.get("satellites") or []
        if not isinstance(batch, list):
            raise ValueError("la liste 'satellites' de Satbeams est invalide")
        if not batch:
            if data.get("total"):
                raise ValueError("Satbeams a retourné une page vide malgré des résultats")
            break

        for item in batch:
            if not isinstance(item, dict):
                raise ValueError("fiche Satbeams non objet")
            raw_norad = item.get("norad_number")
            if raw_norad is None:
                continue
            try:
                norad = int(raw_norad)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"numéro NORAD Satbeams invalide : {raw_norad!r}") from exc
            raw_launch_date = item.get("launch_date") or ""
            launch_date = parse_launch_date(raw_launch_date)
            metadata[norad] = {
                "satbeams_name": _text(item.get("name")),
                "operator": _text(item.get("operator_name")),
                "manufacturer": _text(item.get("manufacturer_name")),
                "model": _text(item.get("model_name")),
                "cospar_number": _text(item.get("cospar_number")).upper(),
                "launch_date": launch_date.isoformat() if launch_date else "",
            }

        offset += len(batch)
        total = data.get("total")
        if total is not None:
            try:
                total = int(total)
            except (TypeError, ValueError) as exc:
                raise ValueError("total Satbeams invalide") from exc
            if offset >= total:
                break
        if len(batch) < 500:
            break
    return metadata


def write_satbeams_cache(
    cache_path: Path,
    metadata: dict[int, dict[str, str]],
    fetched_at: datetime,
) -> None:
    """Écrit un cache Satbeams versionné et daté."""
    payload = {
        "version": SATBEAMS_CACHE_VERSION,
        "source": "https://satbeams.com/satellites (API /api/v1/satellites?orbit=GEO)",
        "fetched_at": fetched_at.isoformat(),
        "satellites": {str(norad): entry for norad, entry in sorted(metadata.items())},
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_satbeams_metadata(
    cache_path: Path = SATBEAMS_CACHE,
    refresh: bool = False,
    timeout: float = 60.0,
    *,
    offline: bool = False,
    allow_stale: bool = False,
    now: datetime | None = None,
) -> dict[int, dict[str, str]]:
    """Charge des métadonnées Satbeams fraîches ou explicitement autorisées.

    Un cache de moins de 24 h au schéma courant est réutilisé. Un cache plus
    ancien n'est pas utilisé silencieusement : il faut ``allow_stale`` ou
    ``offline``. Sans cache et sans réseau, les métadonnées restent optionnelles
    et un avertissement indique que les âges seront estimés par année.
    """
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    cached: dict[int, dict[str, str]] | None = None
    fetched_at: datetime | None = None
    version: int | None = None
    cache_error: Exception | None = None
    if cache_path.exists():
        try:
            cached, fetched_at, version = read_satbeams_cache(cache_path)
        except (OSError, ValueError, TypeError) as exc:
            cache_error = exc
            print(f"[3/7] AVERTISSEMENT : cache Satbeams invalide ({exc}).")

    if offline:
        if cached is not None:
            print("[3/7] Mode hors ligne : cache Satbeams utilisé explicitement (peut être obsolète).")
            return cached
        if cache_error is not None:
            raise RuntimeError(f"Cache Satbeams invalide en mode hors ligne : {cache_error}") from cache_error
        print("[3/7] AVERTISSEMENT : mode hors ligne sans cache Satbeams ; métadonnées absentes.")
        return {}

    if cached is not None and not refresh and satbeams_cache_is_fresh(fetched_at, version, now):
        print(f"[3/7] Cache Satbeams à jour (collecté le {fetched_at.isoformat()}).")
        return cached

    try:
        metadata = fetch_satbeams_metadata(timeout=timeout)
    except (requests.RequestException, ValueError, TypeError) as exc:
        if cached is not None and allow_stale:
            print(
                f"[3/7] AVERTISSEMENT : API Satbeams indisponible ({exc}) ; "
                "utilisation explicite du cache potentiellement obsolète."
            )
            return cached
        if cached is not None or cache_error is not None or refresh:
            raise RuntimeError(
                f"Impossible d'actualiser les métadonnées Satbeams : {exc}. "
                "Utilisez --allow-stale ou --offline pour autoriser le cache local."
            ) from exc
        print(
            f"[3/7] AVERTISSEMENT : API Satbeams indisponible ({exc}) ; "
            "métadonnées absentes, âges estimés par année."
        )
        return {}

    try:
        write_satbeams_cache(cache_path, metadata, now)
    except OSError as exc:
        print(f"[3/7] AVERTISSEMENT : impossible d'écrire le cache Satbeams ({exc}).")
    print(f"[3/7] Métadonnées Satbeams récupérées pour {len(metadata)} satellites GEO.")
    return metadata


def enrich_with_satbeams(
    satellites: list[GeoInfo],
    metadata: dict[int, dict[str, str]],
    now: datetime | None = None,
) -> int:
    """Enrichit les satellites par NORAD ou COSPAR et calcule leurs âges."""
    now = now or datetime.now(timezone.utc)
    by_cospar = {
        entry["cospar_number"].upper(): (norad, entry)
        for norad, entry in metadata.items()
        if entry.get("cospar_number")
    }
    matched = 0
    for sat in satellites:
        # Réinitialise les champs pour que deux enrichissements successifs restent cohérents.
        sat.operator_name = ""
        sat.manufacturer_name = ""
        sat.launch_date = None
        sat.satbeams_norad_id = None
        sat.bands = ""
        sat.age_years, sat.age_precision = calculate_age(now, sat.launch_year)
        entry_norad = sat.norad_id
        entry = metadata.get(entry_norad)
        if entry is None and sat.cospar_number:
            entry_norad, entry = by_cospar.get(sat.cospar_number.upper(), (None, None))
        if entry is None or entry_norad is None:
            continue

        matched += 1
        sat.satbeams_norad_id = entry_norad
        sat.operator_name = entry.get("operator", "")
        sat.manufacturer_name = entry.get("manufacturer", "")
        launch_date = parse_launch_date(entry.get("launch_date", ""))
        if launch_date is not None and launch_date.year != sat.launch_year:
            print(
                f"      AVERTISSEMENT : date Satbeams incohérente pour {sat.name} ; "
                "estimation annuelle conservée."
            )
            launch_date = None
        sat.launch_date = launch_date
        sat.age_years, sat.age_precision = calculate_age(now, sat.launch_year, launch_date)
    return matched


# ---------------------------------------------------------------------------
# Bandes de fréquences et transpondeurs Satbeams
# ---------------------------------------------------------------------------


def normalize_band(value: object) -> str:
    """Normalise les libellés de bandes Satbeams sans changer les bandes inconnues."""
    band = _text(value)
    if not band:
        return ""
    compact = band.upper().replace("-", "").replace(" ", "")
    if compact.endswith("BAND"):
        compact = compact[:-4]
    canonical = {
        "C": "C",
        "KU": "Ku",
        "KA": "Ka",
        "L": "L",
        "S": "S",
        "X": "X",
        "K": "K",
        "Q": "Q",
        "V": "V",
        "E": "E",
    }
    return canonical.get(compact, band)


def format_band_counts(counts: dict[str, int]) -> str:
    """Formate les compteurs sous la forme ``C:5,Ku:10``."""
    order = {band: index for index, band in enumerate(BAND_ORDER)}
    bands = sorted(
        (band for band, count in counts.items() if count > 0),
        key=lambda band: (order.get(band, len(order)), band),
    )
    return ",".join(f"{band}:{counts[band]}" for band in bands)


def fetch_band_counts(norad_id: int, timeout: float = 30.0) -> dict[str, int]:
    """Récupère le nombre de transpondeurs uniques par bande pour un NORAD."""
    headers = {"User-Agent": "geo-satellites-age-classifier/1.0", "Accept": "application/json"}
    band_ids: dict[str, set[object]] = {}
    offset = 0
    total: int | None = None

    while True:
        response = requests.get(
            SATBEAMS_CHANNELS_URL,
            params={"norad": norad_id, "limit": BANDS_PAGE_SIZE, "offset": offset},
            headers=headers,
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            raise ValueError("réponse Satbeams channels sans objet 'data'")
        data = payload["data"]
        batch = data.get("transponders") or []
        if not isinstance(batch, list):
            raise ValueError("la liste 'transponders' de Satbeams est invalide")
        if not batch:
            try:
                remaining = int(data.get("total") or 0)
            except (TypeError, ValueError) as exc:
                raise ValueError("total Satbeams channels invalide") from exc
            if remaining > offset:
                raise ValueError("Satbeams a retourné une page de transpondeurs vide")
            break

        if total is None and data.get("total") is not None:
            try:
                total = int(data["total"])
            except (TypeError, ValueError) as exc:
                raise ValueError("total Satbeams channels invalide") from exc

        for item in batch:
            if not isinstance(item, dict):
                raise ValueError("transpondeur Satbeams non objet")
            band = normalize_band(item.get("band"))
            if not band:
                continue
            identifier = item.get("id")
            if identifier is None:
                identifier = (
                    item.get("frequency"),
                    item.get("polarisation"),
                    item.get("beam_id"),
                    item.get("tid"),
                    item.get("nid"),
                )
            try:
                hash(identifier)
            except TypeError:
                identifier = json.dumps(identifier, sort_keys=True, default=str)
            band_ids.setdefault(band, set()).add(identifier)

        offset += len(batch)
        if total is not None and offset >= total:
            break
        if total is None and len(batch) < BANDS_PAGE_SIZE:
            break

    return {band: len(identifiers) for band, identifiers in band_ids.items()}


def fetch_band_transponders(norad_id: int, timeout: float = 30.0) -> str:
    """Retourne la chaîne de bandes et compteurs pour un satellite."""
    return format_band_counts(fetch_band_counts(norad_id, timeout=timeout))


def read_bands_cache(cache_path: Path) -> dict[int, str]:
    """Lit le cache des bandes ; la présence d'une clé vaut donnée récupérée."""
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("version") != BANDS_CACHE_VERSION
        or not isinstance(payload.get("satellites"), dict)
    ):
        raise ValueError("cache des bandes Satbeams invalide ou version non supportée")
    cached: dict[int, str] = {}
    for raw_norad, bands in payload["satellites"].items():
        try:
            norad = int(raw_norad)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"NORAD de cache des bandes invalide : {raw_norad!r}") from exc
        if not isinstance(bands, str):
            raise ValueError(f"valeur de bandes invalide pour NORAD {norad}")
        cached[norad] = bands
    return cached


def write_bands_cache(cache_path: Path, cached: dict[int, str], fetched_at: datetime) -> None:
    """Écrit le cache des bandes, y compris les résultats vides."""
    payload = {
        "version": BANDS_CACHE_VERSION,
        "source": SATBEAMS_CHANNELS_URL,
        "fetched_at": fetched_at.isoformat(),
        "satellites": {str(norad): cached[norad] for norad in sorted(cached)},
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def enrich_band_transponders(
    satellites: list[GeoInfo],
    cache_path: Path = BANDS_CACHE,
    *,
    offline: bool = False,
    refresh: bool = False,
    allow_stale: bool = False,
    timeout: float = 30.0,
    now: datetime | None = None,
) -> int:
    """Remplit les bandes depuis Satbeams et met en cache les résultats.

    Une chaîne vide dans le cache signifie qu'aucun transpondeur n'a été trouvé.
    En mode hors ligne, seules les valeurs déjà en cache sont utilisées.
    """
    cached: dict[int, str] = {}
    if cache_path.exists():
        try:
            cached = read_bands_cache(cache_path)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[3/7] AVERTISSEMENT : cache des bandes invalide ({exc}).")

    if offline:
        missing = 0
        for sat in satellites:
            norad = sat.satbeams_norad_id
            sat.bands = cached.get(norad, "") if norad is not None else ""
            if norad is not None and norad not in cached:
                missing += 1
        if missing:
            print(
                f"[3/7] AVERTISSEMENT : mode hors ligne, bandes absentes du cache "
                f"pour {missing} satellites."
            )
        return 0

    now = now or datetime.now(timezone.utc)
    updated = 0
    for index, sat in enumerate(satellites, start=1):
        norad = sat.satbeams_norad_id
        if norad is None:
            sat.bands = ""
            continue
        if not refresh and norad in cached:
            sat.bands = cached[norad]
            continue
        try:
            bands = fetch_band_transponders(norad, timeout=timeout)
        except (requests.RequestException, ValueError, TypeError, OSError) as exc:
            if allow_stale and norad in cached:
                sat.bands = cached[norad]
                print(
                    f"      AVERTISSEMENT : bandes Satbeams indisponibles pour NORAD {norad} "
                    f"({exc}) ; utilisation explicite du cache obsolète."
                )
            else:
                sat.bands = ""
                print(
                    f"      AVERTISSEMENT : bandes Satbeams indisponibles pour NORAD {norad} "
                    f"({exc})."
                )
            continue
        cached[norad] = bands
        sat.bands = bands
        updated += 1
        if updated % 25 == 0:
            print(f"      - bandes récupérées pour {index}/{len(satellites)} satellites.")

    if updated:
        try:
            write_bands_cache(cache_path, cached, now)
        except OSError as exc:
            print(f"[3/7] AVERTISSEMENT : impossible d'écrire le cache des bandes ({exc}).")
    return updated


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
    *,
    offline: bool = False,
) -> Path:
    """Retourne un GeoJSON Natural Earth valide, sans réseau en mode hors ligne."""
    if path.exists():
        return path
    if offline:
        print(f"      AVERTISSEMENT : mode hors ligne, {path.name} est absent ; carte sans continents.")
        return path
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("features"), list):
            raise ValueError("GeoJSON Natural Earth sans liste 'features'")
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except (requests.RequestException, OSError, ValueError, TypeError) as exc:
        print(f"      AVERTISSEMENT : impossible de charger les terres émergées ({exc}) ; carte sans continents.")
    return path


def load_land_rings(
    path: Path = LAND_GEOJSON,
    *,
    offline: bool = False,
) -> list[list[tuple[float, float]]]:
    """Charge les anneaux GeoJSON en signalant les fichiers invalides."""
    data_path = ensure_land_geojson(path, offline=offline)
    if not data_path.exists():
        return []
    try:
        data = json.loads(data_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("features"), list):
            raise ValueError("le GeoJSON doit contenir une liste 'features'")
        rings: list[list[tuple[float, float]]] = []
        for feature in data["features"]:
            if not isinstance(feature, dict):
                continue
            geometry = feature.get("geometry") or {}
            if not isinstance(geometry, dict):
                continue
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
                    try:
                        points = [(float(point[0]), float(point[1])) for point in ring]
                    except (TypeError, ValueError, IndexError):
                        continue
                    if len(points) >= 3:
                        rings.append(points)
        return rings
    except (OSError, ValueError, TypeError) as exc:
        print(f"      AVERTISSEMENT : GeoJSON invalide ({exc}) ; carte sans continents.")
        return []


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
    *,
    offline: bool = False,
) -> None:
    """Trace la Terre vue du pôle Nord avec les satellites par secteur de 5°.

    Chaque secteur est centré sur un multiple de 5° : le secteur 0° regroupe les
    longitudes comprises entre -2,5° et +2,5°, le secteur 5° entre +2,5° et
    +7,5°, etc. Dans chaque secteur, les satellites sont alignés sur le rayon
    médiateur du secteur et empilés radialement du plus jeune (près de la Terre)
    au plus ancien (vers l'extérieur). Leur couleur indique leur tranche d'âge.
    """
    if not satellites:
        # Écrase aussi un ancien PNG : ne jamais laisser une sortie obsolète.
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.text(
            0.5,
            0.5,
            "Aucun satellite géostationnaire retenu",
            ha="center",
            va="center",
            fontsize=16,
        )
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        print(f"[5/7] Vue par secteurs enregistrée dans {output_path} (aucun satellite)")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return

    n_sectors = int(round(360.0 / SECTOR_WIDTH_DEG))
    half_sector = SECTOR_WIDTH_DEG / 2.0
    colors = age_bin_colors()
    land_rings = load_land_rings(offline=offline)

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
    """Écrit un CSV traçable, trié par âge croissant.

    L'âge est écrit avec trois décimales. ``age_precision`` distingue une date
    exacte au jour d'une estimation annuelle ; ``date_lancement`` est vide dans
    ce second cas afin de ne pas fabriquer de date précise. La colonne
    ``bandes_transpondeurs`` contient les compteurs Satbeams sous la forme
    ``C:5,Ku:10``.
    """
    ordered = sorted(satellites, key=lambda sat: (sat.age_years, sat.name, sat.norad_id))
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "nom_satellite",
                "norad_id",
                "age_annees",
                "age_precision",
                "date_lancement",
                "annee_lancement",
                "longitude_deg",
                "inclinaison_deg",
                "operateur",
                "constructeur",
                "bandes_transpondeurs",
            ]
        )
        for sat in ordered:
            writer.writerow(
                [
                    sat.name,
                    sat.norad_id,
                    f"{sat.age_years:.3f}",
                    sat.age_precision,
                    sat.launch_date.isoformat() if sat.launch_date else "",
                    sat.launch_year,
                    f"{sat.longitude_deg:.2f}",
                    format_inclination(sat.inclination_deg),
                    sat.operator_name,
                    sat.manufacturer_name,
                    sat.bands,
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
        help="affiche les graphiques dans des fenêtres interactives (bloquant)",
    )
    parser.add_argument(
        "--refresh-satbeams",
        action="store_true",
        help="force le rechargement des métadonnées Satbeams et des bandes/transpondeurs",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="n'effectue aucun téléchargement et utilise explicitement les fichiers locaux",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="autorise le repli sur un fichier local obsolète si le réseau échoue",
    )
    args = parser.parse_args()
    if args.offline and args.refresh_satbeams:
        parser.error("--offline et --refresh-satbeams sont incompatibles")

    now = datetime.now(timezone.utc)
    try:
        # Étape 1 : par défaut, un échec réseau est une erreur, pas un repli silencieux.
        geo_path = download_geo_file(offline=args.offline, allow_stale=args.allow_stale)

        # Étape 2
        satellites, total, rejected_inc, rejected_drift = load_and_filter_satellites(geo_path, now)
        print(f"[2/7] {total} satellites chargés avec Skyfield.")
        print(f"      - éliminés (inclinaison > {MAX_INCLINATION_DEG:g}°) : {rejected_inc}")
        print(f"      - éliminés (dérapage > {MAX_DRIFT_DEG_PER_DAY:g}°/jour) : {rejected_drift}")
        print(f"      - satellites géostationnaires maintenus à poste retenus : {len(satellites)}")

        # Étape 3 : métadonnées, dates de lancement et bandes/transpondeurs (Satbeams).
        satbeams_metadata = load_satbeams_metadata(
            refresh=args.refresh_satbeams,
            offline=args.offline,
            allow_stale=args.allow_stale,
            now=now,
        )
        matched = enrich_with_satbeams(satellites, satbeams_metadata, now)
        enrich_band_transponders(
            satellites,
            offline=args.offline,
            refresh=args.refresh_satbeams,
            allow_stale=args.allow_stale,
            now=now,
        )
        exact_ages = sum(sat.age_precision == "jour" for sat in satellites)
        bands_known = sum(bool(sat.bands) for sat in satellites)
        print(f"      - satellites appariés à une fiche Satbeams : {matched}/{len(satellites)}")
        print(f"      - dates de lancement exactes : {exact_ages}/{len(satellites)}")
        print(f"      - satellites avec bandes/transpondeurs : {bands_known}/{len(satellites)}")

        # Étapes 4 à 7
        counts = bin_ages(satellites)
        print(f"[4/7] Âges calculés au {now.date().isoformat()} ; répartition :")
        for label, count in zip(AGE_LABELS, counts):
            print(f"      {label:<16s} : {count:3d}")

        plot_histogram(counts, show=args.show)
        plot_sector_view(satellites, counts, show=args.show, offline=args.offline)
        write_csv(satellites)
    except (RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"Erreur : {exc}\n")


if __name__ == "__main__":
    main()
