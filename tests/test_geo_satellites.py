from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geo_satellites as geo  # noqa: E402


NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
VALID_TLE = """TEST SATELLITE
1 19548U 88091B   26355.34995431 -.00000284  00000+0  00000+0 0  9995
2 19548  12.4621 339.7644 0043885 354.2912 193.0675  1.00274599127261
"""


def make_sat(name: str = "TEST", norad_id: int = 123, launch_year: int = 2020) -> geo.GeoInfo:
    return geo.GeoInfo(
        name=name,
        norad_id=norad_id,
        inclination_deg=1.0,
        drift_deg_per_day=0.01,
        longitude_deg=10.0,
        launch_year=launch_year,
        age_years=0.0,
        cospar_number=f"{launch_year:04d}-001A",
    )


class AgeAndCsvTests(unittest.TestCase):
    def test_launch_identifiers(self) -> None:
        self.assertEqual(geo.launch_year_from_intldesg("88091B"), 1988)
        self.assertEqual(geo.launch_year_from_intldesg("00001A"), 2000)
        self.assertIsNone(geo.launch_year_from_intldesg(""))
        self.assertEqual(geo.cospar_from_intldesg("88091B"), "1988-091B")
        self.assertEqual(geo.cospar_from_intldesg("00001A"), "2000-001A")
        self.assertEqual(
            geo.parse_launch_date("2020-07-05T23:30:00-05:00"), date(2020, 7, 6)
        )

    def test_exact_date_and_annual_estimate_are_distinguished(self) -> None:
        exact_age, exact_precision = geo.calculate_age(NOW, 2020, date(2020, 7, 5))
        expected_exact = (
            NOW - datetime(2020, 7, 5, tzinfo=timezone.utc)
        ).total_seconds() / geo.YEAR_SECONDS
        self.assertAlmostEqual(exact_age, expected_exact)
        self.assertEqual(exact_precision, "jour")

        estimated_age, estimated_precision = geo.calculate_age(NOW, 2020)
        expected_estimate = (
            NOW - datetime(2020, 7, 1, tzinfo=timezone.utc)
        ).total_seconds() / geo.YEAR_SECONDS
        self.assertAlmostEqual(estimated_age, expected_estimate)
        self.assertEqual(estimated_precision, "annee")
        self.assertNotEqual(exact_age, estimated_age)

    def test_enrichment_uses_cospar_and_exact_launch_date(self) -> None:
        sat = make_sat(norad_id=999)
        metadata = {
            123: {
                "operator": "Operateur",
                "manufacturer": "Constructeur",
                "cospar_number": "2020-001A",
                "launch_date": "2020-07-05T00:00:00Z",
            }
        }
        matched = geo.enrich_with_satbeams([sat], metadata, NOW)
        self.assertEqual(matched, 1)
        self.assertEqual(sat.operator_name, "Operateur")
        self.assertEqual(sat.launch_date, date(2020, 7, 5))
        self.assertEqual(sat.age_precision, "jour")

    def test_inconsistent_launch_year_falls_back_to_estimate(self) -> None:
        sat = make_sat(launch_year=2020)
        metadata = {
            123: {
                "cospar_number": "2020-001A",
                "launch_date": "2021-07-05T00:00:00Z",
            }
        }
        with redirect_stdout(io.StringIO()):
            geo.enrich_with_satbeams([sat], metadata, NOW)
        self.assertIsNone(sat.launch_date)
        self.assertEqual(sat.age_precision, "annee")

    def test_csv_contains_norad_date_and_precision(self) -> None:
        exact = make_sat(name="EXACT", norad_id=123)
        exact.age_years = 6.0
        exact.launch_date = date(2020, 7, 5)
        exact.age_precision = "jour"
        estimated = make_sat(name="ESTIMÉ", norad_id=456)
        estimated.age_years = 7.0
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "satellites.csv"
            with redirect_stdout(io.StringIO()):
                geo.write_csv([estimated, exact], output)
            with output.open(encoding="utf-8", newline="") as handle:
                rows = {row["nom_satellite"]: row for row in csv.DictReader(handle)}
        self.assertEqual(rows["EXACT"]["norad_id"], "123")
        self.assertEqual(rows["EXACT"]["date_lancement"], "2020-07-05")
        self.assertEqual(rows["EXACT"]["age_precision"], "jour")
        self.assertEqual(len(rows["EXACT"]["age_annees"].split(".")[1]), 3)
        self.assertEqual(rows["ESTIMÉ"]["norad_id"], "456")
        self.assertEqual(rows["ESTIMÉ"]["date_lancement"], "")
        self.assertEqual(rows["ESTIMÉ"]["age_precision"], "annee")

    def test_age_bin_boundaries(self) -> None:
        satellites = []
        for index, age in enumerate([0, 1, 2, 3, 5, 7, 10, 15, 20]):
            sat = make_sat(name=str(index), norad_id=index)
            sat.age_years = age
            satellites.append(sat)
        self.assertEqual(geo.bin_ages(satellites), [1, 1, 1, 1, 1, 1, 1, 2])
        self.assertEqual(
            [geo.age_bin_index(age) for age in [0, 1, 2, 3, 5, 7, 10, 15, 20]],
            [0, 1, 2, 3, 4, 5, 6, 7, 7],
        )


class ResilienceTests(unittest.TestCase):
    def test_tle_validation(self) -> None:
        self.assertEqual(geo.validate_tle_content(VALID_TLE), 1)
        with self.assertRaises(ValueError):
            geo.validate_tle_content("pas un TLE")

    def test_stale_tle_requires_explicit_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "geo.txt"
            destination.write_text(VALID_TLE, encoding="utf-8")
            with patch.object(geo.requests, "get", side_effect=requests.ConnectionError("down")):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        geo.download_geo_file(destination=destination)
                    self.assertEqual(
                        geo.download_geo_file(destination=destination, allow_stale=True),
                        destination,
                    )
                    self.assertEqual(
                        geo.download_geo_file(destination=destination, offline=True),
                        destination,
                    )

    def test_invalid_stale_tle_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "geo.txt"
            destination.write_text("fichier invalide", encoding="utf-8")
            with patch.object(geo.requests, "get", side_effect=requests.ConnectionError("down")):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        geo.download_geo_file(destination=destination, allow_stale=True)

    def test_malformed_satbeams_cache_does_not_escape_as_json_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.json"
            cache.write_text("{pas du JSON", encoding="utf-8")
            with patch.object(
                geo, "fetch_satbeams_metadata", side_effect=requests.ConnectionError("down")
            ):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        geo.load_satbeams_metadata(cache_path=cache, now=NOW)
                    with self.assertRaises(RuntimeError):
                        geo.load_satbeams_metadata(cache_path=cache, offline=True, now=NOW)

    def test_stale_satbeams_cache_requires_explicit_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.json"
            metadata = {123: {"operator": "Ancien", "launch_date": "2020-07-05"}}
            geo.write_satbeams_cache(cache, metadata, NOW - timedelta(days=2))
            with patch.object(
                geo, "fetch_satbeams_metadata", side_effect=requests.ConnectionError("down")
            ):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):
                        geo.load_satbeams_metadata(cache_path=cache, now=NOW)
                    loaded = geo.load_satbeams_metadata(
                        cache_path=cache, allow_stale=True, now=NOW
                    )
                    self.assertEqual(loaded[123]["operator"], "Ancien")
                    self.assertEqual(loaded[123]["launch_date"], "2020-07-05")

    def test_fresh_satbeams_cache_avoids_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.json"
            metadata = {123: {"operator": "Recent", "launch_date": "2020-07-05"}}
            geo.write_satbeams_cache(cache, metadata, NOW)
            with patch.object(geo, "fetch_satbeams_metadata") as fetch:
                with redirect_stdout(io.StringIO()):
                    loaded = geo.load_satbeams_metadata(cache_path=cache, now=NOW)
            self.assertEqual(loaded[123]["operator"], "Recent")
            self.assertEqual(loaded[123]["launch_date"], "2020-07-05")
            fetch.assert_not_called()

    def test_malformed_geojson_returns_empty_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "land.geojson"
            path.write_text("{pas du GeoJSON", encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                rings = geo.load_land_rings(path, offline=True)
            self.assertEqual(rings, [])
            self.assertIn("AVERTISSEMENT", output.getvalue())

    def test_empty_sector_view_replaces_stale_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "sectors.png"
            output.write_bytes(b"ancien fichier")
            with redirect_stdout(io.StringIO()):
                geo.plot_sector_view([], [0] * len(geo.AGE_LABELS), output_path=output)
            self.assertTrue(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_fetch_normalizes_launch_date_and_cospar(self) -> None:
        class FakeResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "data": {
                        "total": 1,
                        "satellites": [
                            {
                                "norad_number": 123,
                                "name": "TEST",
                                "cospar_number": "2020-001a",
                                "launch_date": "2020-07-05T00:00:00Z",
                                "operator_name": " Operateur ",
                            }
                        ],
                    }
                }

        with patch.object(geo.requests, "get", return_value=FakeResponse()):
            metadata = geo.fetch_satbeams_metadata()
        self.assertEqual(metadata[123]["launch_date"], "2020-07-05")
        self.assertEqual(metadata[123]["cospar_number"], "2020-001A")
        self.assertEqual(metadata[123]["operator"], "Operateur")


if __name__ == "__main__":
    unittest.main()
