"""Synthetic unit tests for QC diagnostics (Kubik formula, repeat logs, anomalies)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from geotherm.config import QCConfig
from geotherm.qc.diagnostics import (
    compute_log_diagnostics,
    detect_padding_zeros,
    kubik_surface_temperature,
)
from geotherm.qc.eda import (
    classify_czech_rock_group,
    compute_empirical_variogram,
    compute_layer_gradients,
)


def test_kubik_surface_temperature() -> None:
    t_surf = kubik_surface_temperature(elevation_m=500.0, lat_wgs84=50.0)
    assert t_surf == pytest.approx(10.6 - 0.0047 * 500.0, abs=1e-6)


def test_detect_padding_zeros() -> None:
    depths = np.array([0.0, 0.1, 0.2, 10.0, 20.0, 25.0, 30.0, 40.0, 40.1])
    temps = np.array([0.0, 0.0, 0.0, 9.5, 9.8, 0.0, 10.1, 0.0, 0.0])
    mask = detect_padding_zeros(depths, temps)
    assert mask.tolist() == [True, True, True, False, False, True, False, True, True]


def test_compute_log_diagnostics_repeat_inversion_and_kubik() -> None:
    bh_df = pl.DataFrame(
        [
            {
                "borehole_uid": "BH_TEST_1",
                "elevation_m": 400.0,
                "lat_wgs84": 50.0,
                "is_hydrogeological": True,
                "is_vertical": True,
            },
            {
                "borehole_uid": "BH_TEST_2",
                "elevation_m": 300.0,
                "lat_wgs84": 50.0,
                "is_hydrogeological": False,
                "is_vertical": True,
            },
        ]
    )

    # Borehole 1: two repeat logs (1977 vs 1990) + inversion in preferred 1990 log
    # Borehole 2: shallow Kubik outlier (2.0 C at 2 m vs ~9.2 C expected) + normal deep gradient
    logs_df = pl.DataFrame(
        [
            {
                "log_uid": "L1_1977",
                "borehole_uid": "BH_TEST_1",
                "source_system": "GFU_DAT",
                "source_file": "T1.DAT",
                "measurement_date": "1977-05-01",
                "measurement_year": 1977,
                "log_order": 1,
                "depth_m": 50.0,
                "temp_c": 10.0,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L1_1977",
                "borehole_uid": "BH_TEST_1",
                "source_system": "GFU_DAT",
                "source_file": "T1.DAT",
                "measurement_date": "1977-05-01",
                "measurement_year": 1977,
                "log_order": 1,
                "depth_m": 150.0,
                "temp_c": 12.5,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L1_1990",
                "borehole_uid": "BH_TEST_1",
                "source_system": "GFU_DAT",
                "source_file": "T1.DAT",
                "measurement_date": "1990-06-01",
                "measurement_year": 1990,
                "log_order": 2,
                "depth_m": 50.0,
                "temp_c": 11.8,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L1_1990",
                "borehole_uid": "BH_TEST_1",
                "source_system": "GFU_DAT",
                "source_file": "T1.DAT",
                "measurement_date": "1990-06-01",
                "measurement_year": 1990,
                "log_order": 2,
                "depth_m": 100.0,
                "temp_c": 13.0,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L1_1990",
                "borehole_uid": "BH_TEST_1",
                "source_system": "GFU_DAT",
                "source_file": "T1.DAT",
                "measurement_date": "1990-06-01",
                "measurement_year": 1990,
                "log_order": 2,
                "depth_m": 150.0,
                "temp_c": 12.2,  # inversion (> 0.2 C drop over 50 m)
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L2_STG",
                "borehole_uid": "BH_TEST_2",
                "source_system": "STG_LOG",
                "source_file": "A1_STG.xlsx",
                "measurement_date": None,
                "measurement_year": None,
                "log_order": 1,
                "depth_m": 0.0,
                "temp_c": 0.0,  # padding sentinel
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L2_STG",
                "borehole_uid": "BH_TEST_2",
                "source_system": "STG_LOG",
                "source_file": "A1_STG.xlsx",
                "measurement_date": None,
                "measurement_year": None,
                "log_order": 1,
                "depth_m": 2.0,
                "temp_c": 2.0,  # severe cold Kubik outlier
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L2_STG",
                "borehole_uid": "BH_TEST_2",
                "source_system": "STG_LOG",
                "source_file": "A1_STG.xlsx",
                "measurement_date": None,
                "measurement_year": None,
                "log_order": 1,
                "depth_m": 40.0,
                "temp_c": 10.2,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
            {
                "log_uid": "L2_STG",
                "borehole_uid": "BH_TEST_2",
                "source_system": "STG_LOG",
                "source_file": "A1_STG.xlsx",
                "measurement_date": None,
                "measurement_year": None,
                "log_order": 1,
                "depth_m": 140.0,
                "temp_c": 13.0,
                "is_interpolated_formula": False,
                "qc_flag": "raw",
            },
        ]
    )

    flagged, summary = compute_log_diagnostics(logs_df, bh_df, QCConfig())
    s1 = summary.filter(pl.col("borehole_uid") == "BH_TEST_1").row(0, named=True)
    assert s1["preferred_log_uid"] == "L1_1990"
    assert s1["repeat_max_delta_c"] >= 1.5
    assert s1["has_inversion"] is True
    assert s1["is_convective_candidate"] is True
    assert s1["qc_status"] == "anomalous"

    s2 = summary.filter(pl.col("borehole_uid") == "BH_TEST_2").row(0, named=True)
    assert s2["kubik_delta_c"] == pytest.approx(2.0 - (10.6 - 0.0047 * 300.0), abs=1e-4)
    assert s2["mean_gradient_c_per_km"] == pytest.approx(28.0, abs=0.1)
    assert "kubik_surface_outlier" in s2["qc_flags"]

    flags_2 = flagged.filter(pl.col("borehole_uid") == "BH_TEST_2")["qc_flag"].to_list()
    assert flags_2[0] == "padding_zero_sentinel"
    assert flags_2[1] == "kubik_surface_outlier"


def test_eda_rock_classification_variogram_and_layers() -> None:
    assert classify_czech_rock_group("pískovec jemnozrnný") == "Sandstone / Conglomerate"
    assert classify_czech_rock_group("žula biotitická") == "Granite / Granitoid"
    assert classify_czech_rock_group("fylit svorový") == "Metamorphic (Phyllite/Gneiss)"
    assert classify_czech_rock_group(None) == "Unspecified / core loss"

    # Synthetic variogram with known smooth spatial trend
    x = np.linspace(-700_000.0, -600_000.0, 10)
    y = np.full(10, -1_050_000.0)
    z = np.linspace(10.0, 20.0, 10)
    vario = compute_empirical_variogram(x, y, z, max_lag_m=100_000.0, n_bins=5)
    assert len(vario["lag_km"]) == 5
    assert vario["semivariance"][-1] > vario["semivariance"][0]

    # Synthetic layer gradient check
    synth_logs = pl.DataFrame(
        [
            {"borehole_uid": "SYN_L1", "qc_flag": "ok", "depth_m": d, "temp_c": 10.0 + 0.03 * d}
            for d in [5.0, 15.0, 25.0, 40.0, 70.0, 95.0, 120.0, 200.0, 280.0]
        ]
    )
    layers = compute_layer_gradients(synth_logs)
    layer_map = {r["layer"]: r for r in layers}
    assert layer_map["30–100 m"]["median_grad"] == pytest.approx(30.0, abs=1e-4)
    assert layer_map["100–300 m"]["median_grad"] == pytest.approx(30.0, abs=1e-4)

