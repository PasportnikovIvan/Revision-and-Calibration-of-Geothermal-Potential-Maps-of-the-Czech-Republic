"""Canonical data schemas, column specifications, and unit conventions."""

from __future__ import annotations

import polars as pl

BOREHOLES_COLUMNS: tuple[str, ...] = (
    "borehole_uid",
    "source_system",
    "square_code",
    "geofond_id",
    "gdo_key",
    "borehole_name",
    "borehole_name_norm",
    "locality",
    "x_sjtsk",
    "y_sjtsk",
    "lon_wgs84",
    "lat_wgs84",
    "elevation_m",
    "max_depth_m",
    "grad_c_per_km",
    "heat_flow_mw_m2",
    "purpose_cz",
    "is_hydrogeological",
    "borehole_inclination",
    "is_vertical",
    "has_temp_log",
    "has_lithology",
    "has_conductivity",
    "coord_quality_flag",
)

TEMPERATURE_LOGS_COLUMNS: tuple[str, ...] = (
    "log_uid",
    "borehole_uid",
    "source_system",
    "source_file",
    "measurement_date",
    "measurement_year",
    "log_order",
    "depth_m",
    "temp_c",
    "is_interpolated_formula",
    "qc_flag",
)

CONDUCTIVITY_COLUMNS: tuple[str, ...] = (
    "sample_uid",
    "borehole_uid",
    "source_system",
    "source_file",
    "depth_m",
    "k_w_mk",
    "k_aniso_flag",
    "density_kg_m3",
    "porosity_frac",
    "rock_description",
)

LITHOLOGY_COLUMNS: tuple[str, ...] = (
    "interval_uid",
    "borehole_uid",
    "gdo_key",
    "source_file",
    "depth_from_m",
    "depth_to_m",
    "stratigraphy",
    "rock_description",
)

MAJOR_HEAT_FLOW_COLUMNS: tuple[str, ...] = (
    "major_uid",
    "square_code",
    "lon_wgs84",
    "lat_wgs84",
    "x_sjtsk",
    "y_sjtsk",
    "heat_flow_mw_m2",
    "in_czechia_buffer",
)

BOREHOLE_QC_SUMMARY_COLUMNS: tuple[str, ...] = (
    "borehole_uid",
    "n_logs",
    "preferred_log_uid",
    "preferred_year",
    "repeat_max_delta_c",
    "n_points",
    "min_depth_m",
    "max_depth_m",
    "shallowest_temp_c",
    "kubik_surf_temp_c",
    "kubik_delta_c",
    "mean_gradient_c_per_km",
    "has_inversion",
    "has_step_jump",
    "is_convective_candidate",
    "is_hydrogeological",
    "is_vertical",
    "qc_status",
    "qc_flags",
)


def empty_boreholes_df() -> pl.DataFrame:
    """Return an empty boreholes DataFrame matching the canonical schema."""
    return pl.DataFrame(
        schema={
            "borehole_uid": pl.Utf8,
            "source_system": pl.Utf8,
            "square_code": pl.Utf8,
            "geofond_id": pl.Utf8,
            "gdo_key": pl.Utf8,
            "borehole_name": pl.Utf8,
            "borehole_name_norm": pl.Utf8,
            "locality": pl.Utf8,
            "x_sjtsk": pl.Float64,
            "y_sjtsk": pl.Float64,
            "lon_wgs84": pl.Float64,
            "lat_wgs84": pl.Float64,
            "elevation_m": pl.Float64,
            "max_depth_m": pl.Float64,
            "grad_c_per_km": pl.Float64,
            "heat_flow_mw_m2": pl.Float64,
            "purpose_cz": pl.Utf8,
            "is_hydrogeological": pl.Boolean,
            "borehole_inclination": pl.Utf8,
            "is_vertical": pl.Boolean,
            "has_temp_log": pl.Boolean,
            "has_lithology": pl.Boolean,
            "has_conductivity": pl.Boolean,
            "coord_quality_flag": pl.Utf8,
        }
    )
