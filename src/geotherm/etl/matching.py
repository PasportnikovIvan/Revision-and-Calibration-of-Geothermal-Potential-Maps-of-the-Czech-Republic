"""Canonical borehole entity resolution and cross-source matching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import polars as pl

from geotherm.etl.crs import normalize_borehole_name
from geotherm.etl.schemas import (
    BOREHOLES_COLUMNS,
    CONDUCTIVITY_COLUMNS,
    LITHOLOGY_COLUMNS,
    TEMPERATURE_LOGS_COLUMNS,
)


@dataclass
class MatchingStats:
    """Summary counters produced during entity resolution."""

    n_stg_boreholes: int = 0
    n_gfu_sheet_points: int = 0
    n_gfu_dat_boreholes: int = 0
    n_htm_profiles: int = 0
    n_htm_matched_by_id: int = 0
    n_htm_matched_by_name_spatial: int = 0
    n_htm_matched_by_spatial_only: int = 0
    n_htm_unmatched: int = 0
    n_temp_log_series: int = 0
    n_temp_log_matched: int = 0
    n_cond_samples: int = 0
    n_cond_matched: int = 0
    n_litho_intervals: int = 0
    n_litho_matched: int = 0


def _dist_m(x1: float | None, y1: float | None, x2: float | None, y2: float | None) -> float:
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return math.inf
    return math.hypot(x1 - x2, y1 - y2)


def build_canonical_dataset(
    stg_df: pl.DataFrame,
    gfu_df: pl.DataFrame,
    dat_bh_df: pl.DataFrame,
    litho_meta_df: pl.DataFrame,
    litho_intervals_df: pl.DataFrame,
    temp_logs_df: pl.DataFrame,
    cond_df: pl.DataFrame,
    spatial_match_radius_m: float = 500.0,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, MatchingStats, pl.DataFrame]:
    """Resolve entities across STG, GFU, DAT, HTM/DOCX, and conductivity sources.

    Returns:
        (boreholes_df, temperature_logs_df, conductivity_df, lithology_df, stats, diagnostics_df)
    """
    stats = MatchingStats(
        n_stg_boreholes=stg_df.height,
        n_gfu_sheet_points=gfu_df.height,
        n_gfu_dat_boreholes=dat_bh_df.height,
        n_htm_profiles=litho_meta_df.height,
        n_cond_samples=cond_df.height,
        n_litho_intervals=litho_intervals_df.height,
    )

    registry: list[dict[str, Any]] = []
    by_geofond_id: dict[str, int] = {}
    by_name_norm: dict[str, list[int]] = {}
    diag_rows: list[dict[str, Any]] = []

    def _register(rec: dict[str, Any]) -> int:
        idx = len(registry)
        registry.append(rec)
        gid = rec.get("geofond_id")
        if gid:
            by_geofond_id.setdefault(str(gid), idx)
        nn = rec.get("borehole_name_norm")
        if nn:
            by_name_norm.setdefault(str(nn), []).append(idx)
        return idx

    # 1. Seed registry with cross-deduplicated STG boreholes
    for i, row in enumerate(stg_df.to_dicts(), start=1):
        gid = row.get("geofond_id")
        uid = f"BH_{gid}" if gid else f"BH_STG_{i:05d}"
        _register(
            {
                "borehole_uid": uid,
                "source_system": "STG",
                "square_code": row.get("square_code"),
                "geofond_id": gid,
                "gdo_key": gid,
                "borehole_name": row.get("borehole_name"),
                "borehole_name_norm": row.get("borehole_name_norm"),
                "locality": row.get("locality"),
                "x_sjtsk": row.get("x_sjtsk"),
                "y_sjtsk": row.get("y_sjtsk"),
                "lon_wgs84": row.get("lon_wgs84"),
                "lat_wgs84": row.get("lat_wgs84"),
                "elevation_m": None,
                "max_depth_m": row.get("max_depth_m"),
                "grad_c_per_km": row.get("grad_c_per_km"),
                "heat_flow_mw_m2": row.get("heat_flow_mw_m2"),
                "purpose_cz": None,
                "is_hydrogeological": False,
                "borehole_inclination": None,
                "is_vertical": None,
                "has_temp_log": False,
                "has_lithology": False,
                "has_conductivity": False,
                "coord_quality_flag": row.get("coord_quality_flag") or "ok",
            }
        )

    # 2. Merge GFU_DAT boreholes (enrich existing or register new)
    for i, row in enumerate(dat_bh_df.to_dicts(), start=1):
        nn = row.get("borehole_name_norm") or ""
        sq = row.get("square_code")
        rx, ry = row.get("x_sjtsk"), row.get("y_sjtsk")

        matched_idx: int | None = None
        for c_idx in by_name_norm.get(nn, []):
            cand = registry[c_idx]
            d = _dist_m(rx, ry, cand.get("x_sjtsk"), cand.get("y_sjtsk"))
            if d <= spatial_match_radius_m or (math.isinf(d) and cand.get("square_code") == sq):
                matched_idx = c_idx
                break

        if matched_idx is not None:
            rec = registry[matched_idx]
            if rec.get("elevation_m") is None and row.get("elevation_m") is not None:
                rec["elevation_m"] = row["elevation_m"]
            if rec.get("x_sjtsk") is None and rx is not None:
                rec["x_sjtsk"] = rx
                rec["y_sjtsk"] = ry
                rec["lon_wgs84"] = row.get("lon_wgs84")
                rec["lat_wgs84"] = row.get("lat_wgs84")
            if "GFU_DAT" not in rec["source_system"]:
                rec["source_system"] = f"{rec['source_system']}+GFU_DAT"
        else:
            _register(
                {
                    "borehole_uid": f"BH_DAT_{sq}_{i:04d}",
                    "source_system": "GFU_DAT",
                    "square_code": sq,
                    "geofond_id": None,
                    "gdo_key": None,
                    "borehole_name": row.get("borehole_name"),
                    "borehole_name_norm": nn,
                    "locality": row.get("locality"),
                    "x_sjtsk": rx,
                    "y_sjtsk": ry,
                    "lon_wgs84": row.get("lon_wgs84"),
                    "lat_wgs84": row.get("lat_wgs84"),
                    "elevation_m": row.get("elevation_m"),
                    "max_depth_m": None,
                    "grad_c_per_km": None,
                    "heat_flow_mw_m2": None,
                    "purpose_cz": None,
                    "is_hydrogeological": False,
                    "borehole_inclination": None,
                    "is_vertical": None,
                    "has_temp_log": False,
                    "has_lithology": False,
                    "has_conductivity": False,
                    "coord_quality_flag": "ok" if rx is not None else "missing_coords",
                }
            )

    # 3. Merge GFU_SHEET points (enrich coordinates for DAT without coords, or register GFU-only)
    for i, row in enumerate(gfu_df.to_dicts(), start=1):
        nn = row.get("borehole_name_norm") or ""
        sq = row.get("square_code")
        rx, ry = row.get("x_sjtsk"), row.get("y_sjtsk")

        matched_idx = None
        for c_idx in by_name_norm.get(nn, []):
            cand = registry[c_idx]
            d = _dist_m(rx, ry, cand.get("x_sjtsk"), cand.get("y_sjtsk"))
            if d <= spatial_match_radius_m or (cand.get("x_sjtsk") is None and cand.get("square_code") == sq):
                matched_idx = c_idx
                break
        if matched_idx is None:
            # Spatial fallback within 150 m when names differ slightly (e.g. ZC-1 Bozi Dar vs ZC-1)
            best_d = 150.0
            for c_idx, cand in enumerate(registry):
                d = _dist_m(rx, ry, cand.get("x_sjtsk"), cand.get("y_sjtsk"))
                if d <= best_d:
                    best_d = d
                    matched_idx = c_idx

        if matched_idx is not None:
            rec = registry[matched_idx]
            if rec.get("x_sjtsk") is None and rx is not None:
                rec["x_sjtsk"] = rx
                rec["y_sjtsk"] = ry
                rec["lon_wgs84"] = row.get("lon_wgs84")
                rec["lat_wgs84"] = row.get("lat_wgs84")
                rec["coord_quality_flag"] = row.get("coord_quality_flag") or "ok"
            if "GFU" not in rec["source_system"]:
                rec["source_system"] = f"{rec['source_system']}+GFU"
        else:
            _register(
                {
                    "borehole_uid": f"BH_GFU_{sq}_{i:04d}",
                    "source_system": "GFU_SHEET",
                    "square_code": sq,
                    "geofond_id": None,
                    "gdo_key": None,
                    "borehole_name": row.get("borehole_name"),
                    "borehole_name_norm": nn,
                    "locality": None,
                    "x_sjtsk": rx,
                    "y_sjtsk": ry,
                    "lon_wgs84": row.get("lon_wgs84"),
                    "lat_wgs84": row.get("lat_wgs84"),
                    "elevation_m": None,
                    "max_depth_m": None,
                    "grad_c_per_km": None,
                    "heat_flow_mw_m2": None,
                    "purpose_cz": None,
                    "is_hydrogeological": False,
                    "borehole_inclination": None,
                    "is_vertical": None,
                    "has_temp_log": False,
                    "has_lithology": False,
                    "has_conductivity": False,
                    "coord_quality_flag": row.get("coord_quality_flag") or "ok",
                }
            )

    # 4. Match HTM/DOCX lithology profiles and transfer elevation, purpose, inclination
    htm_key_to_uid: dict[tuple[str | None, str], str] = {}
    for row in litho_meta_df.to_dicts():
        gdo = row.get("gdo_key")
        nn = row.get("borehole_name_norm") or ""
        hx, hy = row.get("x_sjtsk"), row.get("y_sjtsk")
        src_file = row.get("source_file") or ""

        matched_idx = None
        match_method = "unmatched"
        coord_diff_m: float | None = None

        if gdo and str(gdo) in by_geofond_id:
            matched_idx = by_geofond_id[str(gdo)]
            match_method = "id_exact"
        else:
            # Try exact normalized name + spatial radius
            best_d = spatial_match_radius_m
            for c_idx in by_name_norm.get(nn, []):
                cand = registry[c_idx]
                d = _dist_m(hx, hy, cand.get("x_sjtsk"), cand.get("y_sjtsk"))
                if d <= best_d:
                    best_d = d
                    matched_idx = c_idx
                    match_method = "name_and_spatial"
            # If still unmatched and only one candidate shares exact name (and one lacks coords)
            if matched_idx is None and len(by_name_norm.get(nn, [])) == 1:
                c_idx = by_name_norm[nn][0]
                cand = registry[c_idx]
                if cand.get("x_sjtsk") is None or hx is None:
                    matched_idx = c_idx
                    match_method = "name_unique"
            # Spatial fallback within 150 m
            if matched_idx is None and hx is not None:
                best_d = 150.0
                for c_idx, cand in enumerate(registry):
                    d = _dist_m(hx, hy, cand.get("x_sjtsk"), cand.get("y_sjtsk"))
                    if d <= best_d:
                        best_d = d
                        matched_idx = c_idx
                        match_method = "spatial_150m"

        if matched_idx is not None:
            rec = registry[matched_idx]
            coord_diff = _dist_m(hx, hy, rec.get("x_sjtsk"), rec.get("y_sjtsk"))
            coord_diff_m = None if math.isinf(coord_diff) else round(coord_diff, 2)
            if match_method == "id_exact":
                stats.n_htm_matched_by_id += 1
            elif match_method in ("name_and_spatial", "name_unique"):
                stats.n_htm_matched_by_name_spatial += 1
            else:
                stats.n_htm_matched_by_spatial_only += 1

            # Enrich borehole metadata from HTM/DOCX
            if rec.get("gdo_key") is None and gdo:
                rec["gdo_key"] = gdo
            if rec.get("elevation_m") is None and row.get("elevation_m") is not None:
                rec["elevation_m"] = row["elevation_m"]
            if rec.get("max_depth_m") is None and row.get("max_depth_m") is not None:
                rec["max_depth_m"] = row["max_depth_m"]
            if rec.get("x_sjtsk") is None and hx is not None:
                rec["x_sjtsk"] = hx
                rec["y_sjtsk"] = hy
                rec["lon_wgs84"] = row.get("lon_wgs84")
                rec["lat_wgs84"] = row.get("lat_wgs84")
            if row.get("purpose_cz"):
                rec["purpose_cz"] = row["purpose_cz"]
                rec["is_hydrogeological"] = bool(row.get("is_hydrogeological"))
            if row.get("borehole_inclination"):
                rec["borehole_inclination"] = row["borehole_inclination"]
                rec["is_vertical"] = row.get("is_vertical")
            rec["has_lithology"] = True
            bh_uid = rec["borehole_uid"]
        else:
            stats.n_htm_unmatched += 1
            bh_uid = f"BH_HTM_{gdo or normalize_borehole_name(src_file)}"
            _register(
                {
                    "borehole_uid": bh_uid,
                    "source_system": row.get("source_system") or "CGS_HTM",
                    "square_code": None,
                    "geofond_id": gdo,
                    "gdo_key": gdo,
                    "borehole_name": row.get("borehole_name"),
                    "borehole_name_norm": nn,
                    "locality": row.get("locality"),
                    "x_sjtsk": hx,
                    "y_sjtsk": hy,
                    "lon_wgs84": row.get("lon_wgs84"),
                    "lat_wgs84": row.get("lat_wgs84"),
                    "elevation_m": row.get("elevation_m"),
                    "max_depth_m": row.get("max_depth_m"),
                    "grad_c_per_km": None,
                    "heat_flow_mw_m2": None,
                    "purpose_cz": row.get("purpose_cz"),
                    "is_hydrogeological": bool(row.get("is_hydrogeological")),
                    "borehole_inclination": row.get("borehole_inclination"),
                    "is_vertical": row.get("is_vertical"),
                    "has_temp_log": False,
                    "has_lithology": True,
                    "has_conductivity": False,
                    "coord_quality_flag": row.get("coord_quality_flag") or "ok",
                }
            )

        htm_key_to_uid[(gdo, src_file)] = bh_uid
        diag_rows.append(
            {
                "entity_type": "lithology_profile",
                "source_file": src_file,
                "source_system": row.get("source_system"),
                "gdo_key": gdo,
                "borehole_uid": bh_uid,
                "match_method": match_method,
                "coord_diff_m": coord_diff_m,
            }
        )

    # Helper to resolve log/conductivity records to borehole_uid
    def _resolve_uid(
        geofond_id: str | None, name_norm: str | None, square_code: str | None
    ) -> str | None:
        if geofond_id and str(geofond_id) in by_geofond_id:
            return registry[by_geofond_id[str(geofond_id)]]["borehole_uid"]
        if name_norm:
            cands = by_name_norm.get(name_norm, [])
            if len(cands) == 1:
                return registry[cands[0]]["borehole_uid"]
            if len(cands) > 1 and square_code:
                for ci in cands:
                    if registry[ci].get("square_code") == square_code:
                        return registry[ci]["borehole_uid"]
                return registry[cands[0]]["borehole_uid"]
        return None

    uid_to_idx = {r["borehole_uid"]: i for i, r in enumerate(registry)}

    # 5. Map temperature logs to borehole_uid (and register standalone XLS shafts if needed)
    if temp_logs_df.height > 0:
        log_keys = (
            temp_logs_df.select(["log_uid", "square_code", "geofond_id", "borehole_name", "borehole_name_norm", "source_system"])
            .unique(subset=["log_uid"], keep="first")
            .to_dicts()
        )
        stats.n_temp_log_series = len(log_keys)
        log_uid_map: dict[str, str | None] = {}
        for lk in log_keys:
            resolved = _resolve_uid(lk["geofond_id"], lk["borehole_name_norm"], lk["square_code"])
            if resolved is None and lk["source_system"] in ("CGS_XLS", "GFU_XLS"):
                # Register standalone shaft/borehole from special .xls if not in summary
                resolved = f"BH_XLS_{lk['square_code']}_{lk['borehole_name_norm']}"
                idx_new = _register(
                    {
                        "borehole_uid": resolved,
                        "source_system": lk["source_system"],
                        "square_code": lk["square_code"],
                        "geofond_id": lk["geofond_id"],
                        "gdo_key": lk["geofond_id"],
                        "borehole_name": lk["borehole_name"],
                        "borehole_name_norm": lk["borehole_name_norm"],
                        "locality": None,
                        "x_sjtsk": None,
                        "y_sjtsk": None,
                        "lon_wgs84": None,
                        "lat_wgs84": None,
                        "elevation_m": None,
                        "max_depth_m": None,
                        "grad_c_per_km": None,
                        "heat_flow_mw_m2": None,
                        "purpose_cz": None,
                        "is_hydrogeological": False,
                        "borehole_inclination": None,
                        "is_vertical": None,
                        "has_temp_log": True,
                        "has_lithology": False,
                        "has_conductivity": False,
                        "coord_quality_flag": "missing_coords",
                    }
                )
                uid_to_idx[resolved] = idx_new
            log_uid_map[lk["log_uid"]] = resolved
            if resolved is not None:
                stats.n_temp_log_matched += 1
                registry[uid_to_idx[resolved]]["has_temp_log"] = True

        map_df = pl.DataFrame(
            [{"log_uid": k, "borehole_uid": v} for k, v in log_uid_map.items()],
            schema={"log_uid": pl.Utf8, "borehole_uid": pl.Utf8},
        )
        temp_out = (
            temp_logs_df.join(map_df, on="log_uid", how="left")
            .with_columns(pl.lit("raw").alias("qc_flag"))
            .select(list(TEMPERATURE_LOGS_COLUMNS))
        )
    else:
        temp_out = pl.DataFrame()

    # 6. Map conductivity samples to borehole_uid
    if cond_df.height > 0:
        cond_keys = (
            cond_df.select(["sample_uid", "square_code", "borehole_name_norm"])
            .to_dicts()
        )
        cond_uid_rows: list[dict[str, str | None]] = []
        for ck in cond_keys:
            resolved = _resolve_uid(None, ck["borehole_name_norm"], ck["square_code"])
            # Handle prefix matches like ZC1BOZIDAR -> ZC1
            if resolved is None and ck["borehole_name_norm"]:
                for nn_key, cands in by_name_norm.items():
                    if len(nn_key) >= 3 and ck["borehole_name_norm"].startswith(nn_key):
                        for ci in cands:
                            if registry[ci].get("square_code") == ck["square_code"]:
                                resolved = registry[ci]["borehole_uid"]
                                break
                        if resolved is None:
                            resolved = registry[cands[0]]["borehole_uid"]
                        break
            if resolved is not None:
                stats.n_cond_matched += 1
                registry[uid_to_idx[resolved]]["has_conductivity"] = True
            cond_uid_rows.append({"sample_uid": ck["sample_uid"], "borehole_uid": resolved})

        cmap_df = pl.DataFrame(
            cond_uid_rows, schema={"sample_uid": pl.Utf8, "borehole_uid": pl.Utf8}
        )
        cond_out = cond_df.join(cmap_df, on="sample_uid", how="left").select(
            list(CONDUCTIVITY_COLUMNS)
        )
    else:
        cond_out = pl.DataFrame()

    # 7. Map lithology intervals to borehole_uid
    if litho_intervals_df.height > 0:
        lmap_df = pl.DataFrame(
            [
                {"gdo_key": k[0], "source_file": k[1], "borehole_uid": v}
                for k, v in htm_key_to_uid.items()
            ],
            schema={"gdo_key": pl.Utf8, "source_file": pl.Utf8, "borehole_uid": pl.Utf8},
        )
        litho_out = litho_intervals_df.join(
            lmap_df, on=["gdo_key", "source_file"], how="left"
        ).select(list(LITHOLOGY_COLUMNS))
        stats.n_litho_matched = litho_out.filter(pl.col("borehole_uid").is_not_null()).height
    else:
        litho_out = pl.DataFrame()

    boreholes_out = pl.DataFrame(registry, infer_schema_length=None).select(list(BOREHOLES_COLUMNS))
    diagnostics_out = (
        pl.DataFrame(diag_rows, infer_schema_length=None) if diag_rows else pl.DataFrame()
    )

    return boreholes_out, temp_out, cond_out, litho_out, stats, diagnostics_out
