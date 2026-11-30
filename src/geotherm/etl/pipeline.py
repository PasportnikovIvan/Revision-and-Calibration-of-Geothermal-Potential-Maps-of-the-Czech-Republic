"""End-to-end ETL CLI pipeline: data_internal/ -> data_work/interim/ -> data_work/processed/."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

import polars as pl

from geotherm.config import ProjectPaths, QCConfig
from geotherm.etl.dat import read_all_dat_files
from geotherm.etl.excel import (
    read_all_stg_logs,
    read_special_xls_files,
    read_summary_workbooks,
    read_vodivost_files,
)
from geotherm.etl.grf_audit import audit_grf_files
from geotherm.etl.lithology import read_all_lithology
from geotherm.etl.matching import build_canonical_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("geotherm.etl")


def run_etl_pipeline(
    paths: ProjectPaths | None = None,
    qc_config: QCConfig | None = None,
) -> dict[str, object]:
    """Execute the full ETL pipeline and write interim and processed Parquet tables."""
    paths = paths or ProjectPaths()
    qc_config = qc_config or QCConfig()
    paths.ensure_work_dirs()

    squares_root: Path = paths.squares_root
    litho_root: Path = paths.lithology_root

    logger.info("Reading summary Excel workbooks (STG, GFU, MAJOR) from %s", squares_root)
    stg_df, gfu_df, major_df = read_summary_workbooks(squares_root)
    stg_df.write_parquet(paths.interim / "raw_stg_summary.parquet")
    gfu_df.write_parquet(paths.interim / "raw_gfu_summary.parquet")

    logger.info("Reading *_STG.xlsx temperature log workbooks...")
    stg_logs_df = read_all_stg_logs(squares_root)

    logger.info("Reading *.DAT / *.dat files (GFU logs + conductivity + B3_STG.dat)...")
    dat_bh_df, dat_logs_df, dat_cond_df = read_all_dat_files(squares_root)

    logger.info("Reading Vodivost_*.xlsx and standalone *.xls logs...")
    vod_cond_df = read_vodivost_files(squares_root)
    xls_logs_df = read_special_xls_files(squares_root)

    logger.info("Reading *.htm (windows-1250) and *.docx lithology profiles...")
    litho_meta_df, litho_intervals_df = read_all_lithology(litho_root, squares_root=squares_root)
    litho_meta_df.write_parquet(paths.interim / "raw_lithology_meta.parquet")

    # Concatenate temperature logs and conductivity tables
    temp_frames = [df for df in (stg_logs_df, dat_logs_df, xls_logs_df) if df.height > 0]
    all_temp_logs_df = pl.concat(temp_frames, how="diagonal_relaxed") if temp_frames else pl.DataFrame()

    cond_frames = [df for df in (vod_cond_df, dat_cond_df) if df.height > 0]
    all_cond_df = pl.concat(cond_frames, how="diagonal_relaxed") if cond_frames else pl.DataFrame()

    logger.info("Running canonical entity matching across all sources...")
    boreholes_df, temp_out, cond_out, litho_out, stats, diag_df = build_canonical_dataset(
        stg_df=stg_df,
        gfu_df=gfu_df,
        dat_bh_df=dat_bh_df,
        litho_meta_df=litho_meta_df,
        litho_intervals_df=litho_intervals_df,
        temp_logs_df=all_temp_logs_df,
        cond_df=all_cond_df,
        spatial_match_radius_m=qc_config.spatial_match_radius_m,
    )

    logger.info("Auditing *.grf files against summary and logged boreholes...")
    logged_meta = (
        all_temp_logs_df.select(["borehole_name_norm", "geofond_id"]).unique()
        if all_temp_logs_df.height > 0
        else pl.DataFrame()
    )
    grf_audit_df = audit_grf_files(
        squares_root=squares_root,
        known_boreholes=boreholes_df,
        logged_boreholes=logged_meta,
    )

    # Save interim diagnostics
    if diag_df.height > 0:
        diag_df.write_parquet(paths.interim / "matching_diagnostics.parquet")
    if grf_audit_df.height > 0:
        grf_audit_df.write_parquet(paths.interim / "grf_audit.parquet")

    # Save canonical processed Parquet tables
    boreholes_df.write_parquet(paths.processed / "boreholes.parquet")
    temp_out.write_parquet(paths.processed / "temperature_logs.parquet")
    cond_out.write_parquet(paths.processed / "conductivity.parquet")
    litho_out.write_parquet(paths.processed / "lithology.parquet")
    major_df.write_parquet(paths.processed / "major_heat_flow.parquet")

    grf_summary = {
        "total_grf_files": int(grf_audit_df.height),
        "valid_ole2_files": int(grf_audit_df.filter(pl.col("is_valid_ole2")).height)
        if grf_audit_df.height > 0
        else 0,
        "matched_in_summary": int(grf_audit_df.filter(pl.col("matched_in_summary")).height)
        if grf_audit_df.height > 0
        else 0,
        "matched_in_temp_logs": int(grf_audit_df.filter(pl.col("matched_in_temp_logs")).height)
        if grf_audit_df.height > 0
        else 0,
        "unique_not_in_temp_logs": int(
            grf_audit_df.filter(~pl.col("matched_in_temp_logs")).height
        )
        if grf_audit_df.height > 0
        else 0,
    }

    summary = {
        "matching_stats": asdict(stats),
        "processed_counts": {
            "boreholes": int(boreholes_df.height),
            "boreholes_with_temp_log": int(boreholes_df.filter(pl.col("has_temp_log")).height),
            "boreholes_with_lithology": int(boreholes_df.filter(pl.col("has_lithology")).height),
            "boreholes_with_conductivity": int(
                boreholes_df.filter(pl.col("has_conductivity")).height
            ),
            "temperature_log_rows": int(temp_out.height),
            "conductivity_rows": int(cond_out.height),
            "lithology_intervals": int(litho_out.height),
            "major_points": int(major_df.height),
        },
        "grf_audit": grf_summary,
    }

    (paths.interim / "etl_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("ETL complete. Summary written to %s", paths.interim / "etl_summary.json")
    return summary


def main() -> None:
    summary = run_etl_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
