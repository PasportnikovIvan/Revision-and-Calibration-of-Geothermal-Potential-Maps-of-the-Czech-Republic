"""Exploratory data analysis, spatial variogram estimation, and diagnostic figure generation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from geotherm.config import SQUARE_CODES, ProjectPaths
from geotherm.etl.crs import wgs84_to_sjtsk

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Public landmark cities in WGS84 (lon, lat) for geographic orientation only
_PUBLIC_LANDMARKS_WGS84: dict[str, tuple[float, float]] = {
    "Prague": (14.4378, 50.0755),
    "Brno": (16.6068, 49.1951),
    "Ostrava": (18.2625, 49.8209),
    "Plzen": (13.3736, 49.7384),
    "Karlovy Vary": (12.8712, 50.2325),
    "Liberec": (15.0543, 50.7663),
    "C. Budejovice": (14.4743, 48.9745),
}

# Indicative 100x100 km grid lines in EPSG:5514 (km) aligned with square codes A1..E3
_GRID_X_KM = [-925.0, -825.0, -725.0, -625.0, -525.0, -425.0]
_GRID_Y_KM = [-1228.5, -1128.5, -1028.5, -928.5]
_GRID_COLS = ["A", "B", "C", "D", "E"]
_GRID_ROWS = ["3", "2", "1"]


def _load_cz_border_rings(border_path: Path) -> list[np.ndarray]:
    """Load EPSG:5514 polygon rings (in km) from cz_border_5514.geojson if available."""
    if not border_path.exists():
        return []
    data = json.loads(border_path.read_text(encoding="utf-8"))
    rings: list[np.ndarray] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            for ring in coords:
                rings.append(np.asarray(ring, dtype=float) / 1000.0)
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    rings.append(np.asarray(ring, dtype=float) / 1000.0)
    return rings


def _plot_cz_basemap(
    ax: plt.Axes,
    border_rings: list[np.ndarray],
    show_grid: bool = True,
    show_cities: bool = True,
    xlim_km: tuple[float, float] = (-945.0, -405.0),
    ylim_km: tuple[float, float] = (-1255.0, -915.0),
) -> None:
    """Render Czech Republic border, indicative 100x100 km A1-E3 grid, and city landmarks."""
    for ring in border_rings:
        if len(ring) >= 3:
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#f4f6f8", edgecolor="none", zorder=0)
            ax.plot(ring[:, 0], ring[:, 1], color="#2f3640", linewidth=1.15, zorder=2)

    if show_grid:
        for gx in _GRID_X_KM:
            ax.plot([gx, gx], [_GRID_Y_KM[0], _GRID_Y_KM[-1]], color="#7f8c8d", ls=":", lw=0.7, alpha=0.45, zorder=1)
        for gy in _GRID_Y_KM:
            ax.plot([_GRID_X_KM[0], _GRID_X_KM[-1]], [gy, gy], color="#7f8c8d", ls=":", lw=0.7, alpha=0.45, zorder=1)
        for ci, col_lbl in enumerate(_GRID_COLS):
            for ri, row_lbl in enumerate(_GRID_ROWS):
                cx = _GRID_X_KM[ci] + 10.0
                cy = _GRID_Y_KM[ri + 1] - 14.0
                ax.text(
                    cx,
                    cy,
                    f"{col_lbl}{row_lbl}",
                    fontsize=7.5,
                    color="#636e72",
                    alpha=0.7,
                    fontweight="bold",
                    zorder=1,
                )

    if show_cities:
        for city, (lon, lat) in _PUBLIC_LANDMARKS_WGS84.items():
            cx_m, cy_m = wgs84_to_sjtsk(lon, lat)
            cx_km, cy_km = float(cx_m) / 1000.0, float(cy_m) / 1000.0
            ax.scatter(cx_km, cy_km, marker="^", s=22, color="#2d3436", zorder=5)
            ax.text(cx_km + 5.0, cy_km + 3.5, city, fontsize=6.8, color="#2d3436", alpha=0.85, zorder=5)

    ax.set_xlim(*xlim_km)
    ax.set_ylim(*ylim_km)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18, linestyle="-", linewidth=0.4)


def compute_empirical_variogram(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    max_lag_m: float = 180_000.0,
    n_bins: int = 18,
) -> dict[str, list[float]]:
    """Compute isotropic empirical semivariogram gamma(h) = 0.5 * E[(z_i - z_j)^2]."""
    valid = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    xv, yv, zv = x[valid], y[valid], z[valid]
    n = len(zv)
    if n < 5:
        return {"lag_km": [], "semivariance": [], "n_pairs": []}

    dx = xv[:, None] - xv[None, :]
    dy = yv[:, None] - yv[None, :]
    dist = np.hypot(dx, dy)
    sq_diff = 0.5 * (zv[:, None] - zv[None, :]) ** 2

    iu = np.triu_indices(n, k=1)
    d_pairs = dist[iu]
    g_pairs = sq_diff[iu]

    edges = np.linspace(0.0, max_lag_m, n_bins + 1)
    lag_km: list[float] = []
    semivar: list[float] = []
    counts: list[float] = []
    for i in range(n_bins):
        mask = (d_pairs >= edges[i]) & (d_pairs < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            lag_km.append(float(0.5 * (edges[i] + edges[i + 1]) / 1000.0))
            semivar.append(float(np.mean(g_pairs[mask])))
            counts.append(float(cnt))

    return {"lag_km": lag_km, "semivariance": semivar, "n_pairs": counts}


def classify_czech_rock_group(desc: str | None) -> str:
    """Map Czech lithology description into broad English petrophysical rock groups."""
    if not desc:
        return "Unspecified / core loss"
    d = desc.lower()
    if "ztráta" in d:
        return "Unspecified / core loss"
    if any(w in d for w in ("pískovec", "slepenec", "droba", "arkóza", "křemenec")):
        return "Sandstone / Conglomerate"
    if any(w in d for w in ("prachovec", "jílovec", "slínovec", "břidlice", "aleuropelit", "hlína", "jíl")):
        return "Siltstone / Claystone / Marl"
    if any(w in d for w in ("žula", "granit", "granodiorit", "syenit", "diorit", "porfyr")):
        return "Granite / Granitoid"
    if any(w in d for w in ("fylit", "svor", "rula", "migmatit", "metabazit", "amfibolit", "kvarcit")):
        return "Metamorphic (Phyllite/Gneiss)"
    if any(w in d for w in ("vápenec", "dolomit", "mramor")):
        return "Carbonate (Limestone)"
    if any(w in d for w in ("čedič", "bazalt", "andezit", "tuf", "fonolit", "ryolit")):
        return "Volcanic"
    if "uhl" in d:
        return "Coal / Carbonaceous"
    return "Other rock types"


def compute_layer_gradients(logs_df: pl.DataFrame) -> list[dict[str, Any]]:
    """Compute robust per-borehole OLS thermal gradients within standard depth layers."""
    valid_logs = logs_df.filter(
        ~pl.col("qc_flag").is_in(["padding_zero_sentinel", "non_preferred_repeat"])
    )
    layers = [
        ("0–30 m", 0.0, 30.0, 10.0),
        ("30–100 m", 30.0, 100.0, 30.0),
        ("100–300 m", 100.0, 300.0, 60.0),
        ("300–1000 m", 300.0, 1000.0, 120.0),
        ("> 1000 m", 1000.0, 10000.0, 200.0),
    ]
    results: list[dict[str, Any]] = []
    # Pre-group preferred logs by borehole
    bh_groups = valid_logs.partition_by("borehole_uid", as_dict=True)
    for label, z_lo, z_hi, min_span in layers:
        grads: list[float] = []
        for grp in bh_groups.values():
            sub = grp.filter((pl.col("depth_m") >= z_lo) & (pl.col("depth_m") < z_hi))
            if sub.height < 3:
                continue
            d = sub["depth_m"].to_numpy()
            t = sub["temp_c"].to_numpy()
            if float(d.max() - d.min()) < min_span:
                continue
            slope_km = float(np.polyfit(d, t, 1)[0] * 1000.0)
            if -100.0 <= slope_km <= 200.0:
                grads.append(slope_km)
        arr = np.asarray(grads, dtype=float)
        results.append(
            {
                "layer": label,
                "n_boreholes": int(len(arr)),
                "median_grad": float(np.median(arr)) if len(arr) else None,
                "p25_grad": float(np.percentile(arr, 25)) if len(arr) else None,
                "p75_grad": float(np.percentile(arr, 75)) if len(arr) else None,
            }
        )
    return results


def _cramers_v(x_cat: np.ndarray, y_cat: np.ndarray) -> float:
    """Compute bias-corrected Cramers V association between two categorical arrays."""
    ux, ix = np.unique(x_cat, return_inverse=True)
    uy, iy = np.unique(y_cat, return_inverse=True)
    if len(ux) < 2 or len(uy) < 2:
        return 0.0
    table = np.zeros((len(ux), len(uy)), dtype=float)
    np.add.at(table, (ix, iy), 1.0)
    n = table.sum()
    if n <= 1:
        return 0.0
    row_sums = table.sum(axis=1, keepdims=True)
    col_sums = table.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(((table - expected) ** 2) / np.where(expected > 0, expected, np.nan))
    phi2 = chi2 / n
    r, k = table.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(math.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def _extract_temp_at_depth(logs_df: pl.DataFrame, target_depth_m: float, tol_m: float = 25.0) -> pl.DataFrame:
    """Interpolate preferred valid temperature log values at target_depth_m per borehole."""
    valid_logs = logs_df.filter(
        ~pl.col("qc_flag").is_in(["padding_zero_sentinel", "non_preferred_repeat"])
    )
    rows: list[dict[str, Any]] = []
    for (bh_uid,), grp in valid_logs.group_by("borehole_uid", maintain_order=True):
        d = grp["depth_m"].to_numpy()
        t = grp["temp_c"].to_numpy()
        if len(d) < 2:
            continue
        order = np.argsort(d)
        d_s, t_s = d[order], t[order]
        if d_s[0] <= target_depth_m + tol_m and d_s[-1] >= target_depth_m - tol_m:
            if d_s[0] <= target_depth_m <= d_s[-1]:
                t_interp = float(np.interp(target_depth_m, d_s, t_s))
            elif abs(target_depth_m - d_s[-1]) <= tol_m and len(d_s) >= 2:
                slope = (t_s[-1] - t_s[-2]) / max(d_s[-1] - d_s[-2], 1.0)
                t_interp = float(t_s[-1] + slope * (target_depth_m - d_s[-1]))
            else:
                continue
            rows.append({"borehole_uid": str(bh_uid), "temp_at_depth_c": t_interp})
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def _dominant_qc_cause(flags_str: str) -> str:
    """Map semicolon-delimited qc_flags to a single dominant diagnostic category."""
    if not flags_str or flags_str == "none":
        return "Clean (good)"
    if "extreme_high_gradient" in flags_str:
        return "Extreme gradient (>= 65 C/km)"
    if "thermal_inversion" in flags_str:
        return "Thermal inversion"
    if "step_jump" in flags_str:
        return "Abrupt step jump"
    if "kubik_surface_outlier" in flags_str:
        return "Kubik surface outlier"
    if "repeat_log_disequilibrium" in flags_str:
        return "Repeat-log disequilibrium"
    if "hydrogeological_purpose" in flags_str:
        return "Hydrogeological purpose"
    if "inclined_borehole" in flags_str:
        return "Inclined borehole"
    return "Other caution"


def run_eda_analysis(paths: ProjectPaths | None = None) -> dict[str, Any]:
    """Compute comprehensive EDA tables, spatial statistics, variograms, and 8 diagnostic plots."""
    paths = paths or ProjectPaths()
    paths.ensure_work_dirs()

    boreholes = pl.read_parquet(paths.processed / "boreholes.parquet")
    logs = pl.read_parquet(paths.processed / "temperature_logs.parquet")
    qc = pl.read_parquet(paths.processed / "borehole_qc_summary.parquet")
    cond = pl.read_parquet(paths.processed / "conductivity.parquet")
    litho = pl.read_parquet(paths.processed / "lithology.parquet")
    major = pl.read_parquet(paths.processed / "major_heat_flow.parquet")
    grf_audit = (
        pl.read_parquet(paths.interim / "grf_audit.parquet")
        if (paths.interim / "grf_audit.parquet").exists()
        else pl.DataFrame()
    )
    raw_stg = pl.read_parquet(paths.interim / "raw_stg_summary.parquet")
    raw_gfu = pl.read_parquet(paths.interim / "raw_gfu_summary.parquet")
    raw_litho_meta = pl.read_parquet(paths.interim / "raw_lithology_meta.parquet")
    match_diag = (
        pl.read_parquet(paths.interim / "matching_diagnostics.parquet")
        if (paths.interim / "matching_diagnostics.parquet").exists()
        else pl.DataFrame()
    )

    border_rings = _load_cz_border_rings(paths.data_external / "cz_border_5514.geojson")

    bh_qc = boreholes.join(qc, on="borehole_uid", how="left", suffix="_qc")
    logged_bh = bh_qc.filter(pl.col("has_temp_log"))
    logged_d = logged_bh.with_columns(
        pl.coalesce(["max_depth_m_qc", "max_depth_m"]).alias("eff_depth_m")
    ).with_columns(
        pl.when(pl.col("square_code").is_in(["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3"]))
        .then(pl.lit("Bohemia (A-C)"))
        .when(pl.col("square_code").is_in(["D1", "D2", "D3", "E1", "E2", "E3"]))
        .then(pl.lit("Moravia-Silesia (D-E)"))
        .otherwise(pl.lit("Unknown"))
        .alias("macro_region")
    )

    # 1. Square-by-square coverage table (all 15 squares A1..E3)
    dat_bh_uids = set(
        logs.filter(pl.col("source_system") == "GFU_DAT")["borehole_uid"].drop_nulls().to_list()
    )
    stg_bh_uids = set(
        logs.filter(pl.col("source_system").is_in(["STG_LOG", "STG_DAT", "CGS_XLS"]))[
            "borehole_uid"
        ]
        .drop_nulls()
        .to_list()
    )

    square_cov: list[dict[str, Any]] = []
    for sq in SQUARE_CODES:
        n_stg_sum = raw_stg.filter(pl.col("square_code") == sq).height
        n_gfu_sum = raw_gfu.filter(pl.col("square_code") == sq).height
        n_major = major.filter(pl.col("square_code") == sq).height
        sq_bhs = boreholes.filter(pl.col("square_code") == sq)
        n_stg_logs = sq_bhs.filter(pl.col("borehole_uid").is_in(list(stg_bh_uids))).height
        n_dat_logs = sq_bhs.filter(pl.col("borehole_uid").is_in(list(dat_bh_uids))).height
        n_grf = grf_audit.filter(pl.col("square_code") == sq).height if grf_audit.height > 0 else 0
        n_grf_missing_logs = (
            grf_audit.filter((pl.col("square_code") == sq) & (~pl.col("matched_in_temp_logs"))).height
            if grf_audit.height > 0
            else 0
        )
        n_cond = cond.filter(pl.col("borehole_uid").is_in(sq_bhs["borehole_uid"].to_list())).height
        n_deep_1500 = logged_d.filter(
            (pl.col("square_code") == sq) & (pl.col("eff_depth_m") >= 1500.0)
        ).height
        n_deep_2000 = logged_d.filter(
            (pl.col("square_code") == sq) & (pl.col("eff_depth_m") >= 2000.0)
        ).height
        square_cov.append(
            {
                "square_code": sq,
                "stg_summary_pts": int(n_stg_sum),
                "stg_temp_logs": int(n_stg_logs),
                "gfu_summary_pts": int(n_gfu_sum),
                "gfu_dat_logs": int(n_dat_logs),
                "grf_files": int(n_grf),
                "grf_not_in_logs": int(n_grf_missing_logs),
                "cond_samples": int(n_cond),
                "major_pts": int(n_major),
                "deep_ge_1500m": int(n_deep_1500),
                "deep_ge_2000m": int(n_deep_2000),
            }
        )

    # 2. Depth bins & anonymized deep-borehole summary (>= 2000 m)
    depth_bins = {
        "lt_500m": logged_d.filter(pl.col("eff_depth_m") < 500.0).height,
        "500_to_1500m": logged_d.filter(
            (pl.col("eff_depth_m") >= 500.0) & (pl.col("eff_depth_m") < 1500.0)
        ).height,
        "1500_to_2000m": logged_d.filter(
            (pl.col("eff_depth_m") >= 1500.0) & (pl.col("eff_depth_m") < 2000.0)
        ).height,
        "ge_2000m": logged_d.filter(pl.col("eff_depth_m") >= 2000.0).height,
        "ge_3000m": logged_d.filter(pl.col("eff_depth_m") >= 3000.0).height,
        "missing_depth": logged_d.filter(pl.col("eff_depth_m").is_null()).height,
    }

    regional_depth_counts: list[dict[str, Any]] = []
    for reg in ("Bohemia (A-C)", "Moravia-Silesia (D-E)"):
        sub = logged_d.filter(pl.col("macro_region") == reg)
        regional_depth_counts.append(
            {
                "macro_region": reg,
                "total_logged": sub.height,
                "lt_500m": sub.filter(pl.col("eff_depth_m") < 500.0).height,
                "500_to_1500m": sub.filter(
                    (pl.col("eff_depth_m") >= 500.0) & (pl.col("eff_depth_m") < 1500.0)
                ).height,
                "ge_1500m": sub.filter(pl.col("eff_depth_m") >= 1500.0).height,
                "ge_2000m": sub.filter(pl.col("eff_depth_m") >= 2000.0).height,
                "ge_3000m": sub.filter(pl.col("eff_depth_m") >= 3000.0).height,
                "max_depth_m": float(sub["eff_depth_m"].max()) if sub.height > 0 else 0.0,
            }
        )

    deep_2000_raw = logged_d.filter(pl.col("eff_depth_m") >= 2000.0).sort(
        "eff_depth_m", descending=True
    )
    deep_anonymized_summary: list[dict[str, Any]] = []
    deep_profiles_for_plot: list[tuple[str, np.ndarray, np.ndarray]] = []
    for idx_d, row in enumerate(deep_2000_raw.to_dicts(), start=1):
        alias = f"Deep-{idx_d:02d}"
        sub_l = logs.filter(
            (pl.col("log_uid") == row["preferred_log_uid"])
            & (pl.col("qc_flag") != "padding_zero_sentinel")
        ).sort("depth_m")
        d_arr = sub_l["depth_m"].to_numpy()
        t_arr = sub_l["temp_c"].to_numpy()
        sub300 = sub_l.filter(pl.col("depth_m") >= 300.0)
        g300 = (
            float(np.polyfit(sub300["depth_m"].to_numpy(), sub300["temp_c"].to_numpy(), 1)[0] * 1000.0)
            if sub300.height >= 2
            else None
        )
        n_gt_1000 = sub_l.filter(pl.col("depth_m") > 1000.0).height
        deep_anonymized_summary.append(
            {
                "alias": alias,
                "square_code": row["square_code"],
                "macro_region": row["macro_region"],
                "max_depth_m": round(float(row["eff_depth_m"]), 0),
                "min_depth_m": round(float(row["min_depth_m"]), 0),
                "n_points_gt_1000m": int(n_gt_1000),
                "grad_gt_300m_c_km": round(g300, 1) if g300 is not None else None,
                "qc_status": row["qc_status"],
            }
        )
        deep_profiles_for_plot.append(
            (f"{alias} ({row['square_code']}, {row['eff_depth_m']/1000.0:.2f} km)", d_arr, t_arr)
        )

    # 3. Spatial clustering & empirical variograms
    coords_df = logged_d.filter(pl.col("x_sjtsk").is_not_null() & pl.col("y_sjtsk").is_not_null())
    n_missing_coords = logged_d.height - coords_df.height
    xy = np.column_stack([coords_df["x_sjtsk"].to_numpy(), coords_df["y_sjtsk"].to_numpy()])
    nn_stats: dict[str, float] = {}
    if len(xy) >= 2:
        tree = cKDTree(xy)
        dists, _ = tree.query(xy, k=2)
        nn1_km = dists[:, 1] / 1000.0
        nn_stats = {
            "median_nn_km": float(np.median(nn1_km)),
            "p25_nn_km": float(np.percentile(nn1_km, 25)),
            "p75_nn_km": float(np.percentile(nn1_km, 75)),
            "p90_nn_km": float(np.percentile(nn1_km, 90)),
            "max_nn_km": float(np.max(nn1_km)),
        }

    grad_sub = coords_df.filter(
        pl.col("mean_gradient_c_per_km").is_not_null()
        & (pl.col("mean_gradient_c_per_km") > 5.0)
        & (pl.col("mean_gradient_c_per_km") < 80.0)
        & (pl.col("eff_depth_m") >= 100.0)
    )
    vario_grad = compute_empirical_variogram(
        grad_sub["x_sjtsk"].to_numpy(),
        grad_sub["y_sjtsk"].to_numpy(),
        grad_sub["mean_gradient_c_per_km"].to_numpy(),
    )

    t500_df = _extract_temp_at_depth(logs, 500.0)
    t500_geo = coords_df.join(t500_df, on="borehole_uid", how="inner") if t500_df.height > 0 else pl.DataFrame()
    vario_t500 = (
        compute_empirical_variogram(
            t500_geo["x_sjtsk"].to_numpy(),
            t500_geo["y_sjtsk"].to_numpy(),
            t500_geo["temp_at_depth_c"].to_numpy(),
        )
        if t500_geo.height > 5
        else {"lag_km": [], "semivariance": [], "n_pairs": []}
    )

    t1000_df = _extract_temp_at_depth(logs, 1000.0)
    t1000_geo = coords_df.join(t1000_df, on="borehole_uid", how="inner") if t1000_df.height > 0 else pl.DataFrame()
    vario_t1000 = (
        compute_empirical_variogram(
            t1000_geo["x_sjtsk"].to_numpy(),
            t1000_geo["y_sjtsk"].to_numpy(),
            t1000_geo["temp_at_depth_c"].to_numpy(),
        )
        if t1000_geo.height > 5
        else {"lag_km": [], "semivariance": [], "n_pairs": []}
    )

    hf_sub = boreholes.filter(
        pl.col("heat_flow_mw_m2").is_not_null() & pl.col("x_sjtsk").is_not_null()
    ).select(["x_sjtsk", "y_sjtsk", "heat_flow_mw_m2"])
    hf_all = pl.concat([hf_sub, major.select(["x_sjtsk", "y_sjtsk", "heat_flow_mw_m2"])], how="vertical")
    vario_q0 = compute_empirical_variogram(
        hf_all["x_sjtsk"].to_numpy(),
        hf_all["y_sjtsk"].to_numpy(),
        hf_all["heat_flow_mw_m2"].to_numpy(),
        max_lag_m=220_000.0,
        n_bins=22,
    )

    # 4. QC & Anomaly Breakdown + Correlation with causes
    anomaly_by_sq: list[dict[str, Any]] = []
    for sq in SQUARE_CODES:
        sub = logged_d.filter(pl.col("square_code") == sq)
        if sub.height == 0:
            continue
        anomaly_by_sq.append(
            {
                "square_code": sq,
                "n_logged": sub.height,
                "n_good": sub.filter(pl.col("qc_status") == "good").height,
                "n_caution": sub.filter(pl.col("qc_status") == "caution").height,
                "n_anomalous": sub.filter(pl.col("qc_status") == "anomalous").height,
                "n_convective": sub.filter(pl.col("is_convective_candidate")).height,
                "n_hydrogeol": sub.filter(pl.col("is_hydrogeological")).height,
                "median_grad_c_km": float(sub["mean_gradient_c_per_km"].median())
                if sub["mean_gradient_c_per_km"].drop_nulls().len() > 0
                else None,
            }
        )

    kubik_sub = logged_d.filter(pl.col("kubik_delta_c").is_not_null())
    kubik_vals = kubik_sub["kubik_delta_c"].to_numpy() if kubik_sub.height > 0 else np.array([])
    kubik_stats = {
        "n_evaluated": int(len(kubik_vals)),
        "median_delta_c": float(np.median(kubik_vals)) if len(kubik_vals) else None,
        "p05_delta_c": float(np.percentile(kubik_vals, 5)) if len(kubik_vals) else None,
        "p95_delta_c": float(np.percentile(kubik_vals, 95)) if len(kubik_vals) else None,
        "n_abs_gt_4c": int(np.sum(np.abs(kubik_vals) >= 4.0)) if len(kubik_vals) else 0,
        "n_abs_gt_8c": int(np.sum(np.abs(kubik_vals) >= 8.0)) if len(kubik_vals) else 0,
        "n_ge_15c": int(np.sum(kubik_vals >= 15.0)) if len(kubik_vals) else 0,
        "n_le_neg8c": int(np.sum(kubik_vals <= -8.0)) if len(kubik_vals) else 0,
    }

    # QC correlations (Cramer's V and conditional anomalous/caution rates)
    qc_arr = logged_d["qc_status"].to_numpy()
    qc_corr_factors = {
        "Hydrogeological purpose": (
            np.where(logged_d["is_hydrogeological"].to_numpy(), "Hydrogeological", "Non-hydrogeol"),
        ),
        "Depth (<500m vs >=500m)": (
            np.where(logged_d["eff_depth_m"].to_numpy() < 500.0, "< 500 m", ">= 500 m"),
        ),
        "Macro-region": (logged_d["macro_region"].to_numpy(),),
        "Data source (GFU_DAT vs STG)": (
            np.where(
                logged_d["source_system"].str.contains("DAT").to_numpy(),
                "GFU_DAT",
                "STG / XLS",
            ),
        ),
        "Inclination (Vertical vs Inclined)": (
            np.where(
                logged_d["is_vertical"].is_null().to_numpy(),
                "Unspecified",
                np.where(logged_d["is_vertical"].fill_null(True).to_numpy(), "Vertical", "Inclined"),
            ),
        ),
    }
    qc_correlation_rows: list[dict[str, Any]] = []
    for fname, (farr,) in qc_corr_factors.items():
        cv = _cramers_v(farr, qc_arr)
        for cat in np.unique(farr):
            mask = farr == cat
            n_cat = int(np.sum(mask))
            n_anom = int(np.sum(qc_arr[mask] == "anomalous"))
            n_caut = int(np.sum(qc_arr[mask] == "caution"))
            qc_correlation_rows.append(
                {
                    "factor": fname,
                    "category": str(cat),
                    "n_boreholes": n_cat,
                    "pct_anomalous": round(100.0 * n_anom / n_cat, 1) if n_cat else 0.0,
                    "pct_caution": round(100.0 * n_caut / n_cat, 1) if n_cat else 0.0,
                    "pct_good": round(100.0 * (n_cat - n_anom - n_caut) / n_cat, 1) if n_cat else 0.0,
                    "cramers_v": round(cv, 3),
                }
            )

    # Layer-by-layer gradients
    layer_gradients = compute_layer_gradients(logs)

    # Repeat logs anonymized stats
    repeat_bhs = logged_d.filter(pl.col("n_logs") > 1).sort(
        "repeat_max_delta_c", descending=True, nulls_last=True
    )
    repeat_summary = {
        "n_boreholes_with_repeat": repeat_bhs.height,
        "n_delta_ge_1c": repeat_bhs.filter(pl.col("repeat_max_delta_c") >= 1.0).height,
        "max_delta_c": float(repeat_bhs["repeat_max_delta_c"].max()) if repeat_bhs.height else 0.0,
    }

    # Conductivity & Lithology summary
    cond_grouped = cond.with_columns(
        pl.col("rock_description")
        .fill_null("")
        .map_elements(classify_czech_rock_group, return_dtype=pl.Utf8)
        .alias("rock_group"),
        pl.when(pl.col("k_aniso_flag").str.starts_with("wet"))
        .then(pl.lit("wet"))
        .otherwise(pl.lit("dry / primary"))
        .alias("moisture_state"),
    )
    cond_group_stats = (
        cond_grouped.group_by("rock_group")
        .agg(
            [
                pl.len().alias("n_samples"),
                pl.col("k_w_mk").median().round(2).alias("median_k_w_mk"),
                pl.col("k_w_mk").quantile(0.25).round(2).alias("p25_k_w_mk"),
                pl.col("k_w_mk").quantile(0.75).round(2).alias("p75_k_w_mk"),
            ]
        )
        .sort("n_samples", descending=True)
        .to_dicts()
    )
    litho_grouped = litho.with_columns(
        pl.col("rock_description")
        .fill_null("")
        .map_elements(classify_czech_rock_group, return_dtype=pl.Utf8)
        .alias("rock_group")
    )
    litho_top_groups = (
        litho_grouped.group_by("rock_group")
        .agg(pl.len().alias("n_intervals"))
        .sort("n_intervals", descending=True)
        .with_columns((100.0 * pl.col("n_intervals") / litho.height).round(1).alias("pct_intervals"))
        .to_dicts()
    )

    # Matching summary
    htm_root_cnt = raw_litho_meta.filter(pl.col("source_system") == "CGS_HTM").height
    htm_gfu_cnt = raw_litho_meta.filter(pl.col("source_system") == "GFU_HTM").height
    docx_cnt = raw_litho_meta.filter(pl.col("source_system") == "GFU_DOCX").height
    match_counts = (
        match_diag.group_by(["source_system", "match_method"]).len().to_dicts()
        if match_diag.height > 0
        else []
    )
    coord_diffs = (
        match_diag["coord_diff_m"].drop_nulls().to_numpy()
        if match_diag.height > 0 and "coord_diff_m" in match_diag.columns
        else np.array([])
    )

    # =========================================================================
    # FIGURE GENERATION (strictly dpi=130, English labels, anonymized)
    # =========================================================================
    fig_dir = paths.eda_figures
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Fig 01: Spatial Map (with CZ border & A1-E3 grid) + Grouped Depth Histogram (0..3500 m) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax0, ax1 = axes
    _plot_cz_basemap(ax0, border_rings, show_grid=True, show_cities=True)
    if major.height > 0:
        ax0.scatter(
            major["x_sjtsk"].to_numpy() / 1000.0,
            major["y_sjtsk"].to_numpy() / 1000.0,
            s=18,
            alpha=0.55,
            c="#b2bec3",
            edgecolors="#636e72",
            linewidths=0.5,
            label=f"MAJOR buffer (n={major.height})",
            zorder=2,
        )
    if coords_df.height > 0:
        d_km = coords_df["eff_depth_m"].fill_null(0.0).to_numpy() / 1000.0
        sc = ax0.scatter(
            coords_df["x_sjtsk"].to_numpy() / 1000.0,
            coords_df["y_sjtsk"].to_numpy() / 1000.0,
            c=np.clip(d_km, 0.0, 3.2),
            cmap="viridis",
            s=20,
            alpha=0.9,
            label=f"Logged boreholes (n={coords_df.height}, {n_missing_coords} no coords)",
            zorder=3,
        )
        plt.colorbar(sc, ax=ax0, shrink=0.82, label="Max borehole depth (km)")
        deep_mask = d_km >= 2.0
        if np.any(deep_mask):
            ax0.scatter(
                coords_df["x_sjtsk"].to_numpy()[deep_mask] / 1000.0,
                coords_df["y_sjtsk"].to_numpy()[deep_mask] / 1000.0,
                facecolors="none",
                edgecolors="red",
                s=65,
                linewidths=1.3,
                label=f"Deep >= 2.0 km (n={int(np.sum(deep_mask))})",
                zorder=4,
            )
    ax0.set_title("Spatial Distribution of Borehole Logs over CZ (EPSG:5514)")
    ax0.set_xlabel("S-JTSK Easting X (km)")
    ax0.set_ylabel("S-JTSK Northing Y (km)")
    ax0.legend(loc="lower left", fontsize=7.5, framealpha=0.9)

    # Right panel: Grouped bar chart on linear scale over 0..3500 m
    bin_edges = np.arange(0.0, 3501.0, 500.0)
    bin_labels = ["0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5"]
    boh_d = logged_d.filter(pl.col("macro_region") == "Bohemia (A-C)")["eff_depth_m"].drop_nulls().to_numpy()
    mor_d = logged_d.filter(pl.col("macro_region") == "Moravia-Silesia (D-E)")["eff_depth_m"].drop_nulls().to_numpy()
    boh_cnts, _ = np.histogram(boh_d, bins=bin_edges)
    mor_cnts, _ = np.histogram(mor_d, bins=bin_edges)
    x_pos = np.arange(len(bin_labels))
    bar_w = 0.38
    b1 = ax1.bar(x_pos - bar_w / 2, boh_cnts, width=bar_w, color="#2980b9", label=f"Bohemia A-C (n={len(boh_d)})")
    b2 = ax1.bar(x_pos + bar_w / 2, mor_cnts, width=bar_w, color="#e67e22", label=f"Moravia-Silesia D-E (n={len(mor_d)})")
    for bars in (b1, b2):
        for rect in bars:
            h = int(rect.get_height())
            if h > 0:
                ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.5, str(h), ha="center", va="bottom", fontsize=7.5)
    ax1.axvline(3.5, color="red", linestyle="--", linewidth=1.2, label="2.0 km threshold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bin_labels, fontsize=8.5)
    ax1.set_ylim(0, max(int(boh_cnts.max()), int(mor_cnts.max())) * 1.16)
    ax1.set_title("Depth Distribution by Macro-Region (0-3.5 km, Linear Scale)")
    ax1.set_xlabel("Max Borehole Depth Bin (km)")
    ax1.set_ylabel("Number of Boreholes")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "01_spatial_and_depth_distribution.png", dpi=130)
    plt.close(fig)

    # --- Fig 02: QC Histograms (explicit overflow bin >= +15 C) + Anomalies Map (n=381, 7 missing) ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.3]})
    if len(kubik_vals) > 0:
        clipped_k = np.clip(kubik_vals, -8.0, 15.0)
        bins_k = np.arange(-8.0, 16.5, 1.0)
        counts_k, _ = np.histogram(clipped_k, bins=bins_k)
        centers_k = 0.5 * (bins_k[:-1] + bins_k[1:])
        colors_k = ["#487eb0"] * len(centers_k)
        colors_k[0] = "#e84118"
        colors_k[-1] = "#e84118"
        axes[0].bar(centers_k, counts_k, width=0.9, color=colors_k, edgecolor="white")
        axes[0].axvline(-4.0, color="#e67e22", linestyle="--", lw=1.2, label="Warn (+/-4 C)")
        axes[0].axvline(4.0, color="#e67e22", linestyle="--", lw=1.2)
        axes[0].axvline(kubik_stats["median_delta_c"], color="black", linestyle="-", lw=1.1, label=f"Median ({kubik_stats['median_delta_c']:+.1f} C)")
        axes[0].annotate(
            f"Overflow >= +15 C\n(n={kubik_stats['n_ge_15c']})",
            xy=(15.0, counts_k[-1]),
            xytext=(9.0, max(counts_k) * 0.72),
            arrowprops={"arrowstyle": "->", "color": "#e84118", "lw": 1.0},
            fontsize=7.5,
            color="#c23616",
            fontweight="bold",
        )
        axes[0].set_title(f"Shallow Temp - Kubik Surface Temp (n={kubik_stats['n_evaluated']})")
        axes[0].set_xlabel("Delta T (deg C, clipped at [-8, +15])")
        axes[0].set_ylabel("Boreholes")
        axes[0].legend(fontsize=7.5, loc="upper left")
        axes[0].grid(axis="y", alpha=0.25)

    grads = logged_d["mean_gradient_c_per_km"].drop_nulls().to_numpy()
    if len(grads) > 0:
        axes[1].hist(np.clip(grads, -20.0, 80.0), bins=32, color="#0097a7", edgecolor="white")
        axes[1].axvline(0.0, color="#d63031", linestyle="--", lw=1.2, label="Inversion <= 0")
        axes[1].axvline(27.0, color="#2d3436", linestyle=":", lw=1.2, label="CZ mean (~27)")
        axes[1].axvline(65.0, color="#b71540", linestyle="--", lw=1.2, label="Convective >= 65")
        axes[1].set_title(f"Mean Thermal Gradient >= 30 m (n={len(grads)})")
        axes[1].set_xlabel("Gradient (deg C / km, clipped [-20, 80])")
        axes[1].set_ylabel("Boreholes")
        axes[1].legend(fontsize=7.5)
        axes[1].grid(axis="y", alpha=0.25)

    _plot_cz_basemap(axes[2], border_rings, show_grid=True, show_cities=False)
    status_colors = {"good": "#2b83ba", "caution": "#f39c12", "anomalous": "#d63031"}
    for st, col in status_colors.items():
        sub_st = coords_df.filter(pl.col("qc_status") == st)
        if sub_st.height > 0:
            axes[2].scatter(
                sub_st["x_sjtsk"].to_numpy() / 1000.0,
                sub_st["y_sjtsk"].to_numpy() / 1000.0,
                s=18,
                c=col,
                alpha=0.85,
                label=f"{st} (n={sub_st.height})",
                zorder=3,
            )
    axes[2].set_title(f"QC Stratification Map (n={coords_df.height}, {n_missing_coords} missing coords)")
    axes[2].set_xlabel("S-JTSK Easting X (km)")
    axes[2].set_ylabel("S-JTSK Northing Y (km)")
    axes[2].legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(fig_dir / "02_qc_and_anomalies.png", dpi=130)
    plt.close(fig)

    # --- Fig 03: Empirical Variograms with n_pairs bars, range highlight (55-75 km) & low-pair shading ---
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2))
    vario_specs = [
        (axes[0, 0], vario_grad, "Empirical Variogram: Mean Gradient (C/km)", "Semivariance ((C/km)^2)"),
        (axes[0, 1], vario_t500, "Empirical Variogram: T at 500 m (deg C)", "Semivariance (C^2)"),
        (axes[1, 0], vario_t1000, "Empirical Variogram: T at 1000 m (deg C)", "Semivariance (C^2)"),
        (axes[1, 1], vario_q0, "Empirical Variogram: Surface Heat Flow q0", "Semivariance ((mW/m^2)^2)"),
    ]
    for ax, vdict, title, ylabel in vario_specs:
        if vdict["lag_km"]:
            lags = np.asarray(vdict["lag_km"], dtype=float)
            semiv = np.asarray(vdict["semivariance"], dtype=float)
            npairs = np.asarray(vdict["n_pairs"], dtype=float)

            # Secondary axis for n_pairs bars
            ax_cnt = ax.twinx()
            bar_colors = ["#dfe6e9" if (p >= 30 and lg <= 120.0) else "#fab1a0" for p, lg in zip(npairs, lags, strict=True)]
            ax_cnt.bar(lags, npairs, width=7.5, color=bar_colors, alpha=0.45, zorder=0)
            ax_cnt.set_ylabel("Pair count (n_pairs)", fontsize=8, color="#636e72")
            ax_cnt.tick_params(axis="y", labelsize=7.5, colors="#636e72")
            ax_cnt.set_ylim(0, max(npairs) * 1.45)

            ax.set_zorder(ax_cnt.get_zorder() + 1)
            ax.patch.set_visible(False)
            ax.axvspan(55.0, 75.0, color="#2ecc71", alpha=0.14, label="Effective range (55-75 km)")
            # Shade unreliable tail where h > 120 km or n_pairs < 30
            low_lags = lags[(npairs < 30) | (lags > 120.0)]
            if len(low_lags) > 0:
                ax.axvspan(float(low_lags.min()) - 5.0, float(lags.max()) + 5.0, color="#d63031", alpha=0.08, label="Low-pair / edge zone")

            ax.plot(lags, semiv, marker="o", color="#0984e3", lw=1.8, markersize=5, zorder=4, label="Semivariance")
            for lg, sv, np_val in zip(lags, semiv, npairs, strict=True):
                if np_val < 30 or lg in (5.0, 55.0, 75.0, 145.0):
                    ax.annotate(f"n={int(np_val)}", (lg, sv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.5, color="#2d3436")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Lag Distance h (km)")
        ax.set_ylabel(ylabel)
        if vdict["semivariance"]:
            ax.set_ylim(0, max(vdict["semivariance"]) * 1.18)
        ax.legend(loc="upper left", fontsize=7.2, framealpha=0.88)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "03_empirical_variograms.png", dpi=130)
    plt.close(fig)

    # --- Fig 04: Deep Boreholes Focus (>= 1500 m map + anonymized >= 2000 m T(z) curves) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    _plot_cz_basemap(axes[0], border_rings, show_grid=True, show_cities=True)
    deep_1500_2000 = coords_df.filter((pl.col("eff_depth_m") >= 1500.0) & (pl.col("eff_depth_m") < 2000.0))
    deep_2000_geo = coords_df.filter(pl.col("eff_depth_m") >= 2000.0)
    if deep_1500_2000.height > 0:
        axes[0].scatter(
            deep_1500_2000["x_sjtsk"].to_numpy() / 1000.0,
            deep_1500_2000["y_sjtsk"].to_numpy() / 1000.0,
            s=48,
            c="#f39c12",
            edgecolors="black",
            linewidths=0.7,
            label=f"1.5-2.0 km (n={deep_1500_2000.height}, 1 shaft no coords)",
            zorder=4,
        )
    if deep_2000_geo.height > 0:
        axes[0].scatter(
            deep_2000_geo["x_sjtsk"].to_numpy() / 1000.0,
            deep_2000_geo["y_sjtsk"].to_numpy() / 1000.0,
            s=85,
            c="#d63031",
            marker="D",
            edgecolors="black",
            linewidths=0.9,
            label=f">= 2.0 km (n={deep_2000_geo.height}; 7 Moravia, 1 Bohemia)",
            zorder=5,
        )
    axes[0].set_title("Deep Boreholes Focus (>= 1.5 km) and Regional Skew")
    axes[0].set_xlabel("S-JTSK Easting X (km)")
    axes[0].set_ylabel("S-JTSK Northing Y (km)")
    axes[0].legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    axes[1].axvspan(0.0, 100.0, color="#fdcb6e", alpha=0.22, label="Shallow disturbed zone (0-100 m)")
    axes[1].axvline(1000.0, color="#d63031", linestyle="--", lw=1.4, label="Leave-Deep-Bottom-Out z_cut (1000 m)")
    cmap_deep = plt.get_cmap("tab10")
    for i_p, (lbl, d_arr, t_arr) in enumerate(deep_profiles_for_plot):
        # Decimate dense arrays for crisp plotting
        step = max(1, len(d_arr) // 300)
        axes[1].plot(d_arr[::step], t_arr[::step], lw=1.4, color=cmap_deep(i_p % 10), label=lbl)
    axes[1].set_title("Anonymized Temperature Profiles >= 2.0 km (n=8)")
    axes[1].set_xlabel("Depth z (m)")
    axes[1].set_ylabel("Temperature (deg C)")
    axes[1].legend(loc="upper left", fontsize=7.0, framealpha=0.9)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "04_deep_boreholes_focus.png", dpi=130)
    plt.close(fig)

    # --- Fig 05: QC Anomalies Only (by dominant cause) + Cause Correlation Heatmap + Gradient Boxplot ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.25, 1.05, 1.0]})
    _plot_cz_basemap(axes[0], border_rings, show_grid=True, show_cities=False)
    anom_geo = coords_df.filter(pl.col("qc_status") != "good").with_columns(
        pl.col("qc_flags").map_elements(_dominant_qc_cause, return_dtype=pl.Utf8).alias("cause")
    )
    cause_palette = {
        "Thermal inversion": "#d63031",
        "Extreme gradient (>= 65 C/km)": "#8e44ad",
        "Kubik surface outlier": "#e67e22",
        "Hydrogeological purpose": "#0984e3",
        "Repeat-log disequilibrium": "#00b894",
        "Abrupt step jump": "#e84393",
        "Inclined borehole": "#636e72",
    }
    for cause, col in cause_palette.items():
        sub_c = anom_geo.filter(pl.col("cause") == cause)
        if sub_c.height > 0:
            axes[0].scatter(
                sub_c["x_sjtsk"].to_numpy() / 1000.0,
                sub_c["y_sjtsk"].to_numpy() / 1000.0,
                s=22,
                c=col,
                alpha=0.88,
                label=f"{cause} (n={sub_c.height})",
                zorder=3,
            )
    axes[0].set_title(f"Caution & Anomalous Boreholes by Cause (n={anom_geo.height})")
    axes[0].set_xlabel("S-JTSK Easting X (km)")
    axes[0].set_ylabel("S-JTSK Northing Y (km)")
    axes[0].legend(loc="lower left", fontsize=6.8, framealpha=0.9)

    # Heatmap of % anomalous & % caution across metadata factors
    hm_labels = [f"{r['category']} (n={r['n_boreholes']})" for r in qc_correlation_rows]
    hm_mat = np.array([[r["pct_anomalous"], r["pct_caution"], r["pct_good"]] for r in qc_correlation_rows])
    im = axes[1].imshow(hm_mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["Anomalous %", "Caution %", "Good %"], fontsize=8.5)
    axes[1].set_yticks(np.arange(len(hm_labels)))
    axes[1].set_yticklabels(hm_labels, fontsize=7.5)
    for r_i in range(hm_mat.shape[0]):
        for c_i in range(hm_mat.shape[1]):
            val = hm_mat[r_i, c_i]
            axes[1].text(c_i, r_i, f"{val:.0f}%", ha="center", va="center", fontsize=7.2, color="black" if val < 55 else "white")
    axes[1].set_title("QC Status Rates Across Metadata Factors")
    plt.colorbar(im, ax=axes[1], shrink=0.75, label="Share (%)")

    # Boxplot of gradients across regimes/regions
    box_groups = [
        ("Good conductive", logged_d.filter(pl.col("qc_status") == "good")["mean_gradient_c_per_km"].drop_nulls().to_numpy()),
        ("Hydrogeological", logged_d.filter(pl.col("is_hydrogeological"))["mean_gradient_c_per_km"].drop_nulls().to_numpy()),
        ("A1 Ohre Rift", logged_d.filter(pl.col("square_code") == "A1")["mean_gradient_c_per_km"].drop_nulls().to_numpy()),
        ("B1/C1 Cretaceous", logged_d.filter(pl.col("square_code").is_in(["B1", "C1"]))["mean_gradient_c_per_km"].drop_nulls().to_numpy()),
        ("E2 Ostrava", logged_d.filter(pl.col("square_code") == "E2")["mean_gradient_c_per_km"].drop_nulls().to_numpy()),
    ]
    b_data = [np.clip(arr, -20.0, 90.0) for _, arr in box_groups if len(arr) > 0]
    b_lbls = [f"{name}\n(n={len(arr)})" for name, arr in box_groups if len(arr) > 0]
    axes[2].boxplot(b_data, tick_labels=b_lbls, patch_artist=True, boxprops={"facecolor": "#dff9fb"})
    axes[2].axhline(27.0, color="#2d3436", ls=":", lw=1.0, label="CZ mean ~27")
    axes[2].axhline(0.0, color="#d63031", ls="--", lw=0.9)
    axes[2].set_title("Gradient Distribution by Regime & Region")
    axes[2].set_ylabel("Mean Gradient (deg C / km)")
    axes[2].tick_params(axis="x", labelsize=7.5, labelrotation=18)
    axes[2].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "05_qc_anomalies_and_correlations.png", dpi=130)
    plt.close(fig)

    # --- Fig 06: Regime Profiles Atlas (4 anonymized types) + Depth-Layer Gradients ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0]})
    # Select 4 anonymized representative profiles programmatically by physical properties
    clean_cond_cand = logged_d.filter(
        (pl.col("qc_status") == "good") & (pl.col("eff_depth_m") >= 700.0) & (pl.col("eff_depth_m") <= 1600.0)
    ).sort("eff_depth_m", descending=True)
    sed_cand = logged_d.filter(
        (pl.col("qc_status") == "good") & (pl.col("square_code") == "E2") & (pl.col("eff_depth_m") >= 1000.0)
    )
    hydro_cand = logged_d.filter(
        (pl.col("is_convective_candidate")) & (pl.col("eff_depth_m") >= 150.0) & (pl.col("mean_gradient_c_per_km") >= 65.0)
    )
    rep_cand = logged_d.filter((pl.col("n_logs") >= 2) & (pl.col("repeat_max_delta_c") >= 1.2)).sort(
        "repeat_max_delta_c", descending=True
    )

    atlas_specs: list[tuple[str, str, str]] = []
    if clean_cond_cand.height > 0:
        atlas_specs.append(("Conductive profile (deep reference)", clean_cond_cand["preferred_log_uid"][0], "#2980b9"))
    if sed_cand.height > 0:
        atlas_specs.append(("Sedimentary basin profile", sed_cand["preferred_log_uid"][0], "#27ae60"))
    if hydro_cand.height > 0:
        atlas_specs.append(("Hydrothermal / high-gradient regime", hydro_cand["preferred_log_uid"][0], "#d63031"))

    for lbl, luid, col in atlas_specs:
        sub_p = logs.filter((pl.col("log_uid") == luid) & (pl.col("qc_flag") != "padding_zero_sentinel")).sort("depth_m")
        d_a, t_a = sub_p["depth_m"].to_numpy(), sub_p["temp_c"].to_numpy()
        step = max(1, len(d_a) // 250)
        axes[0].plot(d_a[::step], t_a[::step], lw=1.8, color=col, label=lbl)

    if rep_cand.height > 0:
        bh_rep = rep_cand["borehole_uid"][0]
        rep_logs = (
            logs.filter((pl.col("borehole_uid") == bh_rep) & (pl.col("qc_flag") != "padding_zero_sentinel"))
            .sort(["measurement_year", "depth_m"])
        )
        years = sorted(rep_logs["measurement_year"].drop_nulls().unique().to_list())
        for yi, ls_style in zip([years[0], years[-1]] if len(years) >= 2 else years[:1], ["--", "-"], strict=False):
            sub_y = rep_logs.filter(pl.col("measurement_year") == yi).sort("depth_m")
            axes[0].plot(
                sub_y["depth_m"].to_numpy(),
                sub_y["temp_c"].to_numpy(),
                lw=1.6,
                linestyle=ls_style,
                color="#8e44ad",
                label=f"Repeat-log disequilibrium ({yi})",
            )

    axes[0].axvspan(0.0, 30.0, color="#fab1a0", alpha=0.25, label="Seasonal cutoff (0-30 m)")
    axes[0].set_title("Representative Thermal Regimes Atlas (Anonymized)")
    axes[0].set_xlabel("Depth z (m)")
    axes[0].set_ylabel("Temperature (deg C)")
    axes[0].set_xlim(0, 1800)
    axes[0].legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    axes[0].grid(alpha=0.3)

    # Right panel: Median & IQR gradient by depth layer
    lg_labels = [f"{r['layer']}\n(n={r['n_boreholes']})" for r in layer_gradients]
    medians = [r["median_grad"] or 0.0 for r in layer_gradients]
    p25s = [r["p25_grad"] or 0.0 for r in layer_gradients]
    p75s = [r["p75_grad"] or 0.0 for r in layer_gradients]
    y_err_lo = np.maximum(0.0, np.array(medians) - np.array(p25s))
    y_err_hi = np.maximum(0.0, np.array(p75s) - np.array(medians))
    xp = np.arange(len(lg_labels))
    axes[1].bar(xp, medians, width=0.55, color="#00cec9", edgecolor="#2d3436", alpha=0.85)
    axes[1].errorbar(xp, medians, yerr=[y_err_lo, y_err_hi], fmt="none", ecolor="#2d3436", capsize=5, lw=1.4, label="IQR (P25-P75)")
    axes[1].axhline(27.0, color="#636e72", ls="--", lw=1.1, label="CZ mean gradient (~27 C/km)")
    for xi, med in zip(xp, medians, strict=True):
        axes[1].text(xi, med + 1.0, f"{med:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(lg_labels, fontsize=8)
    axes[1].set_title("Depth-Layer Thermal Gradient (Median & IQR)")
    axes[1].set_ylabel("Gradient (deg C / km)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "06_regime_profiles_atlas.png", dpi=130)
    plt.close(fig)

    # --- Fig 07: Conductivity & Lithology Petrophysical Overview (explicit n on dry vs wet) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
    rock_order = [r["rock_group"] for r in cond_group_stats if r["n_samples"] >= 3]
    k_boxes = [
        cond_grouped.filter(pl.col("rock_group") == rg)["k_w_mk"].to_numpy() for rg in rock_order
    ]
    short_names = {
        "Unspecified / core loss": "Unspecified",
        "Sandstone / Conglomerate": "Sandstone",
        "Metamorphic (Phyllite/Gneiss)": "Metamorphic",
        "Siltstone / Claystone / Marl": "Siltstone/Marl",
        "Granite / Granitoid": "Granite",
        "Other rock types": "Other",
    }
    k_lbls = [
        f"{short_names.get(rg, rg.split('/')[0].strip())}\n(n={len(arr)})"
        for rg, arr in zip(rock_order, k_boxes, strict=True)
    ]
    axes[0].boxplot(k_boxes, tick_labels=k_lbls, patch_artist=True, boxprops={"facecolor": "#ffeaa7"})
    dry_vals = cond_grouped.filter(pl.col("moisture_state") == "dry / primary")["k_w_mk"].to_numpy()
    wet_vals = cond_grouped.filter(pl.col("moisture_state") == "wet")["k_w_mk"].to_numpy()
    axes[0].set_ylim(0.5, min(7.5, float(cond["k_w_mk"].max()) * 1.12))
    axes[0].set_title(
        f"Lab Thermal Conductivity (n={cond.height}; dry/primary n={len(dry_vals)}, wet n={len(wet_vals)})",
        fontsize=9.5,
    )
    axes[0].set_ylabel("Thermal Conductivity (W / (m*K))")
    axes[0].tick_params(axis="x", labelsize=7.8, labelrotation=12)
    axes[0].grid(axis="y", alpha=0.25)
    # Inset annotation comparing dry vs wet medians
    axes[0].text(
        0.97,
        0.95,
        f"Dry/primary median: {np.median(dry_vals):.2f} W/(m*K) (n={len(dry_vals)})\n"
        f"Wet median: {np.median(wet_vals):.2f} W/(m*K) (n={len(wet_vals)})",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#b2bec3"},
    )

    top_lith = litho_top_groups[:10]
    y_l = np.arange(len(top_lith))[::-1]
    cnt_l = [r["n_intervals"] for r in top_lith]
    lbl_l = [f"{r['rock_group']} ({r['pct_intervals']:.1f}%)" for r in top_lith]
    axes[1].barh(y_l, cnt_l, color="#6c5ce7", alpha=0.85)
    axes[1].set_yticks(y_l)
    axes[1].set_yticklabels(lbl_l, fontsize=8.2)
    for yi, cnt_val in zip(y_l, cnt_l, strict=True):
        axes[1].text(cnt_val + 400, yi, f"{cnt_val:,}", va="center", fontsize=7.6)
    axes[1].set_xlim(0, max(cnt_l) * 1.18)
    axes[1].set_title(f"Lithology Rock Groups in GDO Profiles (n={litho.height:,} intervals)")
    axes[1].set_xlabel("Number of Lithological Intervals")
    axes[1].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "07_conductivity_and_lithology_overview.png", dpi=130)
    plt.close(fig)

    # --- Fig 08: Surface Heat Flow q0 (STG vs MAJOR separated) + Spatial Block CV 25x25 km Grid ---
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    _plot_cz_basemap(axes[0], border_rings, show_grid=True, show_cities=True)
    stg_q0 = boreholes.filter(pl.col("heat_flow_mw_m2").is_not_null() & pl.col("x_sjtsk").is_not_null())
    vmin_q, vmax_q = 30.0, 110.0
    if major.height > 0:
        axes[0].scatter(
            major["x_sjtsk"].to_numpy() / 1000.0,
            major["y_sjtsk"].to_numpy() / 1000.0,
            c=major["heat_flow_mw_m2"].to_numpy(),
            cmap="plasma",
            vmin=vmin_q,
            vmax=vmax_q,
            marker="D",
            s=28,
            edgecolors="#2d3436",
            linewidths=0.6,
            label=f"MAJOR buffer (n={major.height})",
            zorder=3,
        )
    if stg_q0.height > 0:
        sc_s = axes[0].scatter(
            stg_q0["x_sjtsk"].to_numpy() / 1000.0,
            stg_q0["y_sjtsk"].to_numpy() / 1000.0,
            c=stg_q0["heat_flow_mw_m2"].to_numpy(),
            cmap="plasma",
            vmin=vmin_q,
            vmax=vmax_q,
            marker="o",
            s=36,
            edgecolors="white",
            linewidths=0.7,
            label=f"STG boreholes (n={stg_q0.height})",
            zorder=4,
        )
        plt.colorbar(sc_s, ax=axes[0], shrink=0.82, label="Surface Heat Flow q0 (mW/m^2)")
    axes[0].set_title("Surface Heat Flow q0: Internal STG vs Cross-Border MAJOR")
    axes[0].set_xlabel("S-JTSK Easting X (km)")
    axes[0].set_ylabel("S-JTSK Northing Y (km)")
    axes[0].legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    # Right panel: 25x25 km Spatial Block CV grid (5 folds) with 25 km exclusion buffer preview
    _plot_cz_basemap(axes[1], border_rings, show_grid=False, show_cities=False)
    bx_idx = np.floor(coords_df["x_sjtsk"].to_numpy() / 25_000.0).astype(int)
    by_idx = np.floor(coords_df["y_sjtsk"].to_numpy() / 25_000.0).astype(int)
    unique_blocks = sorted(set(zip(bx_idx.tolist(), by_idx.tolist(), strict=True)))
    fold_cmap = ["#74b9ff", "#55efc4", "#ffeaa7", "#a29bfe", "#ff7675"]
    example_test_fold = 4
    test_blocks = [b for bi, b in enumerate(unique_blocks) if (bi % 5) == example_test_fold]

    # Draw 25 km exclusion buffer around test blocks
    for bxi, byi in test_blocks:
        buf_rect = mpatches.Rectangle(
            (bxi * 25.0 - 25.0, byi * 25.0 - 25.0),
            75.0,
            75.0,
            facecolor="#d63031",
            alpha=0.07,
            edgecolor="none",
            zorder=1,
        )
        axes[1].add_patch(buf_rect)

    for bi, (bxi, byi) in enumerate(unique_blocks):
        f_id = bi % 5
        is_test = f_id == example_test_fold
        rect = mpatches.Rectangle(
            (bxi * 25.0, byi * 25.0),
            25.0,
            25.0,
            facecolor=fold_cmap[f_id],
            alpha=0.65 if is_test else 0.42,
            edgecolor="#d63031" if is_test else "#636e72",
            linewidth=1.3 if is_test else 0.6,
            zorder=2 if not is_test else 3,
        )
        axes[1].add_patch(rect)

    axes[1].scatter(
        coords_df["x_sjtsk"].to_numpy() / 1000.0,
        coords_df["y_sjtsk"].to_numpy() / 1000.0,
        s=7,
        c="#2d3436",
        alpha=0.7,
        zorder=4,
    )
    legend_handles = [
        mpatches.Patch(facecolor=fold_cmap[4], edgecolor="#d63031", alpha=0.65, label=f"Example Test Fold 5 ({len(test_blocks)} blocks)"),
        mpatches.Patch(facecolor="#d63031", alpha=0.18, label="25 km exclusion buffer"),
        mpatches.Patch(facecolor="#74b9ff", edgecolor="#636e72", alpha=0.45, label=f"Training Folds 1-4 ({len(unique_blocks)-len(test_blocks)} blocks)"),
    ]
    axes[1].set_title(f"Spatial Block CV Grid: {len(unique_blocks)} Blocks (25x25 km) + 25 km Buffer")
    axes[1].set_xlabel("S-JTSK Easting X (km)")
    axes[1].set_ylabel("S-JTSK Northing Y (km)")
    axes[1].legend(handles=legend_handles, loc="lower left", fontsize=7.5, framealpha=0.92)
    plt.tight_layout()
    fig.savefig(fig_dir / "08_heat_flow_and_spatial_cv_grid.png", dpi=130)
    plt.close(fig)

    eda_summary = {
        "counts": {
            "total_boreholes_registry": boreholes.height,
            "boreholes_with_temp_log": logged_bh.height,
            "boreholes_with_temp_log_coords": coords_df.height,
            "boreholes_with_lithology": boreholes.filter(pl.col("has_lithology")).height,
            "boreholes_with_conductivity": boreholes.filter(pl.col("has_conductivity")).height,
            "temp_log_rows_total": logs.height,
            "temp_log_rows_padding_zero": logs.filter(
                pl.col("qc_flag") == "padding_zero_sentinel"
            ).height,
            "conductivity_rows": cond.height,
            "conductivity_dry_primary": int(len(dry_vals)),
            "conductivity_wet": int(len(wet_vals)),
            "lithology_intervals": litho.height,
            "major_points": major.height,
            "stg_heat_flow_points": stg_q0.height,
            "htm_root_cgs": htm_root_cnt,
            "htm_gfu_subdir": htm_gfu_cnt,
            "docx_gfu": docx_cnt,
        },
        "square_coverage": square_cov,
        "depth_bins": depth_bins,
        "regional_depth_counts": regional_depth_counts,
        "deep_boreholes_anonymized": deep_anonymized_summary,
        "nearest_neighbor_stats_km": nn_stats,
        "kubik_stats": kubik_stats,
        "qc_correlations": qc_correlation_rows,
        "layer_gradients": layer_gradients,
        "anomaly_by_square": anomaly_by_sq,
        "repeat_logs_summary": repeat_summary,
        "conductivity_by_rock_group": cond_group_stats,
        "lithology_top_groups": litho_top_groups,
        "spatial_cv_preview": {
            "block_size_km": 25.0,
            "buffer_km": 25.0,
            "n_non_empty_blocks": len(unique_blocks),
            "n_logged_with_coords": coords_df.height,
        },
        "htm_matching": {
            "counts": match_counts,
            "coord_diff_median_m": float(np.median(coord_diffs)) if len(coord_diffs) else None,
            "coord_diff_p95_m": float(np.percentile(coord_diffs, 95)) if len(coord_diffs) else None,
        },
        "variograms": {
            "gradient": vario_grad,
            "t500m": vario_t500,
            "t1000m": vario_t1000,
            "q0": vario_q0,
        },
    }
    (paths.interim / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return eda_summary


def main() -> None:
    res = run_eda_analysis()
    print(json.dumps(res["counts"], indent=2))


if __name__ == "__main__":
    main()
