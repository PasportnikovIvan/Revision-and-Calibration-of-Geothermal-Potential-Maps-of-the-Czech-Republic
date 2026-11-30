"""Quality control diagnostics: Kubik surface check, repeat-log deltas, and anomaly flags."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import polars as pl

from geotherm.config import ProjectPaths, QCConfig
from geotherm.etl.schemas import BOREHOLE_QC_SUMMARY_COLUMNS

logger = logging.getLogger("geotherm.qc")


def kubik_surface_temperature(
    elevation_m: float | np.ndarray,
    lat_wgs84: float | np.ndarray,
) -> float | np.ndarray:
    """Compute reference Czechia surface ground temperature via Kubik (1990).

    Formula: T_surf = 10.6 - 0.0047 * z_elev - 0.33 * (Lat - 50.0) [deg C]
    """
    return 10.6 - 0.0047 * elevation_m - 0.33 * (lat_wgs84 - 50.0)


def detect_padding_zeros(
    depths: np.ndarray,
    temps: np.ndarray,
) -> np.ndarray:
    """Identify leading, trailing, or interior exact 0.0 C placeholder entries in digitized logs."""
    n = len(temps)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(depths)
    d_s = depths[order]
    t_s = temps[order]

    is_zero = np.isclose(t_s, 0.0, atol=1e-6)
    if not np.any(is_zero):
        return np.zeros(n, dtype=bool)

    mask_sorted = np.zeros(n, dtype=bool)
    has_realistic_temps = bool(np.any((~is_zero) & (t_s >= 1.0)))
    if not has_realistic_temps:
        return np.zeros(n, dtype=bool)

    # Identify contiguous runs of exact 0.0 C
    i = 0
    while i < n:
        if not is_zero[i]:
            i += 1
            continue
        j = i
        while j < n and is_zero[j]:
            j += 1
        run_len = j - i
        prev_t = t_s[i - 1] if i > 0 else np.nan
        next_t = t_s[j] if j < n else np.nan
        # Flag any run >= 2 rows, or single 0.0 C adjacent to >= 1.0 C jump
        neighbor_jump = (not np.isnan(prev_t) and prev_t >= 1.0) or (
            not np.isnan(next_t) and next_t >= 1.0
        )
        if run_len >= 2 or (run_len == 1 and neighbor_jump and (d_s[i] <= 1.0 or i > 0)):
            mask_sorted[i:j] = True
        i = j

    mask = np.zeros(n, dtype=bool)
    mask[order] = mask_sorted
    return mask


def _choose_preferred_log(log_meta_rows: list[dict[str, Any]]) -> str:
    """Select the preferred (latest equilibrated, deepest) log_uid for a borehole."""

    def _score(r: dict[str, Any]) -> tuple[int, int, int, float, int]:
        year = int(r["measurement_year"]) if r.get("measurement_year") is not None else -1
        order = int(r["log_order"]) if r.get("log_order") is not None else 0
        # Prefer GFU_DAT (often explicitly equilibrated repeat logs) slightly over XLS duplicates
        src_prio = 2 if r.get("source_system") == "GFU_DAT" else (1 if "STG" in str(r.get("source_system")) else 0)
        max_d = float(r["max_depth_m"]) if r.get("max_depth_m") is not None else 0.0
        n_pts = int(r["n_points"]) if r.get("n_points") is not None else 0
        return (year, order, src_prio, round(max_d, 1), n_pts)

    best = max(log_meta_rows, key=_score)
    return str(best["log_uid"])


def _compute_repeat_max_delta(series_list: list[tuple[np.ndarray, np.ndarray]]) -> float | None:
    """Compute max |T_i(z) - T_j(z)| over overlapping depths across repeat logs."""
    if len(series_list) < 2:
        return None
    max_delta: float | None = None
    for i in range(len(series_list)):
        d_i, t_i = series_list[i]
        if len(d_i) < 2:
            continue
        for j in range(i + 1, len(series_list)):
            d_j, t_j = series_list[j]
            if len(d_j) < 2:
                continue
            ov_min = max(float(d_i.min()), float(d_j.min()))
            ov_max = min(float(d_i.max()), float(d_j.max()))
            if ov_max - ov_min < 10.0:
                continue
            grid = np.linspace(ov_min, ov_max, num=50)
            ti_interp = np.interp(grid, d_i, t_i)
            tj_interp = np.interp(grid, d_j, t_j)
            delta = float(np.max(np.abs(ti_interp - tj_interp)))
            if max_delta is None or delta > max_delta:
                max_delta = delta
    return max_delta


def compute_log_diagnostics(
    logs_df: pl.DataFrame,
    boreholes_df: pl.DataFrame,
    qc_config: QCConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compute row-level QC flags and borehole-level QC summary diagnostics.

    Returns (flagged_logs_df, borehole_qc_summary_df).
    """
    cfg = qc_config or QCConfig()
    if logs_df.height == 0:
        return logs_df, pl.DataFrame(schema={c: pl.Utf8 for c in BOREHOLE_QC_SUMMARY_COLUMNS})

    bh_lookup: dict[str, dict[str, Any]] = {
        str(r["borehole_uid"]): r for r in boreholes_df.to_dicts()
    }

    # Add row index to map row-level qc_flag back cleanly
    indexed_logs = logs_df.with_row_index("_row_idx")
    row_flags = ["ok"] * indexed_logs.height

    # First pass: detect padding zeros per log_uid
    valid_mask = np.ones(indexed_logs.height, dtype=bool)
    for _, grp in indexed_logs.group_by("log_uid", maintain_order=True):
        idxs = grp["_row_idx"].to_numpy()
        depths = grp["depth_m"].to_numpy()
        temps = grp["temp_c"].to_numpy()
        zmask = detect_padding_zeros(depths, temps)
        for r_idx, is_pad in zip(idxs, zmask, strict=True):
            if is_pad:
                valid_mask[r_idx] = False
                row_flags[r_idx] = "padding_zero_sentinel"

    # Second pass: per-borehole diagnostics
    summary_rows: list[dict[str, Any]] = []
    grouped_bh = indexed_logs.filter(pl.col("borehole_uid").is_not_null()).group_by(
        "borehole_uid", maintain_order=True
    )

    for (bh_uid,), bh_grp in grouped_bh:
        bh_uid_str = str(bh_uid)
        bh_meta = bh_lookup.get(bh_uid_str, {})
        elev = bh_meta.get("elevation_m")
        lat = bh_meta.get("lat_wgs84")
        is_hydro = bool(bh_meta.get("is_hydrogeological", False))
        is_vert = bh_meta.get("is_vertical")

        # Collect per-log metadata & valid series
        log_metas: list[dict[str, Any]] = []
        valid_series: list[tuple[np.ndarray, np.ndarray]] = []
        log_series_by_uid: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        for (l_uid,), l_grp in bh_grp.group_by("log_uid", maintain_order=True):
            r_idxs = l_grp["_row_idx"].to_numpy()
            d_all = l_grp["depth_m"].to_numpy()
            t_all = l_grp["temp_c"].to_numpy()
            v_local = valid_mask[r_idxs]
            d_val = d_all[v_local]
            t_val = t_all[v_local]
            if len(d_val) == 0:
                continue
            ord_idx = np.argsort(d_val)
            d_sorted = d_val[ord_idx]
            t_sorted = t_val[ord_idx]

            # Deduplicate identical depths by averaging temperature for interpolation
            uniq_d, inv = np.unique(d_sorted, return_inverse=True)
            uniq_t = np.bincount(inv, weights=t_sorted) / np.bincount(inv)

            first_row = l_grp.row(0, named=True)
            log_metas.append(
                {
                    "log_uid": str(l_uid),
                    "source_system": first_row.get("source_system"),
                    "measurement_year": first_row.get("measurement_year"),
                    "log_order": first_row.get("log_order"),
                    "max_depth_m": float(uniq_d.max()),
                    "n_points": int(len(d_sorted)),
                }
            )
            valid_series.append((uniq_d, uniq_t))
            log_series_by_uid[str(l_uid)] = (r_idxs, d_all, t_all)

        if not log_metas:
            continue

        preferred_uid = _choose_preferred_log(log_metas)
        pref_year = next(
            (m["measurement_year"] for m in log_metas if m["log_uid"] == preferred_uid), None
        )
        repeat_max_delta = _compute_repeat_max_delta(valid_series)

        # Mark non-preferred repeat log rows
        for l_uid_str, (r_idxs, _d_all, _) in log_series_by_uid.items():
            if l_uid_str != preferred_uid:
                for ri in r_idxs:
                    if row_flags[ri] == "ok":
                        row_flags[ri] = "non_preferred_repeat"

        # Analyze preferred log
        pref_r_idxs, pref_d_all, pref_t_all = log_series_by_uid[preferred_uid]
        pref_valid = valid_mask[pref_r_idxs]
        d_v = pref_d_all[pref_valid]
        t_v = pref_t_all[pref_valid]
        ord_p = np.argsort(d_v)
        d_p = d_v[ord_p]
        t_p = t_v[ord_p]

        # Shallowest point & Kubik surface anomaly check
        min_depth = float(d_p[0])
        max_depth = float(d_p[-1])
        shallowest_t = float(t_p[0])

        kubik_t: float | None = None
        kubik_delta: float | None = None
        if elev is not None and lat is not None:
            kubik_t = float(kubik_surface_temperature(float(elev), float(lat)))
            if min_depth <= cfg.kubik_max_eval_depth_m:
                kubik_delta = shallowest_t - kubik_t

        # Mark shallow seasonal rows on preferred log
        for ri, dv in zip(pref_r_idxs, pref_d_all, strict=True):
            if row_flags[ri] == "ok" and dv < cfg.shallow_seasonal_cutoff_m:
                row_flags[ri] = "shallow_seasonal"

        # Compute gradients over deep-enough segments (>= shallow_seasonal_cutoff_m if span allows)
        deep_mask = d_p >= cfg.shallow_seasonal_cutoff_m
        if np.sum(deep_mask) >= 2 and (d_p[deep_mask][-1] - d_p[deep_mask][0]) >= 20.0:
            d_grad = d_p[deep_mask]
            t_grad = t_p[deep_mask]
        else:
            d_grad = d_p
            t_grad = t_p

        mean_grad: float | None = None
        if len(d_grad) >= 2 and (d_grad[-1] - d_grad[0]) > 5.0:
            # Linear OLS slope in C/km
            slope_c_per_m = float(np.polyfit(d_grad, t_grad, 1)[0])
            mean_grad = slope_c_per_m * 1000.0

        # Detect step jumps and persistent inversions over >= 10 m lags
        has_inversion = False
        has_step_jump = False
        if len(d_p) >= 2:
            dz_adj = np.diff(d_p)
            dt_adj = np.diff(t_p)
            # Step jump: sudden jump > threshold within <= 10 m
            if np.any((dz_adj <= 10.0) & (np.abs(dt_adj) > cfg.extreme_step_jump_c)):
                has_step_jump = True

            # Inversion check on 20 m depth-binned means below seasonal cutoff
            if len(d_grad) >= 2 and (d_grad[-1] - d_grad[0]) >= 20.0:
                bin_ids = np.floor(d_grad / 20.0).astype(int)
                binned_t: list[float] = []
                binned_d: list[float] = []
                for bid in np.unique(bin_ids):
                    m_b = bin_ids == bid
                    binned_t.append(float(np.mean(t_grad[m_b])))
                    binned_d.append(float(np.mean(d_grad[m_b])))
                for bi in range(len(binned_t) - 1):
                    if binned_d[bi + 1] - binned_d[bi] >= 10.0 and (
                        binned_t[bi + 1] - binned_t[bi] <= -0.2
                    ):
                        has_inversion = True
                        break
            elif mean_grad is not None and mean_grad <= cfg.min_gradient_c_per_km:
                has_inversion = True

        # Flag Kubik surface outliers
        if kubik_delta is not None and abs(kubik_delta) >= cfg.kubik_surface_delta_warn_c:
            for ri, dv in zip(pref_r_idxs, pref_d_all, strict=True):
                if dv <= cfg.kubik_max_eval_depth_m and row_flags[ri] in (
                    "ok",
                    "shallow_seasonal",
                ):
                    row_flags[ri] = "kubik_surface_outlier"

        flags: list[str] = []
        if kubik_delta is not None and abs(kubik_delta) >= cfg.kubik_surface_delta_warn_c:
            flags.append("kubik_surface_outlier")
        if repeat_max_delta is not None and repeat_max_delta >= cfg.repeat_log_delta_warn_c:
            flags.append("repeat_log_disequilibrium")
        if has_inversion:
            flags.append("thermal_inversion")
        if has_step_jump:
            flags.append("step_jump")
        if mean_grad is not None and mean_grad >= cfg.convective_gradient_c_per_km:
            flags.append("extreme_high_gradient")
        if is_hydro:
            flags.append("hydrogeological_purpose")
        if is_vert is False:
            flags.append("inclined_borehole")

        is_convective = bool(
            (mean_grad is not None and mean_grad >= cfg.convective_gradient_c_per_km)
            or has_inversion
            or (is_hydro and (has_inversion or (mean_grad is not None and mean_grad > 45.0)))
        )

        if any(f in flags for f in ("thermal_inversion", "step_jump", "extreme_high_gradient")):
            qc_status = "anomalous"
        elif any(
            f in flags
            for f in ("kubik_surface_outlier", "repeat_log_disequilibrium", "hydrogeological_purpose")
        ):
            qc_status = "caution"
        else:
            qc_status = "good"

        summary_rows.append(
            {
                "borehole_uid": bh_uid_str,
                "n_logs": len(log_metas),
                "preferred_log_uid": preferred_uid,
                "preferred_year": pref_year,
                "repeat_max_delta_c": repeat_max_delta,
                "n_points": int(len(d_p)),
                "min_depth_m": min_depth,
                "max_depth_m": max_depth,
                "shallowest_temp_c": shallowest_t,
                "kubik_surf_temp_c": kubik_t,
                "kubik_delta_c": kubik_delta,
                "mean_gradient_c_per_km": mean_grad,
                "has_inversion": has_inversion,
                "has_step_jump": has_step_jump,
                "is_convective_candidate": is_convective,
                "is_hydrogeological": is_hydro,
                "is_vertical": is_vert,
                "qc_status": qc_status,
                "qc_flags": ";".join(flags) if flags else "none",
            }
        )

    flagged_logs_df = indexed_logs.with_columns(pl.Series("qc_flag", row_flags)).drop("_row_idx")
    summary_df = (
        pl.DataFrame(summary_rows, infer_schema_length=None).select(
            list(BOREHOLE_QC_SUMMARY_COLUMNS)
        )
        if summary_rows
        else pl.DataFrame()
    )
    return flagged_logs_df, summary_df


def run_qc_diagnostics(
    paths: ProjectPaths | None = None,
    qc_config: QCConfig | None = None,
) -> dict[str, Any]:
    """Run QC diagnostics on processed Parquet tables and persist updated flags + summary."""
    paths = paths or ProjectPaths()
    qc_config = qc_config or QCConfig()

    boreholes_df = pl.read_parquet(paths.processed / "boreholes.parquet")
    logs_df = pl.read_parquet(paths.processed / "temperature_logs.parquet")

    flagged_logs_df, qc_summary_df = compute_log_diagnostics(
        logs_df=logs_df, boreholes_df=boreholes_df, qc_config=qc_config
    )

    flagged_logs_df.write_parquet(paths.processed / "temperature_logs.parquet")
    qc_summary_df.write_parquet(paths.processed / "borehole_qc_summary.parquet")

    status_counts = (
        qc_summary_df.group_by("qc_status").len().to_dicts() if qc_summary_df.height > 0 else []
    )
    flag_counts = (
        flagged_logs_df.group_by("qc_flag").len().to_dicts() if flagged_logs_df.height > 0 else []
    )
    result = {
        "boreholes_with_qc": int(qc_summary_df.height),
        "qc_status_counts": status_counts,
        "row_qc_flag_counts": flag_counts,
    }
    (paths.interim / "qc_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("QC complete: %d boreholes summarized.", qc_summary_df.height)
    return result


def main() -> None:
    res = run_qc_diagnostics()
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
