"""Parsers for summary Excel workbooks, STG temperature log sheets, Vodivost, and special XLS files."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import openpyxl
import polars as pl
import xlrd

from geotherm.etl.crs import (
    detect_file_signature,
    fix_mojibake,
    normalize_borehole_name,
    normalize_gfu_sjtsk,
    sjtsk_to_wgs84,
    validate_bounds_buffer,
    validate_bounds_cz,
    wgs84_to_sjtsk,
)

_CELL_REF_RE = re.compile(r"^\s*=\s*([A-Z]{1,3})(\d+)\s*([+-])\s*(\d+(?:[.,]\d+)?)\s*$")
_SQUARE_RE = re.compile(r"^[A-E][1-3]$")


def _to_float(val: Any) -> float | None:
    """Safely convert Excel cell value to float, returning None on blanks/non-numeric."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return None if fval != fval else fval
    s = str(val).strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_id_token(val: Any) -> str | None:
    """Normalize integer Geofond/GDO IDs read from Excel (stripping trailing '.0')."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val != val:
            return None
        return str(int(round(val))) if abs(val - round(val)) < 1e-6 else str(val)
    s = fix_mojibake(str(val))
    if not s:
        return None
    if re.fullmatch(r"\d+\.0+", s):
        return s.split(".", 1)[0]
    if re.fullmatch(r"\d+", s):
        return s
    return None


def _col_letters_to_idx(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _eval_simple_formula(
    formula: str,
    grid_vals: list[list[Any]],
) -> float | None:
    """Evaluate simple arithmetic increment formulas such as '=B4+0.1'."""
    m = _CELL_REF_RE.match(formula)
    if not m:
        return None
    col_letters, row_str, op, const_str = m.groups()
    ref_r = int(row_str) - 1
    ref_c = _col_letters_to_idx(col_letters)
    if not (0 <= ref_r < len(grid_vals)) or not (0 <= ref_c < len(grid_vals[ref_r])):
        return None
    base = _to_float(grid_vals[ref_r][ref_c])
    if base is None:
        return None
    delta = float(const_str.replace(",", "."))
    return base + delta if op == "+" else base - delta


def _open_xlrd_czech(path: Path) -> xlrd.Book:
    """Open an OLE2 .xls workbook quietly, handling missing codepages."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return xlrd.open_workbook(str(path), logfile=open("nul", "w") if _is_windows() else None)


def _is_windows() -> bool:
    import os

    return os.name == "nt"


def _open_xlrd_safe(path: Path) -> xlrd.Book:
    """Open an OLE2 .xls workbook with suppressed stdout/logfile warnings."""
    import io

    sink = io.StringIO()
    return xlrd.open_workbook(str(path), logfile=sink)


def _is_stg_header_row(row: tuple[Any, ...] | list[Any]) -> bool:
    """Detect whether row 0 of an STG summary sheet is a header rather than data."""
    first = fix_mojibake(row[0] if len(row) > 0 else "").lower()
    if first == "polygon":
        return True
    joined = " ".join(fix_mojibake(c).lower() for c in row[:22] if c is not None)
    if any(tok in joined for tok in ("hloubka", "obec", "tep. tok", "teplota", "poznámky")):
        return True
    return False


def read_summary_workbooks(
    squares_root: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Read and cross-deduplicate STG, GFU, and MAJOR summary sheets across all 15 squares.

    Returns (stg_boreholes_df, gfu_points_df, major_df).
    """
    stg_rows: list[dict[str, Any]] = []
    gfu_rows: list[dict[str, Any]] = []
    major_rows: list[dict[str, Any]] = []

    summary_files = sorted(
        p
        for d in squares_root.iterdir()
        if d.is_dir() and _SQUARE_RE.match(d.name)
        for p in d.glob("*.xlsx")
        if p.stem.upper() == d.name.upper()
    )

    for path in summary_files:
        folder_sq = path.parent.name.upper()
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            # --- Sheet: STG ---
            if "STG" in wb.sheetnames:
                ws = wb["STG"]
                for r_idx, row in enumerate(ws.iter_rows(values_only=True)):
                    if not row or all(c is None or str(c).strip() == "" for c in row):
                        continue
                    if r_idx == 0 and _is_stg_header_row(row):
                        continue
                    first_str = fix_mojibake(row[0] if len(row) > 0 else "")
                    if first_str.lower() == "polygon":
                        continue

                    def _cell(i: int, r: tuple[Any, ...] = row) -> Any:
                        return r[i] if i < len(r) else None

                    sq = first_str.upper() if _SQUARE_RE.match(first_str.upper()) else folder_sq
                    geofond_id = _clean_id_token(_cell(1))
                    name = fix_mojibake(_cell(2))
                    x_sjtsk = _to_float(_cell(3))
                    y_sjtsk = _to_float(_cell(4))
                    lon_raw = _to_float(_cell(11))
                    lat_raw = _to_float(_cell(12))

                    if not name and not geofond_id:
                        continue

                    # Ensure canonical negative S-JTSK if positive swapped slipped in
                    coord_flag = "ok"
                    if x_sjtsk is not None and y_sjtsk is not None:
                        if x_sjtsk > 0 and y_sjtsk > 0:
                            x_sjtsk, y_sjtsk = normalize_gfu_sjtsk(x_sjtsk, y_sjtsk)
                            coord_flag = "normalized_positive_sjtsk"
                        if not validate_bounds_cz(x_sjtsk, y_sjtsk):
                            coord_flag = "out_of_cz_bounds"
                        lon_calc, lat_calc = sjtsk_to_wgs84(x_sjtsk, y_sjtsk)
                        lon_wgs84 = lon_raw if lon_raw is not None else float(lon_calc)
                        lat_wgs84 = lat_raw if lat_raw is not None else float(lat_calc)
                    elif lon_raw is not None and lat_raw is not None:
                        x_calc, y_calc = wgs84_to_sjtsk(lon_raw, lat_raw)
                        x_sjtsk, y_sjtsk = float(x_calc), float(y_calc)
                        lon_wgs84, lat_wgs84 = lon_raw, lat_raw
                        coord_flag = "derived_from_wgs84"
                    else:
                        lon_wgs84, lat_wgs84 = lon_raw, lat_raw
                        coord_flag = "missing_coords"

                    stg_rows.append(
                        {
                            "source_system": "STG",
                            "source_file": path.name,
                            "square_code": sq,
                            "geofond_id": geofond_id,
                            "borehole_name": name,
                            "borehole_name_norm": normalize_borehole_name(name),
                            "x_sjtsk": x_sjtsk,
                            "y_sjtsk": y_sjtsk,
                            "lon_wgs84": lon_wgs84,
                            "lat_wgs84": lat_wgs84,
                            "max_depth_m": _to_float(_cell(5)),
                            "locality": fix_mojibake(_cell(13)) or None,
                            "grad_c_per_km": _to_float(_cell(14)),
                            "heat_flow_mw_m2": _to_float(_cell(20)),
                            "coord_quality_flag": coord_flag,
                            "notes": fix_mojibake(_cell(21)) or None,
                        }
                    )

            # --- Sheet: GFU ---
            if "GFU" in wb.sheetnames:
                ws = wb["GFU"]
                for row in ws.iter_rows(values_only=True):
                    if not row or all(c is None or str(c).strip() == "" for c in row):
                        continue
                    first_str = fix_mojibake(row[0] if len(row) > 0 else "")
                    if first_str.lower() == "polygon":
                        continue
                    sq = first_str.upper() if _SQUARE_RE.match(first_str.upper()) else folder_sq
                    name = fix_mojibake(row[1] if len(row) > 1 else "")
                    c_a = _to_float(row[2] if len(row) > 2 else None)
                    c_b = _to_float(row[3] if len(row) > 3 else None)
                    if not name or c_a is None or c_b is None:
                        continue
                    x_sjtsk, y_sjtsk = normalize_gfu_sjtsk(c_a, c_b)
                    lon_calc, lat_calc = sjtsk_to_wgs84(x_sjtsk, y_sjtsk)
                    coord_flag = (
                        "ok" if validate_bounds_cz(x_sjtsk, y_sjtsk) else "out_of_cz_bounds"
                    )
                    gfu_rows.append(
                        {
                            "source_system": "GFU_SHEET",
                            "source_file": path.name,
                            "square_code": sq,
                            "borehole_name": name,
                            "borehole_name_norm": normalize_borehole_name(name),
                            "x_sjtsk": float(x_sjtsk),
                            "y_sjtsk": float(y_sjtsk),
                            "lon_wgs84": float(lon_calc),
                            "lat_wgs84": float(lat_calc),
                            "coord_quality_flag": coord_flag,
                        }
                    )

            # --- Sheet: MAJOR ---
            if "MAJOR" in wb.sheetnames:
                ws = wb["MAJOR"]
                for row in ws.iter_rows(values_only=True):
                    if not row or all(c is None or str(c).strip() == "" for c in row):
                        continue
                    first_str = fix_mojibake(row[0] if len(row) > 0 else "")
                    if first_str.lower() == "polygon":
                        continue
                    sq = first_str.upper() if _SQUARE_RE.match(first_str.upper()) else folder_sq
                    lon = _to_float(row[1] if len(row) > 1 else None)
                    lat = _to_float(row[2] if len(row) > 2 else None)
                    x_sjtsk = _to_float(row[3] if len(row) > 3 else None)
                    y_sjtsk = _to_float(row[4] if len(row) > 4 else None)
                    hf = _to_float(row[5] if len(row) > 5 else None)
                    if lon is None or lat is None or hf is None:
                        continue
                    if x_sjtsk is None or y_sjtsk is None:
                        x_calc, y_calc = wgs84_to_sjtsk(lon, lat)
                        x_sjtsk, y_sjtsk = float(x_calc), float(y_calc)
                    major_rows.append(
                        {
                            "square_code": sq,
                            "lon_wgs84": lon,
                            "lat_wgs84": lat,
                            "x_sjtsk": x_sjtsk,
                            "y_sjtsk": y_sjtsk,
                            "heat_flow_mw_m2": hf,
                            "in_czechia_buffer": validate_bounds_buffer(x_sjtsk, y_sjtsk),
                        }
                    )
        finally:
            wb.close()

    # Cross-square deduplication
    stg_df = pl.DataFrame(stg_rows, infer_schema_length=None) if stg_rows else pl.DataFrame()
    if stg_df.height > 0:
        stg_df = stg_df.with_columns(
            pl.col("x_sjtsk").round(1).alias("_rx"),
            pl.col("y_sjtsk").round(1).alias("_ry"),
        ).unique(
            subset=["geofond_id", "borehole_name_norm", "_rx", "_ry"],
            keep="first",
            maintain_order=True,
        ).drop(["_rx", "_ry"])

    gfu_df = pl.DataFrame(gfu_rows, infer_schema_length=None) if gfu_rows else pl.DataFrame()
    if gfu_df.height > 0:
        gfu_df = gfu_df.with_columns(
            pl.col("x_sjtsk").round(1).alias("_rx"),
            pl.col("y_sjtsk").round(1).alias("_ry"),
        ).unique(
            subset=["borehole_name_norm", "_rx", "_ry"],
            keep="first",
            maintain_order=True,
        ).drop(["_rx", "_ry"])

    major_df = pl.DataFrame(major_rows, infer_schema_length=None) if major_rows else pl.DataFrame()
    if major_df.height > 0:
        major_df = (
            major_df.with_columns(
                pl.col("lon_wgs84").round(5).alias("_rlon"),
                pl.col("lat_wgs84").round(5).alias("_rlat"),
                pl.col("heat_flow_mw_m2").round(2).alias("_rhf"),
            )
            .unique(
                subset=["_rlon", "_rlat", "_rhf"],
                keep="first",
                maintain_order=True,
            )
            .drop(["_rlon", "_rlat", "_rhf"])
            .with_row_index("idx")
            .with_columns(
                pl.format("MAJOR_{}", (pl.col("idx") + 1).cast(pl.Utf8)).alias("major_uid")
            )
            .drop("idx")
        )

    return stg_df, gfu_df, major_df


def _identify_id_and_name(val_a: Any, val_b: Any) -> tuple[str | None, str]:
    """Identify (geofond_id, borehole_name) regardless of column order."""
    id_a = _clean_id_token(val_a)
    id_b = _clean_id_token(val_b)
    str_a = fix_mojibake(val_a)
    str_b = fix_mojibake(val_b)

    if id_a is not None and id_b is None:
        return id_a, str_b
    if id_b is not None and id_a is None:
        return id_b, str_a
    if id_a is not None and id_b is not None:
        # Both purely numeric: Geofond/GDO IDs are typically 5-6 digits while borehole names are shorter
        if len(id_b) >= 5 and len(id_a) < len(id_b):
            return id_b, str_a or id_a
        if len(id_a) >= 5 and len(id_b) < len(id_a):
            return id_a, str_b or id_b
        return id_a, str_b or id_a
    return None, str_a or str_b


def _extract_paired_logs_from_grid(
    grid_vals: list[list[Any]],
    formula_grid: list[list[Any]] | None,
    source_file: str,
    square_code: str,
    source_system: str = "STG_LOG",
) -> list[dict[str, Any]]:
    """Extract side-by-side (depth_m, temp_c) logs from a 2D cell grid."""
    if not grid_vals:
        return []

    # Locate the header row containing 'teplota' or 'hloubka' within the first 6 rows
    header_row_idx: int | None = None
    for r_idx in range(min(6, len(grid_vals))):
        row_text = " ".join(fix_mojibake(v).lower() for v in grid_vals[r_idx] if v is not None)
        if "teplota" in row_text or "hloubka" in row_text:
            header_row_idx = r_idx
            break

    if header_row_idx is None or header_row_idx == 0:
        return []

    hdr_row = grid_vals[header_row_idx]
    meta_row = grid_vals[header_row_idx - 1]
    max_cols = len(hdr_row)

    # Pair adjacent columns (0,1), (2,3), ... where labels match depth/temp
    pairs: list[tuple[int, int, int]] = []  # (depth_col, temp_col, meta_col_start)
    col = 0
    while col + 1 < max_cols:
        lbl_a = fix_mojibake(hdr_row[col]).lower()
        lbl_b = fix_mojibake(hdr_row[col + 1]).lower()
        if ("teplota" in lbl_a and "hloubka" in lbl_b) or (
            "hloubka" in lbl_a and "teplota" in lbl_b
        ):
            if "hloubka" in lbl_a:
                pairs.append((col, col + 1, col))
            else:
                pairs.append((col + 1, col, col))
            col += 2
        else:
            col += 1

    records: list[dict[str, Any]] = []
    data_start = header_row_idx + 1

    # Mutable copy for on-the-fly formula evaluation if needed
    eval_grid = [list(r) for r in grid_vals] if formula_grid is not None else grid_vals

    for pair_idx, (d_col, t_col, m_col) in enumerate(pairs):
        meta_a = meta_row[m_col] if m_col < len(meta_row) else None
        meta_b = meta_row[m_col + 1] if m_col + 1 < len(meta_row) else None
        geofond_id, borehole_name = _identify_id_and_name(meta_a, meta_b)
        if not borehole_name and not geofond_id:
            continue

        log_uid = f"{square_code}_{source_file}_p{pair_idx}_{geofond_id or normalize_borehole_name(borehole_name)}"

        for r_idx in range(data_start, len(eval_grid)):
            row = eval_grid[r_idx]
            if d_col >= len(row) and t_col >= len(row):
                continue

            raw_d = row[d_col] if d_col < len(row) else None
            raw_t = row[t_col] if t_col < len(row) else None

            is_formula = False
            if formula_grid is not None and r_idx < len(formula_grid):
                frow = formula_grid[r_idx]
                f_d = frow[d_col] if d_col < len(frow) else None
                f_t = frow[t_col] if t_col < len(frow) else None
                if isinstance(f_d, str) and f_d.startswith("="):
                    is_formula = True
                    if raw_d is None:
                        calc_d = _eval_simple_formula(f_d, eval_grid)
                        if calc_d is not None:
                            raw_d = calc_d
                            eval_grid[r_idx][d_col] = calc_d
                if isinstance(f_t, str) and f_t.startswith("="):
                    is_formula = True
                    if raw_t is None:
                        calc_t = _eval_simple_formula(f_t, eval_grid)
                        if calc_t is not None:
                            raw_t = calc_t
                            eval_grid[r_idx][t_col] = calc_t

            depth_m = _to_float(raw_d)
            temp_c = _to_float(raw_t)
            if depth_m is None or temp_c is None:
                continue

            records.append(
                {
                    "log_uid": log_uid,
                    "square_code": square_code,
                    "geofond_id": geofond_id,
                    "borehole_name": borehole_name,
                    "borehole_name_norm": normalize_borehole_name(borehole_name),
                    "source_system": source_system,
                    "source_file": source_file,
                    "measurement_date": None,
                    "measurement_year": None,
                    "log_order": 1,
                    "depth_m": depth_m,
                    "temp_c": temp_c,
                    "is_interpolated_formula": is_formula,
                }
            )

    return records


def parse_stg_log_workbook(path: Path, square_code: str) -> list[dict[str, Any]]:
    """Parse a single *_STG.xlsx (either ZIP XLSX or disguised OLE2 XLS)."""
    sig = detect_file_signature(path)
    records: list[dict[str, Any]] = []

    if sig == "xlsx_zip":
        wb_val = openpyxl.load_workbook(path, read_only=True, data_only=True)
        # Load formulas only if we detect any formula in the top rows
        has_formulas = False
        wb_f = openpyxl.load_workbook(path, read_only=True, data_only=False)
        try:
            for sname in wb_val.sheetnames:
                ws_v = wb_val[sname]
                grid_v = [list(r) for r in ws_v.iter_rows(values_only=True)]
                if not grid_v:
                    continue
                ws_f = wb_f[sname]
                # Check if formulas exist in the first 20 rows
                grid_f: list[list[Any]] | None = None
                for i, r in enumerate(ws_f.iter_rows(values_only=True)):
                    if any(isinstance(v, str) and v.startswith("=") for v in r):
                        has_formulas = True
                        break
                    if i >= 20:
                        break
                if has_formulas:
                    grid_f = [list(r) for r in wb_f[sname].iter_rows(values_only=True)]
                records.extend(
                    _extract_paired_logs_from_grid(
                        grid_v,
                        grid_f,
                        source_file=path.name,
                        square_code=square_code,
                    )
                )
        finally:
            wb_val.close()
            wb_f.close()
    elif sig == "ole2":
        wb = _open_xlrd_safe(path)
        for sname in wb.sheet_names():
            sh = wb.sheet_by_name(sname)
            if sh.nrows < 3 or sh.ncols < 2:
                continue
            grid = [sh.row_values(r) for r in range(sh.nrows)]
            records.extend(
                _extract_paired_logs_from_grid(
                    grid,
                    None,
                    source_file=path.name,
                    square_code=square_code,
                )
            )
    else:
        raise ValueError(f"Unsupported file signature {sig!r} for STG log file: {path}")

    return records


def read_all_stg_logs(squares_root: Path) -> pl.DataFrame:
    """Read all *_STG.xlsx files across all square directories."""
    all_records: list[dict[str, Any]] = []
    for path in sorted(squares_root.glob("*/*_STG.xlsx")):
        square_code = path.parent.name.upper()
        all_records.extend(parse_stg_log_workbook(path, square_code=square_code))
    return pl.DataFrame(all_records, infer_schema_length=None) if all_records else pl.DataFrame()


_STRAT_SUBHEADER_WORDS = (
    "svrchní",
    "spodní",
    "střední",
    "permokarbon",
    "křída",
    "ordovik",
    "kvartér",
    "neogén",
    "terciér",
    "karbon",
    "proterozoik",
)


def read_vodivost_files(squares_root: Path) -> pl.DataFrame:
    """Parse all Vodivost_*.xlsx thermal conductivity files."""
    records: list[dict[str, Any]] = []
    for path in sorted(squares_root.rglob("Vodivost_*.xlsx")):
        # Derive square from directory hierarchy (A1/Vodivost/Vodivost_A1.xlsx or A2/Vodivost_A2.xlsx)
        rel_parts = path.relative_to(squares_root).parts
        square_code = rel_parts[0].upper() if rel_parts else "UNK"
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sname in wb.sheetnames:
                ws = wb[sname]
                current_bh: str | None = None
                has_d_w_header = False
                sample_idx = 0
                for row in ws.iter_rows(values_only=True):
                    if not row or all(c is None or str(c).strip() == "" for c in row):
                        continue
                    c0 = row[0]
                    c1 = row[1] if len(row) > 1 else None
                    c2 = row[2] if len(row) > 2 else None
                    c3 = row[3] if len(row) > 3 else None

                    d_val = _to_float(c0)
                    c1_str = fix_mojibake(c1).lower()
                    if d_val is None:
                        if c1_str in ("d", "w", "k") or "porovitost" in fix_mojibake(c3).lower():
                            has_d_w_header = True
                            continue
                        header_txt = fix_mojibake(c0)
                        if header_txt and not any(
                            w in header_txt.lower() for w in _STRAT_SUBHEADER_WORDS
                        ):
                            current_bh = header_txt
                            has_d_w_header = False
                        continue

                    if current_bh is None:
                        continue

                    k_a = _to_float(c1)
                    k_b = _to_float(c2)
                    por = _to_float(c3)
                    # Choose wet conductivity when explicitly present and >0, else dry/first column
                    k_val: float | None = None
                    aniso_flag = "lab_unspecified"
                    if has_d_w_header and k_b is not None and k_b > 0:
                        k_val = k_b
                        aniso_flag = "wet"
                    elif k_a is not None and k_a > 0:
                        k_val = k_a
                        aniso_flag = "dry_or_single"
                    elif k_b is not None and k_b > 0:
                        k_val = k_b
                        aniso_flag = "secondary"

                    if k_val is None:
                        continue

                    porosity_frac = (por / 100.0) if (por is not None and por > 1.0) else por
                    desc_parts = [
                        fix_mojibake(x)
                        for x in row[4:]
                        if x is not None and fix_mojibake(x) != ""
                    ]
                    sample_idx += 1
                    records.append(
                        {
                            "sample_uid": f"VOD_{square_code}_{path.stem}_{sample_idx}",
                            "square_code": square_code,
                            "borehole_label": current_bh,
                            "borehole_name_norm": normalize_borehole_name(current_bh),
                            "source_system": "VODIVOST",
                            "source_file": path.name,
                            "depth_m": d_val,
                            "k_w_mk": k_val,
                            "k_aniso_flag": aniso_flag,
                            "density_kg_m3": None,
                            "porosity_frac": porosity_frac,
                            "rock_description": "; ".join(desc_parts) if desc_parts else None,
                        }
                    )
        finally:
            wb.close()

    return pl.DataFrame(records, infer_schema_length=None) if records else pl.DataFrame()


def read_special_xls_files(squares_root: Path) -> pl.DataFrame:
    """Parse standalone legacy .xls temperature log files (Pribram, Broumov-1, VS-1, NP-474)."""
    records: list[dict[str, Any]] = []
    for path in sorted(squares_root.rglob("*.xls")):
        if detect_file_signature(path) != "ole2":
            continue
        rel_parts = path.relative_to(squares_root).parts
        square_code = rel_parts[0].upper() if rel_parts else "UNK"
        wb = _open_xlrd_safe(path)
        sh = wb.sheet_by_index(0)
        fname = path.name.lower()

        if "pribram" in fname:
            # Columns are grouped in triples: (H š.XX, T š.XX, blank)
            hdr = [fix_mojibake(sh.cell_value(0, c)) for c in range(sh.ncols)]
            c = 0
            while c + 1 < sh.ncols:
                h_lbl = hdr[c]
                t_lbl = hdr[c + 1]
                if h_lbl.upper().startswith("H") and t_lbl.upper().startswith("T"):
                    shaft_name = "Pribram " + re.sub(r"^[HT]\s*", "", h_lbl).strip()
                    log_uid = f"XLS_{square_code}_{path.stem}_{normalize_borehole_name(shaft_name)}"
                    for r in range(1, sh.nrows):
                        d_val = _to_float(sh.cell_value(r, c))
                        t_val = _to_float(sh.cell_value(r, c + 1))
                        if d_val is not None and t_val is not None:
                            records.append(
                                {
                                    "log_uid": log_uid,
                                    "square_code": square_code,
                                    "geofond_id": None,
                                    "borehole_name": shaft_name,
                                    "borehole_name_norm": normalize_borehole_name(shaft_name),
                                    "source_system": "CGS_XLS",
                                    "source_file": path.name,
                                    "measurement_date": None,
                                    "measurement_year": None,
                                    "log_order": 1,
                                    "depth_m": d_val,
                                    "temp_c": t_val,
                                    "is_interpolated_formula": False,
                                }
                            )
                    c += 3
                else:
                    c += 1

        elif "broumov" in fname:
            gdo_match = re.search(r"(\d+)", str(sh.cell_value(0, 0)))
            geofond_id = gdo_match.group(1) if gdo_match else None
            bh_name = fix_mojibake(sh.cell_value(0, 1)) or "Broumov-1"
            log_uid = f"XLS_{square_code}_{path.stem}_{geofond_id or 'Broumov1'}"
            for r in range(1, sh.nrows):
                d_val = _to_float(sh.cell_value(r, 0))
                t_val = _to_float(sh.cell_value(r, 1))
                if d_val is not None and t_val is not None:
                    records.append(
                        {
                            "log_uid": log_uid,
                            "square_code": square_code,
                            "geofond_id": geofond_id,
                            "borehole_name": bh_name,
                            "borehole_name_norm": normalize_borehole_name(bh_name),
                            "source_system": "CGS_XLS",
                            "source_file": path.name,
                            "measurement_date": None,
                            "measurement_year": None,
                            "log_order": 1,
                            "depth_m": d_val,
                            "temp_c": t_val,
                            "is_interpolated_formula": False,
                        }
                    )

        elif "vs-1" in fname:
            bh_name = fix_mojibake(sh.cell_value(0, 0)) or "VS-1"
            log_uid = f"XLS_{square_code}_{path.stem}_VS1"
            for r in range(1, sh.nrows):
                d_val = _to_float(sh.cell_value(r, 0))
                t_val = _to_float(sh.cell_value(r, 1))
                if d_val is not None and t_val is not None:
                    records.append(
                        {
                            "log_uid": log_uid,
                            "square_code": square_code,
                            "geofond_id": None,
                            "borehole_name": bh_name,
                            "borehole_name_norm": normalize_borehole_name(bh_name),
                            "source_system": "GFU_XLS",
                            "source_file": path.name,
                            "measurement_date": None,
                            "measurement_year": None,
                            "log_order": 1,
                            "depth_m": d_val,
                            "temp_c": t_val,
                            "is_interpolated_formula": False,
                        }
                    )

        elif "np_474" in fname:
            geofond_id = _clean_id_token(sh.cell_value(0, 0))
            bh_name = fix_mojibake(sh.cell_value(0, 1)) or "NP-474"
            log_uid = f"XLS_{square_code}_{path.stem}_{geofond_id or 'NP474'}"
            for r in range(2, sh.nrows):
                d_val = _to_float(sh.cell_value(r, 0))
                t_val = _to_float(sh.cell_value(r, 1))
                if d_val is not None and t_val is not None:
                    records.append(
                        {
                            "log_uid": log_uid,
                            "square_code": square_code,
                            "geofond_id": geofond_id,
                            "borehole_name": bh_name,
                            "borehole_name_norm": normalize_borehole_name(bh_name),
                            "source_system": "CGS_XLS",
                            "source_file": path.name,
                            "measurement_date": None,
                            "measurement_year": None,
                            "log_order": 1,
                            "depth_m": d_val,
                            "temp_c": t_val,
                            "is_interpolated_formula": False,
                        }
                    )

    return pl.DataFrame(records, infer_schema_length=None) if records else pl.DataFrame()
