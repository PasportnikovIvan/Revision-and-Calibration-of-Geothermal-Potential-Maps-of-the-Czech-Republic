"""Parsers for GFU *.DAT borehole logs/conductivity files and CSV-style *_STG.dat."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import polars as pl

from geotherm.etl.crs import (
    decode_czech_bytes,
    fix_mojibake,
    normalize_borehole_name,
    parse_dd_mmm,
    wgs84_to_sjtsk,
)
from geotherm.etl.excel import _extract_paired_logs_from_grid

_DATE_TRIPLE_RE = re.compile(r"^\s*(\d{1,2})\s+(\d{1,2})\s+(\d{4})\s*$")
_TEXT_DATE_RE = re.compile(
    r"(?:Opakovane\s+mereni|Mereni)\s+(\d{1,2})\.(\d{1,2})\.(\d{4})", re.IGNORECASE
)
_METHOD_RE = re.compile(r'^"?\s*(gfu|tch|gpo)\s*"?$', re.IGNORECASE)
_ELEV_MNM_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*m\.?\s*n\.?\s*m", re.IGNORECASE)
_NAME_FROM_FILE_RE = re.compile(r"^([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)")


def _strip_quotes(s: str) -> str:
    return fix_mojibake(s).strip().strip('"').strip()


def _parse_date_str(day: int, month: int, year: int) -> str:
    d = max(1, day) if day > 0 else 1
    m = max(1, month) if month > 0 else 1
    return f"{year:04d}-{m:02d}-{d:02d}"


def _extract_name_from_filename(path: Path) -> str:
    m = _NAME_FROM_FILE_RE.match(path.stem)
    return m.group(1) if m else path.stem


def parse_gfu_dat_file(
    path: Path, square_code: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a single GFU .DAT file into (borehole_meta, temp_log_rows, conductivity_rows)."""
    raw_text = decode_czech_bytes(path.read_bytes())
    lines = raw_text.splitlines()
    # Trim leading blank lines
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1

    bh_name = _extract_name_from_filename(path)
    locality: str | None = None
    lon_wgs84: float | None = None
    lat_wgs84: float | None = None
    x_sjtsk: float | None = None
    y_sjtsk: float | None = None
    elevation_m: float | None = None

    # Inspect header lines prior to the first date/method line
    header_end = idx
    for j in range(idx, min(idx + 10, len(lines))):
        ln = lines[j].strip()
        if _DATE_TRIPLE_RE.match(ln) or _METHOD_RE.match(ln):
            header_end = j
            break
    else:
        header_end = min(idx + 5, len(lines))

    header_lines = [_strip_quotes(lines[j]) for j in range(idx, header_end)]
    file_bh_name = _extract_name_from_filename(path)
    if header_lines:
        first = header_lines[0]
        # Check if format is "Locality BoreholeName" (e.g., "Zlaty Kopec ZC-13")
        if len(header_lines) >= 2 and "list" in header_lines[1].lower() and "mapy" in header_lines[1].lower():
            locality = first
            bh_name = file_bh_name
        elif not re.search(r"\d", first) and len(header_lines) >= 2 and re.match(r"^\d{2}\s+\d", header_lines[1]):
            # Line 0 is locality only (e.g., ZC-6 Zlaty kopec.DAT omits borehole code on line 0)
            locality = first
            bh_name = file_bh_name
        else:
            bh_name = first or file_bh_name
            if len(header_lines) >= 2 and header_lines[1]:
                locality = header_lines[1]

    for hl in header_lines:
        if lon_wgs84 is None and re.match(r"^\d{2}\s+\d+(?:[.,]\d+)?\s+\d{2}\s+\d+(?:[.,]\d+)?", hl):
            try:
                lon_wgs84, lat_wgs84 = parse_dd_mmm(hl)
                x_calc, y_calc = wgs84_to_sjtsk(lon_wgs84, lat_wgs84)
                x_sjtsk, y_sjtsk = float(x_calc), float(y_calc)
            except ValueError:
                pass
            continue
        m_elev = _ELEV_MNM_RE.match(hl)
        if m_elev and elevation_m is None:
            elevation_m = float(m_elev.group(1).replace(",", "."))
            continue

    # Standard header line index 3 is elevation_m when line 2 had DD MM.M
    if elevation_m is None and len(header_lines) >= 4:
        try:
            cand = float(header_lines[3].replace(",", "."))
            if 50.0 <= cand <= 1700.0:
                elevation_m = cand
        except ValueError:
            pass

    bh_norm = normalize_borehole_name(bh_name)
    borehole_meta: dict[str, Any] = {
        "source_system": "GFU_DAT",
        "source_file": path.name,
        "square_code": square_code,
        "borehole_name": bh_name,
        "borehole_name_norm": bh_norm,
        "locality": locality,
        "x_sjtsk": x_sjtsk,
        "y_sjtsk": y_sjtsk,
        "lon_wgs84": lon_wgs84,
        "lat_wgs84": lat_wgs84,
        "elevation_m": elevation_m,
    }

    temp_rows: list[dict[str, Any]] = []
    cond_rows: list[dict[str, Any]] = []

    log_order = 0
    current_date: str | None = None
    current_year: int | None = None
    in_cond_block = False
    expecting_temp_count = False
    current_strat: str | None = None
    sample_idx = 0

    i = header_end
    while i < len(lines):
        raw_ln = lines[i]
        ln = raw_ln.strip()
        i += 1
        if not ln:
            continue

        # Date triple (D M Y) followed by optional method line
        m_dt = _DATE_TRIPLE_RE.match(ln)
        if m_dt:
            d, m, y = (int(g) for g in m_dt.groups())
            current_date = _parse_date_str(d, m, y)
            current_year = y
            log_order += 1
            in_cond_block = False
            expecting_temp_count = True
            # Skip optional method & count lines immediately following date
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt:
                    i += 1
                    continue
                if _METHOD_RE.match(nxt):
                    i += 1
                    expecting_temp_count = False
                    # Also check if next line is purely an integer point count or count+note
                    if i < len(lines):
                        nxt2 = lines[i].strip()
                        if re.fullmatch(r"\d+", nxt2) or (
                            re.match(r"^\d+\s+\"vypoctena\"", nxt2, re.IGNORECASE)
                        ):
                            i += 1
                    break
                break
            continue

        m_txt_dt = _TEXT_DATE_RE.search(ln)
        if m_txt_dt:
            d, m, y = (int(g) for g in m_txt_dt.groups())
            current_date = _parse_date_str(d, m, y)
            current_year = y
            log_order += 1
            in_cond_block = False
            expecting_temp_count = True
            continue

        if "nezname mereni" in ln.lower():
            current_date = None
            current_year = None
            log_order += 1
            in_cond_block = False
            expecting_temp_count = True
            continue

        if _METHOD_RE.match(ln):
            if log_order == 0:
                log_order = 1
            in_cond_block = False
            expecting_temp_count = False
            if i < len(lines) and re.fullmatch(r"\d+", lines[i].strip()):
                i += 1
            continue

        # Explicit conductivity block header (e.g. "9 d w porovitost(%)" or "10 w" or "12 dry")
        if re.match(r"^\d+\s+(?:d|w|dry)\b", ln, re.IGNORECASE):
            in_cond_block = True
            expecting_temp_count = False
            continue

        # Standalone integer N: either temperature point count or start of conductivity block
        if re.fullmatch(r"\d+", ln):
            if int(ln) > 0 and not expecting_temp_count and len(temp_rows) > 0:
                # Peek at next non-empty line to verify conductivity range (<= 12 W/(m*K))
                peek_idx = i
                while peek_idx < len(lines) and not lines[peek_idx].strip():
                    peek_idx += 1
                if peek_idx < len(lines):
                    m_pk = re.match(
                        r"^\s*\d+(?:[.,]\d+)?\s+(\d+(?:[.,]\d+)?)", lines[peek_idx].strip()
                    )
                    if m_pk and float(m_pk.group(1).replace(",", ".")) <= 12.0:
                        in_cond_block = True
            expecting_temp_count = False
            continue

        # Try parsing numeric fields on the line
        # Conductivity line with >=3 numeric columns (depth k1 k2 [porosity]) + optional rock desc
        m_cond = re.match(
            r"^\s*(\d+(?:[.,]\d+)?)\s+(\d+(?:[.,]\d+)?)\s+(\d+(?:[.,]\d+)?)"
            r"(?:\s+(\d+(?:[.,]\d+)?))?(.*)$",
            ln,
        )
        # Guard: rock conductivity is < 12 W/(m*K); rows like "1340 47.3 0 0" in B-1 are temperature!
        if m_cond:
            d_val = float(m_cond.group(1).replace(",", "."))
            v1 = float(m_cond.group(2).replace(",", "."))
            v2 = float(m_cond.group(3).replace(",", "."))
            v3 = float(m_cond.group(4).replace(",", ".")) if m_cond.group(4) else None
            tail_txt = _strip_quotes(m_cond.group(5))
            is_b1_note = abs(v2 - d_val) < 1e-6 and v2 > 50.0 and v1 > 5.0
            is_plausible_k = (0.0 < v1 <= 12.0) or (v1 == 0.0 and 0.0 < v2 <= 12.0)
            if not is_b1_note and is_plausible_k and (
                in_cond_block or (v3 is not None and v1 <= 12.0) or (v1 < 12.0 and tail_txt)
            ):
                in_cond_block = True
                expecting_temp_count = False
                # Select primary conductivity: prefer wet v2 if >0, else dry v1
                if v2 > 0:
                    k_val = v2
                    aniso_flag = "wet_or_secondary"
                elif v1 > 0:
                    k_val = v1
                    aniso_flag = "dry_or_primary"
                else:
                    k_val = None
                    aniso_flag = "unknown"

                if k_val is not None:
                    por = (v3 / 100.0) if (v3 is not None and v3 > 1.0) else v3
                    desc = (
                        f"{current_strat}: {tail_txt}".strip(": ")
                        if current_strat and tail_txt
                        else (tail_txt or current_strat)
                    )
                    sample_idx += 1
                    cond_rows.append(
                        {
                            "sample_uid": f"DATC_{square_code}_{path.stem}_{sample_idx}",
                            "square_code": square_code,
                            "borehole_label": bh_name,
                            "borehole_name_norm": bh_norm,
                            "source_system": "GFU_DAT",
                            "source_file": path.name,
                            "depth_m": d_val,
                            "k_w_mk": k_val,
                            "k_aniso_flag": aniso_flag,
                            "density_kg_m3": None,
                            "porosity_frac": por,
                            "rock_description": desc,
                        }
                    )
                continue

        # 2-column conductivity line when already inside conductivity block (e.g. ZC-11, B-1)
        if in_cond_block:
            m_cond2 = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s+(\d+(?:[.,]\d+)?)\s*(.*)$", ln)
            if m_cond2:
                d_val = float(m_cond2.group(1).replace(",", "."))
                k_val = float(m_cond2.group(2).replace(",", "."))
                tail_txt = _strip_quotes(m_cond2.group(3))
                if 0.0 < k_val <= 12.0:
                    desc = (
                        f"{current_strat}: {tail_txt}".strip(": ")
                        if current_strat and tail_txt
                        else (tail_txt or current_strat)
                    )
                    sample_idx += 1
                    cond_rows.append(
                        {
                            "sample_uid": f"DATC_{square_code}_{path.stem}_{sample_idx}",
                            "square_code": square_code,
                            "borehole_label": bh_name,
                            "borehole_name_norm": bh_norm,
                            "source_system": "GFU_DAT",
                            "source_file": path.name,
                            "depth_m": d_val,
                            "k_w_mk": k_val,
                            "k_aniso_flag": "dry_or_primary",
                            "density_kg_m3": None,
                            "porosity_frac": None,
                            "rock_description": desc,
                        }
                    )
                    continue

        # Temperature measurement line: depth_m temp_c [optional text]
        m_temp = re.match(
            r"^\s*(\d+(?:[.,]\d*)?)\s+([+-]?\d+(?:[.,]\d*)?)(?:\s+.*)?$",
            ln,
        )
        if m_temp and not in_cond_block:
            if log_order == 0:
                log_order = 1
            expecting_temp_count = False
            d_val = float(m_temp.group(1).replace(",", "."))
            t_val = float(m_temp.group(2).replace(",", "."))
            log_uid = f"DAT_{square_code}_{bh_norm}_{log_order}"
            temp_rows.append(
                {
                    "log_uid": log_uid,
                    "square_code": square_code,
                    "geofond_id": None,
                    "borehole_name": bh_name,
                    "borehole_name_norm": bh_norm,
                    "source_system": "GFU_DAT",
                    "source_file": path.name,
                    "measurement_date": current_date,
                    "measurement_year": current_year,
                    "log_order": log_order,
                    "depth_m": d_val,
                    "temp_c": t_val,
                    "is_interpolated_formula": False,
                }
            )
            continue

        # Stratigraphy subheader inside conductivity block (e.g. "svrchní křída")
        if in_cond_block and re.search(r"[A-Za-z]", ln):
            current_strat = _strip_quotes(ln)

    return borehole_meta, temp_rows, cond_rows


def parse_stg_csv_dat(path: Path, square_code: str) -> list[dict[str, Any]]:
    """Parse CSV-formatted STG log file such as B3_STG.dat."""
    text = decode_czech_bytes(path.read_bytes())
    rows = list(csv.reader(text.splitlines()))
    return _extract_paired_logs_from_grid(
        rows,
        None,
        source_file=path.name,
        square_code=square_code,
        source_system="STG_DAT",
    )


def read_all_dat_files(
    squares_root: Path,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Read all *.DAT / *.dat files under squares_root.

    Returns (dat_boreholes_df, dat_temp_logs_df, dat_conductivity_df).
    """
    bh_metas: list[dict[str, Any]] = []
    temp_rows: list[dict[str, Any]] = []
    cond_rows: list[dict[str, Any]] = []

    dat_paths = sorted(
        p for p in squares_root.rglob("*") if p.is_file() and p.suffix.lower() == ".dat"
    )

    for path in dat_paths:
        rel_parts = path.relative_to(squares_root).parts
        square_code = rel_parts[0].upper() if rel_parts else "UNK"
        if path.name.lower().endswith("_stg.dat"):
            temp_rows.extend(parse_stg_csv_dat(path, square_code=square_code))
        else:
            meta, t_rows, c_rows = parse_gfu_dat_file(path, square_code=square_code)
            bh_metas.append(meta)
            temp_rows.extend(t_rows)
            cond_rows.extend(c_rows)

    return (
        pl.DataFrame(bh_metas, infer_schema_length=None) if bh_metas else pl.DataFrame(),
        pl.DataFrame(temp_rows, infer_schema_length=None) if temp_rows else pl.DataFrame(),
        pl.DataFrame(cond_rows, infer_schema_length=None) if cond_rows else pl.DataFrame(),
    )
