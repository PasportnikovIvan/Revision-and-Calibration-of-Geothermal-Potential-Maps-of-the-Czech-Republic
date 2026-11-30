"""Parsers for GDO/CGS lithological profiles (*.htm in windows-1250 and ZC_2_geo.docx)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import polars as pl
from bs4 import BeautifulSoup
from docx import Document

from geotherm.etl.crs import (
    fix_mojibake,
    normalize_borehole_name,
    normalize_gfu_sjtsk,
    sjtsk_to_wgs84,
    validate_bounds_cz,
)

_TITLE_RE = re.compile(r"^(.+?)\s*\[\s*(.+?)\s*\]\s*$")
_INTERVAL_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*$")
_FLOAT_RE = re.compile(r"([+-]?\d+(?:[.,]\d+)?)")


def _clean_text(s: str | None) -> str:
    if not s:
        return ""
    return fix_mojibake(s.replace("\xa0", " "))


def _extract_first_float(s: str) -> float | None:
    m = _FLOAT_RE.search(s.replace(",", "."))
    return float(m.group(1)) if m else None


def parse_gdo_htm_file(
    path: Path, is_gfu_subdir: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse a single ČGS/GDO HTML borehole profile (windows-1250).

    Returns (borehole_metadata_dict, lithology_interval_dicts).
    """
    html = path.read_bytes().decode("windows-1250", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    gdo_key: str | None = None
    borehole_name = ""
    locality: str | None = None
    x_raw: float | None = None
    y_raw: float | None = None
    elevation_m: float | None = None
    max_depth_m: float | None = None
    purpose_cz: str | None = None
    inclination_str: str | None = None
    is_vertical: bool | None = None

    # Extract borehole title from arbluebld font tag or table rows
    title_el = soup.find("font", class_="arbluebld")
    if title_el:
        t_txt = _clean_text(title_el.get_text(" ", strip=True))
        m_title = _TITLE_RE.match(t_txt)
        if m_title:
            borehole_name = m_title.group(1).strip()
            locality = m_title.group(2).strip()
        else:
            borehole_name = t_txt

    # Scan all table rows for key-value metadata and lithological intervals
    intervals: list[dict[str, Any]] = []
    current_strat: str | None = None
    in_litho_section = False
    interval_idx = 0

    for tr in soup.find_all("tr"):
        cells = [_clean_text(td.get_text(" ", strip=True)) for td in tr.find_all("td")]
        if not cells or all(c == "" for c in cells):
            continue
        joined = " ".join(c for c in cells if c)

        # Fallback title extraction from header row if arbluebld was absent
        if not borehole_name and "[" in joined and "]" in joined and "hloubka" not in joined.lower():
            if "zaměřeno" not in joined.lower() and "svislý" not in joined.lower() and "balt" not in joined.lower():
                m_t = _TITLE_RE.match(joined)
                if m_t:
                    borehole_name = m_t.group(1).strip()
                    locality = m_t.group(2).strip()

        if "stratigrafie" in joined.lower() and len(cells) >= 2:
            in_litho_section = True
            continue
        if "hloubkový interval" in joined.lower() or "[ m ]" in joined.lower():
            in_litho_section = True
            continue
        if "hladina podzemní vody" in joined.lower() or "provedené zkoušky" in joined.lower():
            in_litho_section = False
            continue

        # Key metadata extraction
        if "klíč báze gdo" in joined.lower():
            for ci, c in enumerate(cells):
                if "klíč báze gdo" in c.lower():
                    for nxt in cells[ci + 1 :]:
                        if nxt and nxt != ":":
                            m_id = re.search(r"(\d+)", nxt)
                            if m_id:
                                gdo_key = m_id.group(1)
                            break
            continue

        if "souřadnice" in joined.lower():
            m_xy = re.search(
                r"Souřadnice\s*-\s*X\s*:\s*([0-9.,]+).*?Y\s*:\s*([0-9.,]+)",
                joined,
                re.IGNORECASE,
            )
            if m_xy:
                x_raw = float(m_xy.group(1).replace(",", "."))
                y_raw = float(m_xy.group(2).replace(",", "."))
            continue

        if "nadmořská výška" in joined.lower():
            for ci, c in enumerate(cells):
                if "nadmořská výška" in c.lower():
                    for nxt in cells[ci + 1 :]:
                        if nxt and nxt != ":":
                            elevation_m = _extract_first_float(nxt)
                            break
                    break

        if "hloubka / délka" in joined.lower():
            for ci, c in enumerate(cells):
                if "hloubka / délka" in c.lower():
                    for nxt in cells[ci + 1 :]:
                        if nxt and nxt != ":":
                            val = _extract_first_float(nxt)
                            if val is not None:
                                max_depth_m = val
                            break
                    break
            m_inc = re.search(r"\[\s*(vrt[^]]+)\s*\]", joined, re.IGNORECASE)
            if m_inc:
                inclination_str = m_inc.group(1).strip()
                inc_low = inclination_str.lower()
                if "svisl" in inc_low:
                    is_vertical = True
                elif any(w in inc_low for w in ("šikm", "sklon", "úklon", "vodorov")):
                    is_vertical = False
            continue

        if "účel objektu" in joined.lower():
            for ci, c in enumerate(cells):
                if "účel objektu" in c.lower():
                    vals = [x for x in cells[ci + 1 :] if x and x != ":"]
                    if vals:
                        purpose_cz = vals[0]
                    break
            continue

        # Parse lithology stratigraphy & interval rows
        if in_litho_section or _INTERVAL_RE.match(cells[0]):
            m_iv = _INTERVAL_RE.match(cells[0])
            if m_iv:
                d_from = float(m_iv.group(1).replace(",", "."))
                d_to = float(m_iv.group(2).replace(",", "."))
                desc_parts = [c for c in cells[1:] if c and c != ":"]
                rock_desc = "; ".join(desc_parts) if desc_parts else None
                interval_idx += 1
                intervals.append(
                    {
                        "interval_uid": f"LITH_{gdo_key or path.stem}_{interval_idx}",
                        "gdo_key": gdo_key,
                        "source_file": path.name,
                        "depth_from_m": d_from,
                        "depth_to_m": d_to,
                        "stratigraphy": current_strat,
                        "rock_description": rock_desc,
                    }
                )
            elif len(cells) >= 3 and not cells[0] and cells[2]:
                # Stratigraphy header row (first two cells empty, third cell holds stratigraphy)
                current_strat = cells[2]

    # Normalize positive swapped gd3v coordinates (+X Northing, +Y Easting) -> EPSG:5514
    x_sjtsk: float | None = None
    y_sjtsk: float | None = None
    lon_wgs84: float | None = None
    lat_wgs84: float | None = None
    coord_flag = "missing_coords"
    if x_raw is not None and y_raw is not None:
        x_sjtsk, y_sjtsk = normalize_gfu_sjtsk(x_raw, y_raw)
        lon_calc, lat_calc = sjtsk_to_wgs84(x_sjtsk, y_sjtsk)
        lon_wgs84, lat_wgs84 = float(lon_calc), float(lat_calc)
        coord_flag = "ok" if validate_bounds_cz(x_sjtsk, y_sjtsk) else "out_of_cz_bounds"

    if gdo_key is None:
        m_fn = re.search(r"0*(\d+)", path.stem)
        if m_fn:
            gdo_key = m_fn.group(1)

    is_hydro = bool(purpose_cz and "hydrogeolog" in purpose_cz.lower())
    source_sys = "GFU_HTM" if is_gfu_subdir else "CGS_HTM"

    meta = {
        "source_system": source_sys,
        "source_file": path.name,
        "gdo_key": gdo_key,
        "geofond_id": gdo_key,
        "borehole_name": borehole_name or path.stem,
        "borehole_name_norm": normalize_borehole_name(borehole_name or path.stem),
        "locality": locality,
        "x_sjtsk": x_sjtsk,
        "y_sjtsk": y_sjtsk,
        "lon_wgs84": lon_wgs84,
        "lat_wgs84": lat_wgs84,
        "elevation_m": elevation_m,
        "max_depth_m": max_depth_m,
        "purpose_cz": purpose_cz,
        "is_hydrogeological": is_hydro,
        "borehole_inclination": inclination_str,
        "is_vertical": is_vertical,
        "coord_quality_flag": coord_flag,
    }
    return meta, intervals


def parse_gdo_docx_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse a Word-exported GDO lithological profile such as ZC_2_geo.docx."""
    doc = Document(str(path))
    lines: list[str] = []
    for p in doc.paragraphs:
        t = _clean_text(p.text)
        if t:
            lines.append(t)
    for tb in doc.tables:
        for row in tb.rows:
            row_cells = [_clean_text(c.text) for c in row.cells]
            joined = " | ".join(c for c in row_cells if c)
            if joined:
                lines.append(joined)

    full_text = "\n".join(lines)
    gdo_key: str | None = None
    borehole_name = "ZC-2"
    locality: str | None = "Boží Dar"
    x_raw: float | None = None
    y_raw: float | None = None
    elevation_m: float | None = None
    max_depth_m: float | None = None
    purpose_cz: str | None = None
    inclination_str: str | None = None
    is_vertical: bool | None = None

    for ln in lines:
        m_title = _TITLE_RE.match(ln)
        if m_title and "vrt" not in m_title.group(2).lower() and "zaměřeno" not in m_title.group(2).lower():
            borehole_name = m_title.group(1).strip()
            locality = m_title.group(2).strip()
        if "klíč báze gdo" in ln.lower():
            m_k = re.search(r"(\d+)", ln)
            if m_k:
                gdo_key = m_k.group(1)
        if "souřadnice" in ln.lower() and "x" in ln.lower():
            m_x = re.search(r"X\s*[:|]\s*([0-9.,]+)", ln, re.IGNORECASE)
            if m_x:
                x_raw = float(m_x.group(1).replace(",", "."))
        if re.search(r"\bY\s*[:|]", ln):
            m_y = re.search(r"\bY\s*[:|]\s*([0-9.,]+)", ln, re.IGNORECASE)
            if m_y:
                y_raw = float(m_y.group(1).replace(",", "."))
        if "nadmořská výška" in ln.lower():
            val = _extract_first_float(ln.split(":", 1)[-1])
            if val is not None:
                elevation_m = val
        if "hloubka / délka" in ln.lower():
            val = _extract_first_float(ln.split(":", 1)[-1])
            if val is not None:
                max_depth_m = val
            m_inc = re.search(r"\[\s*(vrt[^]]+)\s*\]", ln, re.IGNORECASE)
            if m_inc:
                inclination_str = m_inc.group(1).strip()
                is_vertical = "svisl" in inclination_str.lower()
        if "účel objektu" in ln.lower():
            purpose_cz = ln.split(":", 1)[-1].strip(" |:")

    # Fallback X/Y search across full_text
    if x_raw is None:
        m_x = re.search(r"Souřadnice\s*-\s*X\s*[:|\s]+([0-9.,]+)", full_text, re.IGNORECASE)
        if m_x:
            x_raw = float(m_x.group(1).replace(",", "."))
    if y_raw is None:
        m_y = re.search(r"\bY\s*[:|\s]+([0-9.,]+)", full_text, re.IGNORECASE)
        if m_y:
            y_raw = float(m_y.group(1).replace(",", "."))

    x_sjtsk: float | None = None
    y_sjtsk: float | None = None
    lon_wgs84: float | None = None
    lat_wgs84: float | None = None
    coord_flag = "missing_coords"
    if x_raw is not None and y_raw is not None:
        x_sjtsk, y_sjtsk = normalize_gfu_sjtsk(x_raw, y_raw)
        lon_calc, lat_calc = sjtsk_to_wgs84(x_sjtsk, y_sjtsk)
        lon_wgs84, lat_wgs84 = float(lon_calc), float(lat_calc)
        coord_flag = "ok" if validate_bounds_cz(x_sjtsk, y_sjtsk) else "out_of_cz_bounds"

    intervals: list[dict[str, Any]] = []
    current_strat: str | None = None
    idx = 0
    for ln in lines:
        m_iv = re.match(r"^(\d+(?:[.,]\d+)?)\s*-\s*(\d+(?:[.,]\d+)?)\s*[:|\s]*(.*)$", ln)
        if m_iv:
            idx += 1
            intervals.append(
                {
                    "interval_uid": f"LITH_{gdo_key or path.stem}_{idx}",
                    "gdo_key": gdo_key,
                    "source_file": path.name,
                    "depth_from_m": float(m_iv.group(1).replace(",", ".")),
                    "depth_to_m": float(m_iv.group(2).replace(",", ".")),
                    "stratigraphy": current_strat,
                    "rock_description": m_iv.group(3).strip(" |:") or None,
                }
            )
        elif any(st in ln.lower() for st in ("ordovik", "kvartér", "křída", "proterozoik", "stáří")):
            current_strat = ln

    is_hydro = bool(purpose_cz and "hydrogeolog" in purpose_cz.lower())
    meta = {
        "source_system": "GFU_DOCX",
        "source_file": path.name,
        "gdo_key": gdo_key,
        "geofond_id": gdo_key,
        "borehole_name": borehole_name,
        "borehole_name_norm": normalize_borehole_name(borehole_name),
        "locality": locality,
        "x_sjtsk": x_sjtsk,
        "y_sjtsk": y_sjtsk,
        "lon_wgs84": lon_wgs84,
        "lat_wgs84": lat_wgs84,
        "elevation_m": elevation_m,
        "max_depth_m": max_depth_m,
        "purpose_cz": purpose_cz,
        "is_hydrogeological": is_hydro,
        "borehole_inclination": inclination_str,
        "is_vertical": is_vertical,
        "coord_quality_flag": coord_flag,
    }
    return meta, intervals


def read_all_lithology(
    lithology_root: Path, squares_root: Path | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Parse all *.htm profiles under lithology_root (and optional ZC_2_geo.docx)."""
    metas: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []

    if lithology_root.exists():
        for htm_path in sorted(lithology_root.rglob("*.htm")):
            is_gfu = "gfu" in {p.lower() for p in htm_path.relative_to(lithology_root).parts[:-1]}
            meta, ivs = parse_gdo_htm_file(htm_path, is_gfu_subdir=is_gfu)
            metas.append(meta)
            intervals.extend(ivs)

    if squares_root and squares_root.exists():
        for docx_path in sorted(squares_root.rglob("*.docx")):
            meta, ivs = parse_gdo_docx_file(docx_path)
            metas.append(meta)
            intervals.extend(ivs)

    return (
        pl.DataFrame(metas, infer_schema_length=None) if metas else pl.DataFrame(),
        pl.DataFrame(intervals, infer_schema_length=None) if intervals else pl.DataFrame(),
    )
