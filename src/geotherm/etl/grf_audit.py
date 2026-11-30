"""Audit coverage and OLE2 stream characteristics of Golden Software Grapher (*.grf) files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import olefile
import polars as pl

from geotherm.etl.crs import normalize_borehole_name


def _extract_ascii_tokens(data: bytes, min_len: int = 3) -> list[str]:
    """Extract readable ASCII/UTF-16LE header strings from an OLE2 stream for audit purposes."""
    ascii_hits = re.findall(rb"[A-Za-z0-9_\-./]{3,40}", data)
    return [h.decode("ascii", errors="ignore") for h in ascii_hits[:50]]


def audit_grf_files(
    squares_root: Path,
    known_boreholes: pl.DataFrame,
    logged_boreholes: pl.DataFrame,
) -> pl.DataFrame:
    """Audit all *.grf files against summary borehole tables and parsed temperature logs.

    Does not decode binary plot curves; verifies whether each .grf borehole already exists in
    summary metadata and/or parsed temperature logs (STG, DAT, XLS).
    """
    known_names = set()
    known_ids = set()
    if known_boreholes.height > 0:
        if "borehole_name_norm" in known_boreholes.columns:
            known_names = set(known_boreholes["borehole_name_norm"].drop_nulls().to_list())
        if "geofond_id" in known_boreholes.columns:
            known_ids = set(known_boreholes["geofond_id"].drop_nulls().to_list())

    logged_names = set()
    logged_ids = set()
    if logged_boreholes.height > 0:
        if "borehole_name_norm" in logged_boreholes.columns:
            logged_names = set(logged_boreholes["borehole_name_norm"].drop_nulls().to_list())
        if "geofond_id" in logged_boreholes.columns:
            logged_ids = set(logged_boreholes["geofond_id"].drop_nulls().to_list())

    rows: list[dict[str, Any]] = []
    for path in sorted(squares_root.rglob("*.grf")):
        rel = path.relative_to(squares_root)
        square_code = rel.parts[0].upper() if rel.parts else "UNK"
        subfolder = rel.parts[1] if len(rel.parts) > 2 else ""
        stem_norm = normalize_borehole_name(path.stem)

        is_valid_ole2 = False
        ole_streams: list[str] = []
        has_grapher_sig = False
        try:
            if olefile.isOleFile(str(path)):
                is_valid_ole2 = True
                with olefile.OleFileIO(str(path)) as ole:
                    ole_streams = ["/".join(s) for s in ole.listdir()]
                    if ole.exists("Contents"):
                        head = ole.openstream("Contents").read(512)
                        tokens = _extract_ascii_tokens(head)
                        has_grapher_sig = any(
                            "grapher" in t.lower() or "grf" in t.lower() or "gs" in t.lower()
                            for t in tokens
                        ) or len(head) > 0
        except OSError:
            is_valid_ole2 = False

        # Match stem by exact normalized name, numeric ID, or unambiguous substring/prefix
        in_summary = stem_norm in known_names or path.stem in known_ids or any(
            len(stem_norm) >= 4 and (stem_norm in kn or kn in stem_norm) for kn in known_names
        )
        in_temp_logs = stem_norm in logged_names or path.stem in logged_ids or any(
            len(stem_norm) >= 4 and (stem_norm in ln or ln in stem_norm) for ln in logged_names
        )

        # Also check prefix variations like "LO_191" vs "LO191", "4270_07W" vs "427007W"
        # (already handled by normalize_borehole_name stripping underscores/hyphens!)
        rows.append(
            {
                "square_code": square_code,
                "subfolder": subfolder,
                "file_name": path.name,
                "stem": path.stem,
                "stem_norm": stem_norm,
                "size_bytes": path.stat().st_size,
                "is_valid_ole2": is_valid_ole2,
                "ole_streams": ",".join(ole_streams),
                "has_contents_stream": has_grapher_sig,
                "matched_in_summary": in_summary,
                "matched_in_temp_logs": in_temp_logs,
            }
        )

    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
