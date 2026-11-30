"""Coordinate reference system normalization, file signature detection, and text utilities."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from pyproj import Transformer

from geotherm.config import (
    BUFFER_LAT_MAX,
    BUFFER_LAT_MIN,
    BUFFER_LON_MAX,
    BUFFER_LON_MIN,
    BUFFER_SJTSK_X_MAX,
    BUFFER_SJTSK_X_MIN,
    BUFFER_SJTSK_Y_MAX,
    BUFFER_SJTSK_Y_MIN,
    CANONICAL_CRS,
    CZ_LAT_MAX,
    CZ_LAT_MIN,
    CZ_LON_MAX,
    CZ_LON_MIN,
    CZ_SJTSK_X_MAX,
    CZ_SJTSK_X_MIN,
    CZ_SJTSK_Y_MAX,
    CZ_SJTSK_Y_MIN,
    WGS84_CRS,
)

FileSignature = Literal["xlsx_zip", "ole2", "pdf", "text", "unknown"]

_ZIP_MAGIC = b"PK\x03\x04"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_PDF_MAGIC = b"%PDF"


def detect_file_signature(path: Path) -> FileSignature:
    """Detect file container format from magic bytes rather than filename extension."""
    with path.open("rb") as fh:
        header = fh.read(16)
    if header.startswith(_ZIP_MAGIC):
        return "xlsx_zip"
    if header.startswith(_OLE2_MAGIC):
        return "ole2"
    if header.startswith(_PDF_MAGIC):
        return "pdf"
    if header and all(b == 9 or b == 10 or b == 13 or 32 <= b <= 255 for b in header):
        return "text"
    return "unknown"


def decode_czech_bytes(raw: bytes) -> str:
    """Decode bytes using UTF-8 when valid, falling back to Windows-1250."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1250", errors="replace")


def fix_mojibake(text: str | None) -> str:
    """Repair common UTF-8-as-Latin1 and missing-codepage cp1250 Excel mojibake."""
    if text is None:
        return ""
    s = str(text).replace("\xa0", " ").strip()
    if not s:
        return ""
    # Repair UTF-8 bytes decoded as latin-1 / cp1252 (e.g. 'TÅ\x99-1' -> 'Tř-1')
    if any(marker in s for marker in ("Ã", "Å", "Ä", "Â")):
        for enc in ("latin1", "cp1252"):
            try:
                fixed = s.encode(enc).decode("utf-8")
                if fixed != s:
                    s = fixed
                    break
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
    # Repair raw cp1250 high bytes decoded as latin-1 (e.g. '\x9a' -> 'š', '\x8a' -> 'Š')
    if any(0x80 <= ord(ch) <= 0x9F for ch in s):
        try:
            s = s.encode("latin1").decode("cp1250")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return re.sub(r"\s+", " ", s).strip()


def normalize_borehole_name(name: str | None) -> str:
    """Normalize borehole name into an uppercase ASCII alphanumeric token for matching."""
    cleaned = fix_mojibake(name)
    if not cleaned:
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    )
    # Remove parenthetical or bracketed locality suffixes only if separated; keep core identifier
    return re.sub(r"[^A-Z0-9]+", "", ascii_text.upper())


def parse_dd_mmm(coord_str: str) -> tuple[float, float]:
    """Parse 'lat_deg lat_min lon_deg lon_min' in DD MM.M format into (lon_deg, lat_deg).

    Handles decimal commas and trailing inline comments (e.g., BT-10).
    Returns (lon_wgs84, lat_wgs84) in decimal degrees.
    """
    normalized = coord_str.replace(",", ".")
    # Extract leading 4 numeric tokens (lat_deg, lat_min, lon_deg, lon_min)
    match = re.match(
        r"^\s*([+-]?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)",
        normalized,
    )
    if not match:
        raise ValueError(f"Cannot parse DD MM.M coordinate pair from: {coord_str!r}")
    lat_deg_i, lat_min_f, lon_deg_i, lon_min_f = (float(g) for g in match.groups())
    lat = abs(lat_deg_i) + lat_min_f / 60.0
    if lat_deg_i < 0:
        lat = -lat
    lon = abs(lon_deg_i) + lon_min_f / 60.0
    if lon_deg_i < 0:
        lon = -lon
    return lon, lat


def normalize_gfu_sjtsk(coord_x_northing: float, coord_y_easting: float) -> tuple[float, float]:
    """Convert positive swapped S-JTSK coordinates (+X_geod=Northing, +Y_geod=Easting)
    used in GFU sheets and gd3v HTM files into canonical EPSG:5514 (x_sjtsk, y_sjtsk).

    In Czech geodetic S-JTSK, X (~920k..1250k) is Southing and Y (~410k..930k) is Westing.
    In GIS EPSG:5514 (Krovak East North), x_sjtsk = -Y_geod and y_sjtsk = -X_geod.
    """
    x_geod = float(coord_x_northing)
    y_geod = float(coord_y_easting)

    # Handle already-negative EPSG:5514 coordinates gracefully if ever encountered
    if x_geod < 0 and y_geod < 0:
        # Check which component has Northing magnitude (> 915k) vs Easting magnitude (< 935k)
        if abs(x_geod) < abs(y_geod):
            return x_geod, y_geod
        return y_geod, x_geod

    # Standard positive swapped GFU / gd3v format: first value is +X_geod (Northing ~1e6),
    # second value is +Y_geod (Easting ~430k..910k)
    x_sjtsk = -abs(y_geod)
    y_sjtsk = -abs(x_geod)

    # Guard against un-swapped positive inputs where Easting < Northing is flipped
    if not validate_bounds_cz(x_sjtsk, y_sjtsk) and validate_bounds_cz(-abs(x_geod), -abs(y_geod)):
        x_sjtsk, y_sjtsk = -abs(x_geod), -abs(y_geod)

    return x_sjtsk, y_sjtsk


@lru_cache(maxsize=2)
def _get_transformer(src_crs: str, dst_crs: str) -> Transformer:
    return Transformer.from_crs(src_crs, dst_crs, always_xy=True)


def wgs84_to_sjtsk(
    lon: float | np.ndarray, lat: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Transform WGS84 (lon, lat) coordinates into canonical EPSG:5514 (x_sjtsk, y_sjtsk)."""
    transformer = _get_transformer(WGS84_CRS, CANONICAL_CRS)
    x, y = transformer.transform(lon, lat)
    return x, y


def sjtsk_to_wgs84(
    x_sjtsk: float | np.ndarray, y_sjtsk: float | np.ndarray
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Transform canonical EPSG:5514 (x_sjtsk, y_sjtsk) into WGS84 (lon, lat)."""
    transformer = _get_transformer(CANONICAL_CRS, WGS84_CRS)
    lon, lat = transformer.transform(x_sjtsk, y_sjtsk)
    return lon, lat


def validate_bounds_cz(x_sjtsk: float, y_sjtsk: float) -> bool:
    """Return True if EPSG:5514 point lies within Czech Republic domain bounds."""
    if np.isnan(x_sjtsk) or np.isnan(y_sjtsk):
        return False
    return (
        CZ_SJTSK_X_MIN <= x_sjtsk <= CZ_SJTSK_X_MAX
        and CZ_SJTSK_Y_MIN <= y_sjtsk <= CZ_SJTSK_Y_MAX
    )


def validate_bounds_buffer(x_sjtsk: float, y_sjtsk: float) -> bool:
    """Return True if EPSG:5514 point lies within Czechia + MAJOR cross-border buffer."""
    if np.isnan(x_sjtsk) or np.isnan(y_sjtsk):
        return False
    return (
        BUFFER_SJTSK_X_MIN <= x_sjtsk <= BUFFER_SJTSK_X_MAX
        and BUFFER_SJTSK_Y_MIN <= y_sjtsk <= BUFFER_SJTSK_Y_MAX
    )


def validate_wgs84_cz(lon: float, lat: float) -> bool:
    """Return True if WGS84 point lies within Czech Republic bounds."""
    if np.isnan(lon) or np.isnan(lat):
        return False
    return CZ_LON_MIN <= lon <= CZ_LON_MAX and CZ_LAT_MIN <= lat <= CZ_LAT_MAX


def validate_wgs84_buffer(lon: float, lat: float) -> bool:
    """Return True if WGS84 point lies within Czechia + MAJOR cross-border buffer."""
    if np.isnan(lon) or np.isnan(lat):
        return False
    return BUFFER_LON_MIN <= lon <= BUFFER_LON_MAX and BUFFER_LAT_MIN <= lat <= BUFFER_LAT_MAX
