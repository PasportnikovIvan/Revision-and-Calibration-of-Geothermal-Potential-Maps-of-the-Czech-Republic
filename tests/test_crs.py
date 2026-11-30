"""Synthetic unit tests for CRS conversions, bounds checks, and file signatures."""

from __future__ import annotations

from pathlib import Path

import pytest

from geotherm.etl.crs import (
    detect_file_signature,
    fix_mojibake,
    normalize_borehole_name,
    normalize_gfu_sjtsk,
    parse_dd_mmm,
    sjtsk_to_wgs84,
    validate_bounds_buffer,
    validate_bounds_cz,
    wgs84_to_sjtsk,
)


def test_parse_dd_mmm_standard_and_comment() -> None:
    lon, lat = parse_dd_mmm("50 15.0 14 30.0")
    assert lon == pytest.approx(14.5, abs=1e-6)
    assert lat == pytest.approx(50.25, abs=1e-6)

    lon2, lat2 = parse_dd_mmm("49 45,6  16 12,0 trailing note here")
    assert lon2 == pytest.approx(16.2, abs=1e-6)
    assert lat2 == pytest.approx(49.76, abs=1e-6)


def test_normalize_gfu_sjtsk_swapped_positive() -> None:
    # Geodetic positive (+Northing=1050000, +Easting=750000) -> EPSG:5514 (-750000, -1050000)
    x, y = normalize_gfu_sjtsk(1_050_000.0, 750_000.0)
    assert x == pytest.approx(-750_000.0)
    assert y == pytest.approx(-1_050_000.0)
    assert validate_bounds_cz(x, y)

    # Already negative EPSG:5514 stays canonical
    x2, y2 = normalize_gfu_sjtsk(-750_000.0, -1_050_000.0)
    assert (x2, y2) == pytest.approx((-750_000.0, -1_050_000.0))


def test_wgs84_sjtsk_roundtrip_and_bounds() -> None:
    lon_in, lat_in = 15.25, 49.85
    x, y = wgs84_to_sjtsk(lon_in, lat_in)
    assert validate_bounds_cz(float(x), float(y))
    assert validate_bounds_buffer(float(x), float(y))

    lon_out, lat_out = sjtsk_to_wgs84(x, y)
    assert float(lon_out) == pytest.approx(lon_in, abs=1e-6)
    assert float(lat_out) == pytest.approx(lat_in, abs=1e-6)

    # Outside CZ but inside cross-border buffer
    bx, by = wgs84_to_sjtsk(10.5, 48.0)
    assert not validate_bounds_cz(float(bx), float(by))
    assert validate_bounds_buffer(float(bx), float(by))


def test_detect_file_signature(tmp_path: Path) -> None:
    zip_f = tmp_path / "fake.xlsx"
    zip_f.write_bytes(b"PK\x03\x04\x14\x00\x06\x00rest")
    assert detect_file_signature(zip_f) == "xlsx_zip"

    ole_f = tmp_path / "disguised.xlsx"
    ole_f.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1payload")
    assert detect_file_signature(ole_f) == "ole2"

    pdf_f = tmp_path / "doc.pdf"
    pdf_f.write_bytes(b"%PDF-1.5\n...")
    assert detect_file_signature(pdf_f) == "pdf"

    txt_f = tmp_path / "table.dat"
    txt_f.write_text('1001,"SYN-1"\n', encoding="utf-8")
    assert detect_file_signature(txt_f) == "text"


def test_fix_mojibake_and_normalize_name() -> None:
    utf8_as_latin1 = "Tř-1".encode().decode("latin1")
    assert fix_mojibake(utf8_as_latin1) == "Tř-1"
    assert normalize_borehole_name("  SYN_01-A / B ") == "SYN01AB"
