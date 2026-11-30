"""Synthetic unit tests for Excel, DAT, HTM/DOCX lithology, and entity matching."""

from __future__ import annotations

import zipfile
from pathlib import Path

import openpyxl
import polars as pl
import pytest

from geotherm.etl.crs import sjtsk_to_wgs84
from geotherm.etl.dat import parse_gfu_dat_file, parse_stg_csv_dat
from geotherm.etl.excel import parse_stg_log_workbook, read_summary_workbooks
from geotherm.etl.lithology import parse_gdo_htm_file
from geotherm.etl.matching import build_canonical_dataset


def _write_xlsx_with_uncached_formula(path: Path) -> None:
    """Create a minimal synthetic XLSX with uncached depth formula '=B4+0.5'."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "List1"
    ws.append(["A1", ""])
    ws.append(["SYN-1", "999001"])
    ws.append(["teplota (°C)", "hloubka (m)"])
    ws.append([10.5, 20.0])
    ws.append([11.0, "=B4+0.5"])
    ws.append([11.5, "=B5+0.5"])
    wb.save(path)


def test_stg_excel_formula_fallback_and_reversed_order(tmp_path: Path) -> None:
    p = tmp_path / "A1_STG.xlsx"
    _write_xlsx_with_uncached_formula(p)
    rows = parse_stg_log_workbook(p, square_code="A1")
    assert len(rows) == 3
    assert [r["depth_m"] for r in rows] == pytest.approx([20.0, 20.5, 21.0])
    assert [r["temp_c"] for r in rows] == pytest.approx([10.5, 11.0, 11.5])
    assert rows[0]["geofond_id"] == "999001"
    assert rows[1]["is_interpolated_formula"] is True

    # Strip cached values if any and verify formula evaluator still resolves
    with zipfile.ZipFile(p, "r") as zin:
        sheet_xml = zin.read("xl/worksheets/sheet1.xml").decode("utf-8")
        # Ensure <v> inside formula cells isn't relied upon; openpyxl writes no <v> for new formulas
        assert "<f>B4+0.5</f>" in sheet_xml


def test_summary_workbooks_polygon_filter_and_cross_dedup(tmp_path: Path) -> None:
    sq_a1 = tmp_path / "A1"
    sq_a2 = tmp_path / "A2"
    sq_a3 = tmp_path / "A3"
    for d in (sq_a1, sq_a2, sq_a3):
        d.mkdir()

    # A1.xlsx: shifted header row with Polygon + valid STG row + GFU row
    wb1 = openpyxl.Workbook()
    ws_stg1 = wb1.active
    ws_stg1.title = "STG"
    ws_stg1.append(["Polygon", "GDO", "Vrt", None, None, "Hloubka"] + [None] * 7 + ["Obec"])
    ws_stg1.append(["A1", 999001, "SYN-1", -750000.0, -1050000.0, 300.0] + [None] * 7 + ["TestTown"])
    ws_gfu1 = wb1.create_sheet("GFU")
    ws_gfu1.append(["A1", "SYN-GFU-1", 1040000.0, 760000.0])
    ws_maj1 = wb1.create_sheet("MAJOR")
    ws_maj1.append(["A1", 14.5, 50.1, -745000.0, -1040000.0, 72.0])
    wb1.save(sq_a1 / "A1.xlsx")

    # A2.xlsx: no header on STG, duplicate GFU row tagged A1
    wb2 = openpyxl.Workbook()
    ws_stg2 = wb2.active
    ws_stg2.title = "STG"
    ws_stg2.append(["A2", 999002, "SYN-2", -710000.0, -1060000.0, 450.0])
    ws_gfu2 = wb2.create_sheet("GFU")
    ws_gfu2.append(["A1", "SYN-GFU-1", 1040000.0, 760000.0])  # exact cross-square duplicate
    ws_gfu2.append(["A2", "SYN-GFU-2", 1060000.0, 710000.0])
    wb2.save(sq_a2 / "A2.xlsx")

    # A3.xlsx: empty STG, duplicate GFU row tagged A1
    wb3 = openpyxl.Workbook()
    ws_stg3 = wb3.active
    ws_stg3.title = "STG"
    ws_gfu3 = wb3.create_sheet("GFU")
    ws_gfu3.append(["A1", "SYN-GFU-1", 1040000.0, 760000.0])
    wb3.save(sq_a3 / "A3.xlsx")

    stg_df, gfu_df, major_df = read_summary_workbooks(tmp_path)
    assert stg_df.height == 2
    assert "Polygon" not in stg_df["square_code"].to_list()
    # Cross-square deduplication reduces 3 GFU rows to 2 unique records
    assert gfu_df.height == 2
    assert gfu_df["x_sjtsk"].to_list()[0] == pytest.approx(-760000.0)
    assert gfu_df["y_sjtsk"].to_list()[0] == pytest.approx(-1040000.0)
    assert major_df.height == 1


def test_parse_stg_csv_dat_reversed_columns(tmp_path: Path) -> None:
    p = tmp_path / "B3_STG.dat"
    p.write_text(
        '999010,"SYN-CSV"\n'
        '"hloubka (m)","teplota (°C)"\n'
        "10.0,9.5\n"
        "50.0,10.8\n",
        encoding="utf-8",
    )
    rows = parse_stg_csv_dat(p, square_code="B3")
    assert len(rows) == 2
    assert rows[0]["geofond_id"] == "999010"
    assert rows[0]["borehole_name"] == "SYN-CSV"
    assert rows[1]["depth_m"] == pytest.approx(50.0)
    assert rows[1]["temp_c"] == pytest.approx(10.8)


def test_parse_gfu_dat_repeat_logs_and_conductivity(tmp_path: Path) -> None:
    p = tmp_path / "SYN-D1 Testov.DAT"
    content = (
        "SYN-D1\n"
        "Testov\n"
        "50 00.0 15 00.0\n"
        "350.0\n"
        "200.0\n"
        "\n"
        "0\n"
        "10 05 1978\n"
        "gfu\n"
        "2\n"
        "50.0 10.2\n"
        "100.0 11.8\n"
        "\n"
        "Opakovane mereni 15.06.1991\n"
        "50.0 11.4\n"
        "100.0 12.9\n"
        "\n"
        "2 d w porovitost(%)\n"
        "60.0 2.1 2.5 8 pískovec jemnozrnný\n"
        "95.0 2.9 3.2 4 rula biotitická\n"
    )
    p.write_bytes(content.encode("cp1250"))
    meta, t_rows, c_rows = parse_gfu_dat_file(p, square_code="C2")
    assert meta["elevation_m"] == pytest.approx(350.0)
    assert meta["lon_wgs84"] == pytest.approx(15.0, abs=1e-5)
    assert meta["lat_wgs84"] == pytest.approx(50.0, abs=1e-5)
    assert len(t_rows) == 4
    years = sorted({r["measurement_year"] for r in t_rows})
    assert years == [1978, 1991]
    assert len(c_rows) == 2
    assert c_rows[0]["k_w_mk"] == pytest.approx(2.5)
    assert "pískovec" in c_rows[0]["rock_description"]


def test_parse_gdo_htm_windows1250_coords_and_metadata(tmp_path: Path) -> None:
    htm = tmp_path / "999001g.htm"
    html_text = """<html><head>
<meta http-equiv="Content-Type" content="text/html; charset=windows-1250"></head>
<body>
<table>
  <tr><td>Česká geologická služba</td><td>gd3v</td></tr>
  <tr><td colspan="2"><font class="arbluebld">SYNR-1 [ Město Říčany ]</font></td></tr>
</table>
<table>
  <tr><td>Klíč báze GDO</td><td>:</td><td>999001</td></tr>
</table>
<table>
  <tr><td>Souřadnice  -  X</td><td>:</td><td>1050000.00</td><td></td><td>Y :</td><td>750000.00</td></tr>
</table>
<table>
  <tr><td>Nadmořská výška</td><td>:</td><td>420.5</td><td></td><td>[ Balt po vyrovnání ]</td></tr>
  <tr><td>Hloubka / délka</td><td>:</td><td>310.00</td><td></td><td>[ vrt svislý ]</td></tr>
  <tr><td>Účel objektu</td><td>:</td><td>hydrogeologický</td></tr>
</table>
<table>
  <tr><td></td><td></td><td>stratigrafie</td></tr>
</table>
<table>
  <tr><td></td><td></td><td>Křída - turon</td></tr>
  <tr><td>0.00 - 15.50</td><td>:</td><td>pískovec jemnozrnný, žlutý</td></tr>
  <tr><td>15.50 - 310.00</td><td>:</td><td>břidlice jílovitá, šedá</td></tr>
</table>
</body></html>"""
    htm.write_bytes(html_text.encode("windows-1250"))

    meta, ivs = parse_gdo_htm_file(htm, is_gfu_subdir=False)
    assert meta["gdo_key"] == "999001"
    # Verify positive swapped gd3v coordinates are normalized to negative EPSG:5514
    assert meta["x_sjtsk"] == pytest.approx(-750_000.0)
    assert meta["y_sjtsk"] == pytest.approx(-1_050_000.0)
    assert meta["elevation_m"] == pytest.approx(420.5)
    assert meta["is_hydrogeological"] is True
    assert meta["is_vertical"] is True
    assert len(ivs) == 2
    assert ivs[0]["stratigraphy"] == "Křída - turon"
    assert "pískovec" in ivs[0]["rock_description"]

    # Verify matching against STG borehole with different name ("SYN-1" vs "SYNR-1") by ID & coords
    lon, lat = sjtsk_to_wgs84(-750_000.0, -1_050_000.0)
    stg_df = pl.DataFrame(
        [
            {
                "source_system": "STG",
                "source_file": "A1.xlsx",
                "square_code": "A1",
                "geofond_id": "999001",
                "borehole_name": "SYN-1",
                "borehole_name_norm": "SYN1",
                "locality": "TestTown",
                "x_sjtsk": -750_000.0,
                "y_sjtsk": -1_050_000.0,
                "lon_wgs84": float(lon),
                "lat_wgs84": float(lat),
                "max_depth_m": 310.0,
                "grad_c_per_km": 28.0,
                "heat_flow_mw_m2": 70.0,
                "coord_quality_flag": "ok",
            }
        ]
    )
    bh_out, _, _, lith_out, stats, diag_df = build_canonical_dataset(
        stg_df=stg_df,
        gfu_df=pl.DataFrame(),
        dat_bh_df=pl.DataFrame(),
        litho_meta_df=pl.DataFrame([meta]),
        litho_intervals_df=pl.DataFrame(ivs),
        temp_logs_df=pl.DataFrame(),
        cond_df=pl.DataFrame(),
    )
    assert stats.n_htm_matched_by_id == 1
    assert diag_df["coord_diff_m"].to_list()[0] == pytest.approx(0.0, abs=1e-3)
    assert bh_out["elevation_m"].to_list()[0] == pytest.approx(420.5)
    assert bh_out["is_hydrogeological"].to_list()[0] is True
    assert bh_out["is_vertical"].to_list()[0] is True
    assert lith_out["borehole_uid"].to_list() == ["BH_999001", "BH_999001"]
