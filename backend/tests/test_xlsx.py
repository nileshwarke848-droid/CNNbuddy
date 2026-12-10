"""Tests for the stdlib .xlsx reader — backend/app/xlsx.py.

Fixtures are real (minimal) .xlsx zips built in-test with zipfile, so no
Excel, no openpyxl and no network are involved. The contract: the first sheet
comes out as ordinary CSV that tables.py already understands, and every
ambiguous Excel thing (dates, formulas, errors, old formats) is either
converted honestly or refused with instructions.
"""

import csv
import os
import zipfile

import pytest

from app import tables
from app.xlsx import XlsxError, convert_xlsx_to_csv

WORKBOOK_XML = """<?xml version="1.0"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
          xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="{name}" sheetId="1" r:id="rId1"/>
    {extra_sheets}
  </sheets>
</workbook>
"""

RELS_XML = """<?xml version="1.0"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  {extra_rels}
</Relationships>
"""

SHEET_HEAD = '<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
SHEET_TAIL = "</sheetData></worksheet>"


def make_xlsx(path, rows_xml, *, sheet_name="Data", shared=None, styles=None,
              extra_sheets="", extra_rels=""):
    """Build a minimal but real .xlsx zip at `path`."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/workbook.xml", WORKBOOK_XML.format(name=sheet_name,
                                                          extra_sheets=extra_sheets))
        z.writestr("xl/_rels/workbook.xml.rels", RELS_XML.format(extra_rels=extra_rels))
        z.writestr("xl/worksheets/sheet1.xml", SHEET_HEAD + rows_xml + SHEET_TAIL)
        if shared is not None:
            items = "".join(f"<si><t>{t}</t></si>" for t in shared)
            z.writestr("xl/sharedStrings.xml",
                       f'<?xml version="1.0"?><sst xmlns="http://schemas.openxmlformats.org/'
                       f'spreadsheetml/2006/main" count="{len(shared)}" '
                       f'uniqueCount="{len(shared)}">{items}</sst>')
        if styles is not None:
            z.writestr("xl/styles.xml", styles)
    return str(path)


def row(n, cells):
    inner = "".join(cells)
    return f'<row r="{n}">{inner}</row>'


def s_cell(ref, idx):
    return f'<c r="{ref}" t="s"><v>{idx}</v></c>'


def n_cell(ref, value, style=None):
    st = f' s="{style}"' if style is not None else ""
    return f'<c r="{ref}"{st}><v>{value}</v></c>'


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


STYLES_DATES = """<?xml version="1.0"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <numFmts count="0"/>
  <cellXfs count="2">
    <xf numFmtId="0"/>
    <xf numFmtId="14"/>
  </cellXfs>
</styleSheet>
"""


# ---------------------------------------------------------------------------
# happy path: shared strings, numbers, padding
# ---------------------------------------------------------------------------

def test_shared_strings_and_numbers_round_trip(tmp_path):
    src = make_xlsx(
        tmp_path / "people.xlsx",
        row(1, [s_cell("A1", 0), s_cell("B1", 1), s_cell("C1", 2)])
        + row(2, [n_cell("A2", "25"), s_cell("B2", 3), s_cell("C2", 4)])
        + row(3, [n_cell("A3", "40.5"), s_cell("B3", 5), s_cell("C3", 6)]),
        shared=["age", "city", "y", "delhi", "yes", "pune", "no"],
    )
    dst = str(tmp_path / "out.csv")
    stats = convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[0] == ["age", "city", "y"]
    assert rows[1] == ["25", "delhi", "yes"]
    assert rows[2] == ["40.5", "pune", "no"]
    assert stats["sheet"] == "Data"
    assert stats["rows"] == 2
    assert stats["columns"] == 3


def test_inline_strings_and_sparse_cells_are_padded(tmp_path):
    src = make_xlsx(
        tmp_path / "sparse.xlsx",
        row(1, ['<c r="A1" t="inlineStr"><is><t>left</t></is></c>',
                '<c r="B1" t="inlineStr"><is><t>right</t></is></c>'])
        # row 2 has only column A — column B must come out blank, not shift
        + row(2, ['<c r="A2" t="inlineStr"><is><t>x</t></is></c>'])
        + row(3, ['<c r="A3" t="inlineStr"><is><t>y</t></is></c>',
                  '<c r="B3" t="inlineStr"><is><t>2</t></is></c>']),
    )
    dst = str(tmp_path / "out.csv")
    convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[0] == ["left", "right"]
    assert rows[1] == ["x", ""]        # padded, not dropped or shifted
    assert rows[2] == ["y", "2"]


def test_row_wider_than_header_keeps_every_cell(tmp_path):
    # honest behaviour: the CSV pipeline counts these as width mismatches
    src = make_xlsx(
        tmp_path / "wide.xlsx",
        row(1, ['<c r="A1"><v>a</v></c>', '<c r="B1"><v>b</v></c>'])
        + row(2, ['<c r="A2"><v>1</v></c>', '<c r="B2"><v>2</v></c>',
                  '<c r="C2"><v>3</v></c>'])
        + row(3, ['<c r="A3"><v>4</v></c>', '<c r="B3"><v>5</v></c>']),
    )
    dst = str(tmp_path / "out.csv")
    convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[1] == ["1", "2", "3"]   # wider row intact


def test_leading_blank_and_second_sheet(tmp_path):
    src = make_xlsx(
        tmp_path / "blank_top.xlsx",
        # a styled-but-empty first row, then the real header
        row(1, ['<c r="A1" s="0"><v></v></c>'])
        + row(2, ['<c r="A2"><v>h1</v></c>', '<c r="B2"><v>h2</v></c>'])
        + row(3, ['<c r="A3"><v>1</v></c>', '<c r="B3"><v>2</v></c>'])
        + row(4, ['<c r="A4"><v>3</v></c>', '<c r="B4"><v>4</v></c>']),
        sheet_name="FirstSheet",
        extra_sheets='<sheet name="SecondSheet" sheetId="2" r:id="rId2"/>',
        extra_rels='<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>',
    )
    dst = str(tmp_path / "out.csv")
    stats = convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[0] == ["h1", "h2"]      # blank top row skipped
    assert stats["sheet"] == "FirstSheet"  # first sheet wins


# ---------------------------------------------------------------------------
# Excel ambiguity: dates, formulas, booleans, errors
# ---------------------------------------------------------------------------

def test_date_cells_become_iso_text_not_serial_numbers(tmp_path):
    # serial 44927 = 2023-01-01 in Excel's 1899-12-30 epoch
    src = make_xlsx(
        tmp_path / "dates.xlsx",
        row(1, ['<c r="A1"><v>when</v></c>', '<c r="B1"><v>what</v></c>'])
        + row(2, [n_cell("A2", "44927", style=1), '<c r="B2"><v>ship</v></c>'])
        + row(3, [n_cell("A3", "44928", style=1), '<c r="B3"><v>call</v></c>']),
        styles=STYLES_DATES,
    )
    dst = str(tmp_path / "out.csv")
    stats = convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[1][0] == "2023-01-01"   # never "44927"
    assert rows[2][0] == "2023-01-02"
    assert stats["dateCells"] == 2
    assert any("date/time" in n for n in stats["notes"])


def test_date_styled_small_serials_convert_like_excel_shows_them(tmp_path):
    # serials 12/15 ARE dates in Excel's own rules (style says date, so the
    # app converts them exactly as Excel displays them — never raw serials)
    src = make_xlsx(
        tmp_path / "notdates.xlsx",
        row(1, ['<c r="A1"><v>score</v></c>', '<c r="B1"><v>ok</v></c>'])
        + row(2, [n_cell("A2", "12", style=1), '<c r="B2"><v>x</v></c>'])
        + row(3, [n_cell("A3", "15", style=1), '<c r="B3"><v>y</v></c>']),
        styles=STYLES_DATES,
    )
    dst = str(tmp_path / "out.csv")
    stats = convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[1][0] == "1900-01-12"
    assert stats["dateCells"] == 2


def test_formula_cached_value_boolean_and_error_cells(tmp_path):
    src = make_xlsx(
        tmp_path / "mixed.xlsx",
        row(1, ['<c r="A1"><v>n</v></c>', '<c r="B1"><v>flag</v></c>',
                '<c r="C1"><v>bad</v></c>'])
        + row(2, ['<c r="A2"><f>B2*2</f><v>10</v></c>',
                  '<c r="B2" t="b"><v>1</v></c>',
                  '<c r="C2" t="e"><v>#N/A</v></c>'])
        + row(3, ['<c r="A3"><f>C3</f><v>20</v></c>',
                  '<c r="B3" t="b"><v>0</v></c>',
                  '<c r="C3"><v>5</v></c>']),
    )
    dst = str(tmp_path / "out.csv")
    stats = convert_xlsx_to_csv(src, dst)
    rows = read_csv(dst)
    assert rows[1] == ["10", "TRUE", ""]   # cached value, bool, blank error
    assert rows[2] == ["20", "FALSE", "5"]
    assert stats["formulaCells"] == 2
    assert stats["errorCells"] == 1


# ---------------------------------------------------------------------------
# refusals — loud, with instructions
# ---------------------------------------------------------------------------

def test_non_zip_file_refused_with_save_as_instructions(tmp_path):
    src = tmp_path / "fake.xlsx"
    src.write_bytes(b"this is not a spreadsheet at all")
    with pytest.raises(XlsxError, match="Save As"):
        convert_xlsx_to_csv(str(src), str(tmp_path / "out.csv"))


def test_old_xls_format_refused(tmp_path):
    # OLE compound-file magic — what a real .xls starts with
    src = tmp_path / "old.xls"
    src.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64)
    with pytest.raises(XlsxError, match="not an .xlsx"):
        convert_xlsx_to_csv(str(src), str(tmp_path / "out.csv"))


def test_single_column_sheet_refused(tmp_path):
    src = make_xlsx(
        tmp_path / "onecol.xlsx",
        row(1, ['<c r="A1"><v>only</v></c>'])
        + row(2, ['<c r="A2"><v>1</v></c>'])
        + row(3, ['<c r="A3"><v>2</v></c>']),
    )
    with pytest.raises(XlsxError, match="fewer than two columns"):
        convert_xlsx_to_csv(src, str(tmp_path / "out.csv"))


def test_header_only_sheet_refused(tmp_path):
    src = make_xlsx(
        tmp_path / "headeronly.xlsx",
        row(1, ['<c r="A1"><v>a</v></c>', '<c r="B1"><v>b</v></c>']),
    )
    with pytest.raises(XlsxError, match="fewer than 2 data rows"):
        convert_xlsx_to_csv(src, str(tmp_path / "out.csv"))


def test_row_limit_refused(tmp_path):
    rows = row(1, ['<c r="A1"><v>a</v></c>', '<c r="B1"><v>b</v></c>'])
    for i in range(2, 8):  # 6 data rows > max_rows=5
        rows += row(i, [f'<c r="A{i}"><v>{i}</v></c>', f'<c r="B{i}"><v>x</v></c>'])
    src = make_xlsx(tmp_path / "big.xlsx", rows)
    with pytest.raises(XlsxError, match="more than 5 rows"):
        convert_xlsx_to_csv(src, str(tmp_path / "out.csv"), max_rows=5)


def test_empty_sheet_refused(tmp_path):
    src = make_xlsx(tmp_path / "empty.xlsx", "")
    with pytest.raises(XlsxError, match="no data"):
        convert_xlsx_to_csv(src, str(tmp_path / "out.csv"))


# ---------------------------------------------------------------------------
# end-to-end: converted CSV feeds the real table pipeline
# ---------------------------------------------------------------------------

def test_converted_csv_feeds_build_spec(tmp_path):
    names = ["delhi", "pune", "mumbai"]
    shared = ["age", "city", "y"] + names + ["yes", "no"]
    idx = {t: i for i, t in enumerate(shared)}
    rows_xml = row(1, [s_cell("A1", idx["age"]), s_cell("B1", idx["city"]),
                       s_cell("C1", idx["y"])])
    ages = [25, 40, 31, 55, 29, 61, 33, 47, 22, 38, 50, 27]
    for i, age in enumerate(ages):
        n = i + 2
        city = names[i % 3]
        label = "yes" if i % 2 == 0 else "no"
        rows_xml += row(n, [n_cell(f"A{n}", str(age)), s_cell(f"B{n}", idx[city]),
                            s_cell(f"C{n}", idx[label])])
    src = make_xlsx(tmp_path / "people.xlsx", rows_xml, shared=shared)
    dst = str(tmp_path / "people.csv")
    stats = convert_xlsx_to_csv(src, dst)
    assert stats["rows"] == 12

    spec = tables.build_spec(dst)
    assert spec["featureCount"] >= 4          # age +3 city flags
    assert sorted(spec["labels"]) == ["no", "yes"]
    assert spec["rows"]["train"] + spec["rows"]["test"] == 12

    # every converted row encodes exactly like the pipeline expects
    with open(dst, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for raw in reader:
            features, _m, _u = tables.encode_row(raw, spec)
            assert len(features) == spec["featureCount"]
