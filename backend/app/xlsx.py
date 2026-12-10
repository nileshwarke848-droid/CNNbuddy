"""Read .xlsx spreadsheets with nothing but the Python standard library.

One intake path: this module converts the **first sheet** of an .xlsx workbook
into ordinary CSV text, which then flows through ``backend/app/tables.py``
unchanged — same caps, same profiling, same honest skips as a hand-made CSV.

Why stdlib (``zipfile`` + ``xml.etree``) instead of openpyxl/pandas: the repo
ships no vendored third-party code, and a spreadsheet upload is I/O-bound
parsing, not a hot path — the fast-language rule in docs/MASTER_PLAN.md is
about compute-bound components, and the compute here is PyTorch's anyway.

Honest limits, stated up front (also in the FAQ):

* the **first sheet only** — save other sheets as their own files;
* formulas contribute the **cached value Excel last showed**, never a
  re-computation;
* date/time cells become **ISO text** (``2024-05-01``), never a silent Excel
  serial number that would poison a numeric column;
* booleans become ``TRUE``/``FALSE``; error cells (``#N/A`` …) become blank;
* old ``.xls`` files and password-protected workbooks are refused with
  instructions, not guessed at.
"""

import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from .tables import MAX_COLUMNS, MAX_ROWS

# Excel's leap-year bug is baked into the format: the epoch is 1899-12-30.
_EXCEL_EPOCH = datetime(1899, 12, 30)

# Built-in number-format ids that mean date/time (ECMA-376 + common practice).
_BUILTIN_DATE_FORMATS = set(range(14, 23)) | {45, 46, 47}

# Guard rails for entries we read whole (zip-bomb defence).
_MAX_ENTRY_BYTES = 32 * 1024 * 1024
_MAX_SHARED_STRINGS = 1_000_000


class XlsxError(ValueError):
    """Refusal with a sentence a beginner can act on."""


def _local(tag: str) -> str:
    """XML local name — workbooks use namespaces inconsistently in the wild."""
    return tag.split("}", 1)[-1]


def _cell_col(ref: str, fallback: int) -> int:
    """'C7' -> 2. Falls back to position order when the attribute is absent."""
    if not ref:
        return fallback
    col = 0
    for ch in ref:
        if ch.isalpha():
            col = col * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return max(0, col - 1) if col else fallback


def _read_entry(zf: zipfile.ZipFile, name: str) -> bytes:
    try:
        info = zf.getinfo(name)
    except KeyError:
        raise XlsxError(
            f"This .xlsx is missing its '{name}' part — the file looks incomplete "
            "or was written by a tool that does not follow the Excel format. "
            "Save it from Excel/LibreOffice as .xlsx, or export a .csv."
        ) from None
    if info.file_size > _MAX_ENTRY_BYTES:
        raise XlsxError(
            "One part of this workbook is over 32 MB uncompressed — that is not "
            "ordinary spreadsheet data. Save the sheet as .csv instead."
        )
    return zf.read(name)


def _sheet_first(zf: zipfile.ZipFile) -> Tuple[str, str]:
    """(sheet name, zip path) of the first sheet in workbook order."""
    try:
        workbook = ET.fromstring(_read_entry(zf, "xl/workbook.xml"))
    except ET.ParseError as exc:
        raise XlsxError(f"Could not read this workbook's index: {exc}. Re-save it as .xlsx.") from None
    sheets = []
    for el in workbook.iter():
        if _local(el.tag) == "sheet":
            rid = (el.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
                   or el.attrib.get("id") or "")
            sheets.append((el.attrib.get("name") or "Sheet1", rid))
    if not sheets:
        raise XlsxError("This workbook has no sheets in it. Re-save it from Excel or LibreOffice.")
    sheet_name, rid = sheets[0]

    target = "xl/worksheets/sheet1.xml"
    try:
        rels = ET.fromstring(_read_entry(zf, "xl/_rels/workbook.xml.rels"))
        for el in rels.iter():
            if _local(el.tag) == "Relationship" and el.attrib.get("Id") == rid:
                t = el.attrib.get("Target") or ""
                target = t.lstrip("/") if t.startswith("/") else ("xl/" + t.lstrip("./"))
                break
    except XlsxError:
        pass  # no rels — fall back to the conventional sheet path below
    if target not in zf.namelist():
        for candidate in sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/")):
            target = candidate
            break
    return sheet_name, target


def _shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings: List[str] = []
    try:
        with zf.open("xl/sharedStrings.xml") as fh:
            for _event, el in ET.iterparse(fh, events=("end",)):
                if _local(el.tag) == "si":
                    # join every <t> so rich-text runs (bold mid-word) stay one cell
                    strings.append("".join(t.text or "" for t in el.iter()
                                           if _local(t.tag) == "t"))
                    el.clear()
                if len(strings) > _MAX_SHARED_STRINGS:
                    raise XlsxError(
                        "This workbook has more than a million distinct text cells — "
                        "that is not ordinary spreadsheet data. Save the sheet as .csv."
                    )
    except ET.ParseError as exc:
        raise XlsxError(
            f"Could not read this workbook's text table: {exc}. Save the sheet as .csv."
        ) from None
    return strings


def _looks_like_date_format(code: str) -> bool:
    """True when a custom format code means a date/time, not a number."""
    # strip quoted literals, [color/condition] sections, and backslash escapes
    stripped = re.sub(r'"[^"]*"', "", code)
    stripped = re.sub(r"\[[^\]]*\]", "", stripped)
    stripped = re.sub(r"\\.", "", stripped)
    stripped = stripped.split(";")[0]
    return bool(re.search(r"[dmyhs]", stripped, re.IGNORECASE))


def _date_style_indexes(zf: zipfile.ZipFile) -> set:
    """Style indexes whose number format means date or time."""
    if "xl/styles.xml" not in zf.namelist():
        return set()
    try:
        root = ET.fromstring(_read_entry(zf, "xl/styles.xml"))
    except ET.ParseError:
        return set()
    custom: Dict[int, str] = {}
    for el in root.iter():
        if _local(el.tag) == "numFmt":
            try:
                custom[int(el.attrib.get("numFmtId") or -1)] = el.attrib.get("formatCode") or ""
            except ValueError:
                continue
    cell_xfs = None
    for el in root.iter():
        if _local(el.tag) == "cellXfs":
            cell_xfs = el
            break
    if cell_xfs is None:
        return set()
    dates = set()
    for index, xf in enumerate(cell_xfs):
        if _local(xf.tag) != "xf":
            continue
        try:
            fmt_id = int(xf.attrib.get("numFmtId") or 0)
        except ValueError:
            continue
        if fmt_id in _BUILTIN_DATE_FORMATS:
            dates.add(index)
        elif fmt_id in custom and _looks_like_date_format(custom[fmt_id]):
            dates.add(index)
    return dates


def _serial_to_text(raw: str) -> Optional[str]:
    try:
        serial = float(raw)
    except ValueError:
        return None
    if serial < 0 or serial > 2_958_465:  # year 9999 — anything else is not a date
        return None
    if serial == 60:
        return "1900-02-29"  # Excel's phantom leap day — display it as Excel does
    # Excel counts serial 1 as 1900-01-01 but also believes 1900 was a leap
    # year, so everything below serial 61 sits one day later than a naive
    # 1899-12-30 base; match what the user sees in Excel, exactly.
    base = datetime(1899, 12, 31) if serial < 61 else _EXCEL_EPOCH
    moment = base + timedelta(days=serial)
    if serial == int(serial):
        return moment.date().isoformat()
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _inline_string(cell: ET.Element) -> str:
    return "".join(t.text or "" for t in cell.iter() if _local(t.tag) == "t")


def convert_xlsx_to_csv(src_path: str, dst_path: str,
                        max_rows: int = MAX_ROWS, max_columns: int = MAX_COLUMNS) -> Dict[str, Any]:
    """Convert the workbook's first sheet to a CSV file. Returns a stats dict."""
    if not zipfile.is_zipfile(src_path):
        raise XlsxError(
            "That file is not an .xlsx workbook. Old-style .xls files and "
            "password-protected workbooks cannot be read here — open the file "
            "and 'Save As' → 'Excel Workbook (.xlsx)' or 'CSV (comma delimited)'."
        )
    try:
        zf = zipfile.ZipFile(src_path)
    except zipfile.BadZipFile as exc:
        raise XlsxError(
            f"That file is not a readable .xlsx workbook ({exc}). Save it as .xlsx or .csv."
        ) from None

    with zf:
        sheet_name, sheet_path = _sheet_first(zf)
        shared = _shared_strings(zf)
        date_styles = _date_style_indexes(zf)

        header: Optional[List[str]] = None
        rows_written = 0
        date_cells = 0
        error_cells = 0
        formula_cells = 0
        empty_rows = 0

        try:
            sheet_fh = zf.open(sheet_path)
        except KeyError:
            raise XlsxError("This workbook has no sheet data in it. Re-save it from Excel.") from None

        with sheet_fh as fh, open(dst_path, "w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            for _event, el in ET.iterparse(fh, events=("end",)):
                if _local(el.tag) != "row":
                    continue
                cells: Dict[int, str] = {}
                for cell in el:
                    if _local(cell.tag) != "c":
                        continue
                    col = _cell_col(cell.attrib.get("r") or "", len(cells))
                    ctype = cell.attrib.get("t") or ""
                    style = cell.attrib.get("s")
                    value: Optional[str] = None
                    if ctype == "inlineStr":
                        value = _inline_string(cell)
                    else:
                        v = None
                        has_formula = False
                        for child in cell:
                            n = _local(child.tag)
                            if n == "v":
                                v = child.text
                            elif n == "f":
                                has_formula = True
                        if has_formula:
                            formula_cells += 1
                        if v is None:
                            value = ""
                        elif ctype == "s":
                            try:
                                value = shared[int(v)]
                            except (ValueError, IndexError):
                                value = ""
                        elif ctype == "b":
                            value = "TRUE" if v.strip() in ("1", "true", "TRUE") else "FALSE"
                        elif ctype == "e":
                            error_cells += 1
                            value = ""
                        elif ctype == "str":
                            value = v or ""
                        else:
                            value = v or ""
                            if style is not None and style.isdigit() and int(style) in date_styles:
                                as_date = _serial_to_text(value)
                                if as_date is not None:
                                    value = as_date
                                    date_cells += 1
                    cells[col] = value if value is not None else ""
                if not cells:
                    el.clear()
                    continue
                if header is None:
                    width = max(cells) + 1
                    row_values = [cells.get(i, "") for i in range(width)]
                    if not any(str(v).strip() for v in row_values):
                        # styled-but-blank leading row (Excel does this) — not a header
                        empty_rows += 1
                        el.clear()
                        continue
                    if width < 2:
                        raise XlsxError(
                            "The first row of that sheet has fewer than two columns — "
                            "a spreadsheet needs something to learn from, and an answer."
                        )
                    if width > max_columns:
                        raise XlsxError(
                            f"That sheet has {width} columns — the limit is {max_columns}."
                        )
                    header = row_values
                    writer.writerow(header)
                    el.clear()
                    continue
                width = len(header)
                if rows_written >= max_rows:
                    raise XlsxError(
                        f"That sheet has more than {max_rows:,} rows — trim it or split "
                        "it into several files."
                    )
                if len(cells) > width:
                    # genuinely wider than the header: keep every cell and let the
                    # CSV pipeline count it as a width mismatch (honest skip)
                    row = [cells.get(i, "") for i in range(max(cells) + 1)]
                else:
                    row = [cells.get(i, "") for i in range(width)]
                if not any(str(c).strip() for c in row):
                    empty_rows += 1
                    el.clear()
                    continue
                writer.writerow(row)
                rows_written += 1
                el.clear()

    if header is None:
        raise XlsxError(
            "That sheet has no data in it. If the workbook opens elsewhere, "
            "save the sheet as .csv and upload that."
        )
    if rows_written < 2:
        raise XlsxError("That sheet has a header but fewer than 2 data rows — add more rows and try again.")

    notes = [f"read the first sheet '{sheet_name}'"]
    if date_cells:
        notes.append(f"{date_cells} date/time cell(s) kept as text (never as Excel's internal numbers)")
    if formula_cells:
        notes.append(f"{formula_cells} formula cell(s) used their last saved value")
    if error_cells:
        notes.append(f"{error_cells} error cell(s) (like #N/A) treated as blank")
    if empty_rows:
        notes.append(f"skipped {empty_rows} empty row(s)")
    return {"sheet": sheet_name, "rows": rows_written, "columns": len(header or []),
            "dateCells": date_cells, "formulaCells": formula_cells,
            "errorCells": error_cells, "notes": notes}
