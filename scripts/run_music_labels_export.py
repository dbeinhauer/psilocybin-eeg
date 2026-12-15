"""Export the hand-labelled music events from the original spreadsheets to CSV.

**Step 0 of the psilo_music pipeline.** The labellers' spreadsheets live in
``data/events/psilo_music/original_music_annotation/`` (column A: event time in ms on
the audio file's own clock, column B: the label text, no header). Everything
downstream reads the CSVs this script writes instead,
``data/events/psilo_music/events_<MusicType>.csv``
(:meth:`~src.definitions.constants.ProjectPaths.get_music_labels_path`):

* the preprocessing coarse crop locates the music on the TAG channel from them;
* the time alignment checks the music margins against them and places them on the
  shared clock (``<Condition>_<MusicType>.music_events.csv``).

The times are copied exactly as the spreadsheet stores them. Each CSV is checked with
:func:`~src.preprocessing.music_labels.load_music_labels` before it replaces the
previous one, so a label the pipeline cannot classify, or times out of order, stop the
export and leave the old file in place.

The spreadsheets are read with the standard library: ``openpyxl`` is in neither the
conda env nor the job container.

Rerun this whenever a spreadsheet changes, then rerun the time alignment
(``run_time_alignment.pbs``) to rewrite the placed events. A change that moves the
first or last beat also changes the coarse crop, so preprocessing has to be rerun too.

Examples::

    python scripts/run_music_labels_export.py
    python scripts/run_music_labels_export.py --music_type PSYTRANCE --dry_run
"""

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.definitions.constants import ProjectPaths  # noqa: E402
from src.definitions.fields import MusicTypeVariants  # noqa: E402
from src.preprocessing.music_labels import (  # noqa: E402
    FILE_LABEL_COLUMN,
    FILE_TIME_COLUMN,
    KIND_COLUMN,
    load_music_labels,
)

_XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _xlsx_column(ref: str) -> int:
    """Zero-based column index of a cell reference (``"B12"`` -> 1)."""
    index = 0
    for ch in re.match(r"[A-Z]+", ref).group():
        index = index * 26 + ord(ch) - ord("A") + 1
    return index - 1


def read_xlsx_first_sheet(path: Path) -> list[dict[int, str]]:
    """The cell values of an ``.xlsx`` file's first sheet, one dict per row.

    Shared strings and plain values only; a formula is read as its cached value.
    That is all the label spreadsheets hold.

    :param path: The workbook.
    :return: Per non-empty row, column index (0 = A) -> cell text.
    """
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", _XLSX_NS):
                texts = si.iter(f"{{{_XLSX_NS['m']}}}t")
                shared.append("".join(t.text or "" for t in texts))
        sheet = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.iter(f"{{{_XLSX_NS['m']}}}row"):
        cells: dict[int, str] = {}
        for cell in row.findall("m:c", _XLSX_NS):
            value = cell.find("m:v", _XLSX_NS)
            if value is None or value.text is None:
                continue
            text = value.text
            if cell.get("t") == "s":
                text = shared[int(text)]
            cells[_xlsx_column(cell.get("r"))] = text
        if cells:
            rows.append(cells)
    return rows


def spreadsheet_to_table(path: Path) -> pd.DataFrame:
    """The ``time_ms`` / ``label`` table of one spreadsheet.

    :raises ValueError: If a row uses a column other than A and B.
    """
    rows = read_xlsx_first_sheet(path)
    extra = [i for i, row in enumerate(rows, start=1) if set(row) - {0, 1}]
    if extra:
        raise ValueError(
            f"{path}: row(s) {extra[:5]} hold cells beyond columns A and B; the label "
            "sheet should hold only the time (ms) and the label."
        )
    return pd.DataFrame(
        {
            FILE_TIME_COLUMN: [row.get(0, "") for row in rows],
            FILE_LABEL_COLUMN: [row.get(1, "") for row in rows],
        },
        dtype=str,
    )


def export(music_type: MusicTypeVariants, *, dry_run: bool = False) -> pd.DataFrame:
    """Write one piece's label CSV, after checking that the pipeline can read it.

    :return: The exported table.
    :raises ValueError: If the pipeline cannot read the table; the previous CSV is
        then left untouched.
    """
    source = ProjectPaths.get_music_annotation_source_path(music_type)
    target = ProjectPaths.get_music_labels_path(music_type)
    table = spreadsheet_to_table(source)
    tmp = target.with_name(target.name + ".tmp")
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(tmp, index=False, encoding="utf-8")
    try:
        events = load_music_labels(music_type, tmp)
    except Exception:
        tmp.unlink()
        raise
    if dry_run:
        tmp.unlink()
    else:
        os.replace(tmp, target)
    counts = events[KIND_COLUMN].value_counts().to_dict()
    action = "would write" if dry_run else "wrote"
    print(f"{music_type.value}: {source.name} -> {action} {target} ({len(table)} rows)")
    print(f"    {len(events)} events: {counts}")
    return table


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export the music label spreadsheets to "
            "data/events/psilo_music/events_<MusicType>.csv."
        )
    )
    music_types = list(ProjectPaths.MUSIC_ANNOTATION_SOURCE_FILENAMES)
    parser.add_argument(
        "--music_type",
        nargs="+",
        default=[mt.value for mt in music_types],
        choices=[mt.value for mt in music_types],
        help="Pieces to export (default: all).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Read and check the spreadsheets, but write nothing.",
    )
    return parser


def run(args: argparse.Namespace) -> None:
    for value in args.music_type:
        export(MusicTypeVariants(value), dry_run=args.dry_run)


def main(argv: list[str] | None = None) -> None:
    run(_build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    main()
