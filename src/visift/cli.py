"""
Command line: visift analyze PATH [options]

    visift analyze data.csv --target churned --top 10 --html report.html
    visift analyze --sample penguins --json penguins.json
    curl -s https://example.com/data.csv | visift analyze - --top 5
    visift samples
    visift --version

Files load through visift.io.load_table (encodings, delimiters, Excel, the
same friendly errors as the app). Exit codes: 0 ok, 1 the file could not be
read, 2 usage error (including a --json or --html path that can't be written).
"""

import argparse
import json
import os
import shutil
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import visift
from visift.api import Recommendations, _wrap, write_report
from visift.datasets import SAMPLES, load_sample
from visift.io import UploadError, load_table
from visift.pipeline import analyze
from visift.row_usage import RowUsage
from visift.semantic_types import OVERRIDE_TYPES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visift", description="Rank the charts worth looking at first in a table."
    )
    parser.add_argument(
        "--version", action="version", version=f"visift {visift.__version__}"
    )
    commands = parser.add_subparsers(dest="command", metavar="command")

    commands.add_parser(
        "samples",
        help="list the bundled sample datasets",
        description="List the sample datasets bundled with Visift.",
    )

    run = commands.add_parser(
        "analyze",
        help="rank charts for a CSV, Excel, JSON or Parquet file, or stdin",
        description="Rank the charts worth looking at first in a table.",
    )
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "path",
        nargs="?",
        help="a .csv, .tsv, .txt, .xlsx, .json, .jsonl or .parquet file, or - for stdin",
    )
    source.add_argument(
        "--sample",
        choices=sorted(SAMPLES),
        help="use a bundled sample dataset (its outcome is preselected)",
    )
    run.add_argument("--target", metavar="COL", help="outcome column to explain")
    run.add_argument(
        "--no-target",
        action="store_true",
        help="with --sample: ignore the sample's preselected outcome",
    )
    run.add_argument(
        "--top", type=int, default=10, metavar="N", help="charts to list (default 10)"
    )
    run.add_argument("--html", metavar="OUT.html", help="write the HTML report")
    run.add_argument(
        "--json",
        metavar="OUT.json",
        help="write recommendations as JSON ('-' = stdout)",
    )
    run.add_argument("--sheet", metavar="NAME", help="Excel sheet to read")
    run.add_argument(
        "--type",
        action="append",
        default=[],
        metavar="COL=TYPE",
        help="override a column's inferred type (repeatable), e.g. zip=categorical; "
        f"types: {', '.join(OVERRIDE_TYPES)}",
    )
    run.add_argument(
        "--jobs", type=int, default=1, metavar="N", help="worker processes (default 1)"
    )
    run.add_argument(
        "--no-paradoxes",
        action="store_true",
        help="don't list Simpson's paradox findings",
    )
    return parser


def _load(args: argparse.Namespace) -> tuple[Any, str, list[str], str | None]:
    """(DataFrame, source name, loader notices, default target)."""

    if args.sample:
        sample = SAMPLES[args.sample]
        return load_sample(args.sample), sample.file, [], sample.outcome

    if args.path == "-":  # a table piped on stdin; the delimiter is sniffed
        data = sys.stdin.buffer.read()
        table = load_table(data, "stdin.csv", sheet=args.sheet)
        return table["df"], "stdin.csv", table["notices"], None

    path = Path(args.path)

    try:
        data = path.read_bytes()
    except OSError as error:
        raise UploadError(
            f"Could not read {path}.", hint="Check the path.", detail=str(error)
        ) from error

    table = load_table(data, path.name, sheet=args.sheet)
    return table["df"], path.name, table["notices"], None


def _table(recs: Recommendations, out: TextIO) -> None:
    width = shutil.get_terminal_size((100, 20)).columns
    header = f"{'#':>3}  {'score':>5}  {'band':<9}  {'chart':<11}  {'x':<18}  {'y':<18}"
    print(header, file=out)
    print("-" * min(width, len(header) + 2), file=out)
    indent = " " * 5

    for r in recs:
        star = "*" if r.driver else " "
        print(
            f"{r.rank:>3}{star} {r.score:>5.1f}  {r.band:<9}  {r.chart_name:<11}  "
            f"{_cut(r.x, 18):<18}  {_cut(r.y or '', 18):<18}",
            file=out,
        )
        for line in textwrap.wrap(r.takeaway, max(40, width - len(indent))):
            print(indent + line, file=out)
        _print_rows(r.row_usage, indent, width, out)


def _cut(text: str, size: int) -> str:
    return text if len(text) <= size else text[: size - 1] + "…"


def _print_report(
    recs: Recommendations, source: str, notices: list[str], args: argparse.Namespace
) -> None:
    out = sys.stdout
    profile = recs.analysis["profile"]
    print(
        f"{source}: {profile['rows']:,} rows, {profile['columns']} columns, "
        f"{len(recs.analysis['candidates'])} chart candidates",
        file=out,
    )
    for notice in notices:
        print(f"note: {notice}", file=out)

    if recs.target:
        drivers = sum(r.driver for r in recs)
        print(
            f"Outcome: {recs.target} ({drivers} of the top {len(recs)} are drivers, "
            "marked *)",
            file=out,
        )

    print("\nKey findings:", file=out)
    for finding in recs.summary:
        for i, line in enumerate(textwrap.wrap(finding, 96)):
            print(("  - " if i == 0 else "    ") + line, file=out)
    print(file=out)

    if recs:
        _table(recs, out)
    else:
        print("No recommendations.", file=out)

    if recs.distributions:
        print(
            "\nDistributions (one chart per column, in file order; not scored):",
            file=out,
        )
        width = shutil.get_terminal_size((100, 20)).columns
        for d in recs.distributions:
            print(f"  {d.title} ({d.chart_name.lower()})", file=out)
            for line in textwrap.wrap(d.takeaway, max(40, width - 4)):
                print("    " + line, file=out)
            _print_rows(d.row_usage, "    ", width, out)

    if recs.paradoxes and not args.no_paradoxes:
        print("\nWorth a closer look (Simpson's paradox):", file=out)
        for paradox in recs.paradoxes:
            print(
                f"  {paradox['x']} vs {paradox['y']} by {paradox['group']}: "
                f"{paradox['sentence']}",
                file=out,
            )

    if recs.notes:
        print("\nDataset notes (kept out of the ranking):", file=out)
        for note in recs.notes:
            print(f"  {' / '.join(note['columns'])}: {note['reason']}", file=out)


def _print_rows(usage: RowUsage, indent: str, width: int, out: TextIO) -> None:
    """The chart's row line, in brackets, under its takeaway."""

    text = f"[{usage.text()}]"
    for line in textwrap.wrap(text, max(40, width - len(indent))):
        print(indent + line, file=out)


def _write_json(recs: Recommendations, destination: str) -> None:
    payload = {
        "visift_version": visift.__version__,
        "source": recs.source_name,
        "notices": recs.notices,
        "target": recs.target,
        "recommendations": [r.to_dict() for r in recs],
        "distributions": [d.to_dict() for d in recs.distributions],
        "summary": recs.summary,
        "paradoxes": recs.paradoxes,
        "notes": recs.notes,
    }
    text = json.dumps(payload, indent=2, default=_json_default)

    if destination == "-":
        print(text)
    else:
        Path(destination).write_text(text + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _output_problem(path: str) -> str | None:
    """Why a report can't be written to path, or None (checked before analysis)."""

    target = Path(path)
    if target.is_dir():
        return f"{path} is a folder"
    if not target.parent.is_dir():
        return f"the folder {target.parent} does not exist"
    return None


def _write(write: Callable[[], object], path: str) -> bool:
    """Run write; on failure say why and return False."""

    try:
        write()
    except OSError as error:
        print(
            f"visift: could not write {path}: {error.strerror or error}",
            file=sys.stderr,
        )
        return False
    return True


def _to_stdout(step: Callable[[], object]) -> None:
    """Run a step that prints to stdout. If the reader has gone away (as with
    `visift analyze data.csv | head`), stop printing quietly and carry on, so
    the --json and --html files are still written."""

    try:
        step()
        sys.stdout.flush()
    except BrokenPipeError:
        # Point stdout at /dev/null so later prints, and the flush at exit,
        # don't raise again.
        try:
            descriptor = sys.stdout.fileno()
        except (AttributeError, OSError, ValueError):  # not a real file
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, descriptor)
        os.close(devnull)


def _analyze(args: argparse.Namespace) -> int:
    if args.top < 1:
        print("visift: --top must be at least 1", file=sys.stderr)
        return 2

    # Find an unusable output path now, not after a long analysis.
    for option, path in (("--json", args.json), ("--html", args.html)):
        if path and path != "-":
            problem = _output_problem(path)
            if problem is not None:
                print(
                    f"visift: can't write {option} {path}: {problem}", file=sys.stderr
                )
                return 2

    try:
        df, source, notices, default_target = _load(args)
    except UploadError as error:
        print(f"visift: {error.message}", file=sys.stderr)
        if error.hint:
            print(f"hint: {error.hint}", file=sys.stderr)
        if error.sheet_names:
            print(f"sheets: {', '.join(error.sheet_names)}", file=sys.stderr)
        return 1

    target = None if args.no_target else (args.target or default_target)

    if target is not None and target not in df.columns:
        print(f"visift: no column named {target!r}", file=sys.stderr)
        print(f"columns: {', '.join(map(str, df.columns))}", file=sys.stderr)
        return 2

    types: dict[str, str] = {}
    for item in args.type:
        column, separator, semantic_type = item.partition("=")
        if not separator or not column or not semantic_type:
            print(f"visift: --type expects COL=TYPE, got {item!r}", file=sys.stderr)
            return 2
        types[column] = semantic_type

    try:
        analysis = analyze(df, target=target, types=types, n_jobs=args.jobs)
    except ValueError as error:  # a type override the column can't take
        print(f"visift: {error}", file=sys.stderr)
        return 2
    recs = _wrap(analysis, df, target, args.top, source)
    recs.notices = list(notices)

    if args.json == "-":
        _to_stdout(lambda: _write_json(recs, "-"))
    else:
        _to_stdout(lambda: _print_report(recs, source, notices, args))
        if args.json:
            if not _write(lambda: _write_json(recs, args.json), args.json):
                return 2
            _to_stdout(lambda: print(f"\nWrote {args.json}"))

    if args.html:
        if not _write(lambda: write_report(recs, args.html), args.html):
            return 2
        if args.json == "-":
            print(f"Wrote {args.html}", file=sys.stderr)
        else:
            _to_stdout(lambda: print(f"Wrote {args.html}"))

    return 0


def _list_samples() -> None:
    for name, sample in SAMPLES.items():
        outcome = sample.outcome or "-"
        print(f"{name:<10} {outcome:<10} {sample.description}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()

    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_:  # argparse exits 2 on usage errors, 0 on --version
        return int(exit_.code or 0)

    if args.command == "samples":
        _to_stdout(_list_samples)
        return 0

    if args.command != "analyze":
        parser.print_help()
        return 2

    return _analyze(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
