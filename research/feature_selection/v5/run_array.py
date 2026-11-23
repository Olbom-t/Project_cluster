"""Run the research protocol on a new, already audited precinct count table."""

import argparse
from pathlib import Path

import confirm
import discover
import sensitivity
from engine import read_file
from present import assemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    frame, counts, _, _ = read_file(args.table)
    if len(frame) // 3 <= 100 or counts.shape[1] < 3:
        parser.error(
            "Для данной сетки нужны более 100 контрольных УИК и не менее трёх вариантов."
        )
    if not frame.uik.is_unique or not frame.source_line.is_unique:
        parser.error(
            "Идентификаторы УИК и номера строк должны быть уникальны в массиве."
        )
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Укажите пустой или новый каталог для результатов исследования.")
    discover.run_file(args.table, args.output)
    confirm.run_file(args.table, args.output)
    sensitivity.run_file(args.table, args.output)
    assemble(args.table, args.output)


if __name__ == "__main__":
    main()
