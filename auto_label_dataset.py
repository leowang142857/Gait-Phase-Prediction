#!/usr/bin/env python3

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "dataset" / "raw"
OUT_DIR = ROOT / "dataset" / "preprocessing"
OUT_FILE = OUT_DIR / "labeled_dataset.csv"

MIN_ACTIVE_FRAMES = 8
MIN_ZERO_FRAMES = 8
SENSOR_END = 18
FOREFOOT_END = 11
HEEL_START = 11
PITCH_INDEX = 18


def load_rows(path: Path) -> list[list[float]]:
    rows: list[list[float]] = []

    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            values = row[1:] if row and ":" in row[0] else row
            rows.append([0.0 if value == "" else float(value) for value in values])

    return rows


def split_runs(flags: list[bool], target: bool) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None

    for index, flag in enumerate(flags):
        if flag == target and start is None:
            start = index
        elif flag != target and start is not None:
            runs.append((start, index - 1))
            start = None

    if start is not None:
        runs.append((start, len(flags) - 1))

    return runs


def trim_rows(rows: list[list[float]]) -> list[list[float]]:
    active_flags = [any(value != 0 for value in row[:SENSOR_END]) for row in rows]
    active_runs = split_runs(active_flags, True)
    zero_runs = split_runs(active_flags, False)

    start = active_runs[0][0]
    for run_start, run_end in active_runs:
        previous_zero_runs = [run for run in zero_runs if run[1] < run_start]
        run_length = run_end - run_start + 1

        if (
            run_length >= MIN_ACTIVE_FRAMES
            and previous_zero_runs
            and previous_zero_runs[-1][1] - previous_zero_runs[-1][0] + 1 >= MIN_ZERO_FRAMES
        ):
            start = run_start
            break

    end = active_runs[-1][1]
    for run_start, run_end in reversed(active_runs):
        next_zero_runs = [run for run in zero_runs if run[0] > run_end]
        run_length = run_end - run_start + 1

        if (
            run_length >= MIN_ACTIVE_FRAMES
            and next_zero_runs
            and next_zero_runs[0][1] - next_zero_runs[0][0] + 1 >= MIN_ZERO_FRAMES
        ):
            end = run_end
            break

    return rows[start : end + 1]


def label_active_segment(rows: list[list[float]]) -> list[int]:
    forefoot_sums = [sum(row[:FOREFOOT_END]) for row in rows]
    heel_sums = [sum(row[HEEL_START:SENSOR_END]) for row in rows]
    first_forefoot_index = next(
        (index for index, value in enumerate(forefoot_sums) if value > 0),
        len(rows),
    )

    if first_forefoot_index == len(rows):
        return [0] * len(rows)

    heel_peak_index = max(
        range(first_forefoot_index, len(rows)),
        key=lambda index: heel_sums[index],
    )
    heel_off_index = next(
        (
            index
            for index in range(heel_peak_index + 1, len(rows))
            if heel_sums[index] == 0 and forefoot_sums[index] > 0
        ),
        len(rows),
    )

    labels: list[int] = []
    for index in range(len(rows)):
        if index < first_forefoot_index:
            labels.append(0)
        elif index <= heel_peak_index:
            labels.append(1)
        elif index < heel_off_index:
            labels.append(2)
        else:
            labels.append(3)

    return labels


def label_zero_segment(rows: list[list[float]]) -> list[int]:
    pitch_values = [row[PITCH_INDEX] for row in rows]

    if min(pitch_values) <= 0 <= max(pitch_values):
        split_index = min(
            range(len(rows)),
            key=lambda index: abs(pitch_values[index]),
        )
    else:
        split_index = (len(rows) - 1) // 2

    return [4 if index <= split_index else 5 for index in range(len(rows))]


def label_rows(rows: list[list[float]]) -> list[int]:
    active_flags = [any(value != 0 for value in row[:SENSOR_END]) for row in rows]
    labels: list[int] = []
    start = 0

    while start < len(rows):
        end = start
        while end + 1 < len(rows) and active_flags[end + 1] == active_flags[start]:
            end += 1

        segment = rows[start : end + 1]
        if active_flags[start]:
            labels.extend(label_active_segment(segment))
        else:
            labels.extend(label_zero_segment(segment))

        start = end + 1

    return labels


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    merged_rows: list[list[float | int]] = []
    source_files = sorted(RAW_DIR.glob("*.csv"), key=lambda path: int(path.stem))

    for path in source_files:
        trimmed_rows = trim_rows(load_rows(path))
        labels = label_rows(trimmed_rows)
        merged_rows.extend([row + [label] for row, label in zip(trimmed_rows, labels)])

    with OUT_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(merged_rows)

    print(f"已生成: {OUT_FILE}")
    print(f"总行数: {len(merged_rows)}")


if __name__ == "__main__":
    main()
