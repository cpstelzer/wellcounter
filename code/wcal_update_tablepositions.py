# -*- coding: utf-8 -*-
"""
Created on Mon Jul 17 10:48:59 2023

@author: Stelzer Lab

Adds the corrections measured by wcal_center_wells5.py to the positions that
were visited when the images were taken, and writes the drift-compensated
origins file (well 6 of each plate) used by wcal_calculate_all_wellpositions.py.

The corrections are relative to the visited positions, so the base must be
those positions. Two ways to give it:
  --origins CSV         a positions file (default: wellpositions_origins.csv).
                        Right for calibration runs over wellpositions_all.csv, whose
                        well-6 rows are wellpositions_origins.csv (rounded to 2 decimals).
                        If calibration_log.csv is in the folder, this is checked.
  --base-from-log LOG   take the visited positions from the run log in the folder,
                        e.g. quick_log.csv of a quick-check run. Use this to refine
                        the current compensation from a quick-check run.

Usage:
    python wcal_update_tablepositions.py [folder] [--origins CSV | --base-from-log LOG]
                                         [--output CSV] [--allow-missing]

Without a folder, paths.output_folder_base from wc_record_config.yaml is used.
"""

import argparse
import csv
import os
import shutil
from datetime import datetime

import yaml

RECORD_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wc_record_config.yaml")

# Defaults (used when wc_record_config.yaml does not say otherwise)
DEFAULT_ORIGINS = "C:/CodeLab/wellcounter/code/wellpositions_origins.csv"
DEFAULT_OUTPUT = "C:/CodeLab/wellcounter/code/wellpositions_origins_driftcompensated.csv"
DEFAULT_LOG_FILENAME = "calibration_log.csv"

# The plate origin is well 6 (see wcal_calculate_all_wellpositions.py)
ORIGIN_WELL = 6

# Visited and base positions closer than this (cm) count as the same position
POSITION_TOLERANCE = 0.0005


def load_record_config():
    try:
        with open(RECORD_CONFIG, "r") as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        print(f"Note: could not read {RECORD_CONFIG} ({e}), using built-in defaults.")
        return {}


def key(plate, well):
    return int(plate), int(well)


def read_origins(path):
    """Rows of [plate, well, originX, originY] (header skipped)."""
    with open(path, "r") as origins_file:
        origins_reader = csv.reader(origins_file)
        next(origins_reader)  # Skip the header row
        return [row for row in origins_reader if row]


def read_visited(log_path):
    """{(plate, well): (X, Y, positions_file)} for every successful entry of a run log (last one wins)."""
    visited = {}
    with open(log_path, "r", newline="") as log_file:
        for row in csv.DictReader(log_file):
            if row.get("status") == "success":
                visited[key(row["plate"], row["well"])] = (row["X"], row["Y"], row["positions_file"])
    return visited


def origins_from_log(log_path):
    """Base rows [plate, well, X, Y] for the origin well, as visited in the run."""
    visited = read_visited(log_path)
    rows = [[str(plate), str(well), x, y] for (plate, well), (x, y, _) in sorted(visited.items())
            if well == ORIGIN_WELL]
    if not rows:
        raise SystemExit(f"No successful well-{ORIGIN_WELL} entries in {log_path}.")
    return rows


def read_corrections(path):
    """{(plate, well): (correctX, correctY)} for every detected circle."""
    corrections = {}
    duplicates = set()
    with open(path, "r", newline="") as results_file:
        for row in csv.DictReader(results_file):
            if row["detectionStatus"] != "Detected":
                continue
            k = key(row["plate"], row["well"])
            if k in corrections:
                duplicates.add(k)
            corrections[k] = (float(row["correctX"]), float(row["correctY"]))
    if duplicates:
        raise SystemExit("Several results for the same well in " + path + ": "
                         + ", ".join(f"plate {p} well {w}" for p, w in sorted(duplicates))
                         + ". Re-run wcal_center_wells5.py on a folder with one calibration set.")
    return corrections


def same_position(visited, base):
    """True if visited equals base, or base rounded to 2 decimals (as in wellpositions_all*.csv)."""
    return min(abs(visited - base), abs(visited - round(base, 2))) <= POSITION_TOLERANCE


def check_visited_positions(log_path, origins):
    """Stop if the calibration run visited other positions than the base file holds."""
    if not os.path.isfile(log_path):
        print(f"Note: {log_path} not found, so it cannot be checked that the "
              "calibration run visited the positions in the base file.")
        return
    visited = read_visited(log_path)

    mismatches = []
    for plate, well, originX, originY in origins:
        v = visited.get(key(plate, well))
        if v and not (same_position(float(v[0]), float(originX)) and same_position(float(v[1]), float(originY))):
            mismatches.append(f"plate {plate} well {well}: visited {v[0]}, {v[1]} ({v[2]}), "
                              f"base file {originX}, {originY}")
    if mismatches:
        raise SystemExit("The calibration run visited other positions than the base file holds:\n  "
                         + "\n  ".join(mismatches[:10])
                         + ("\n  ..." if len(mismatches) > 10 else "")
                         + "\nThe corrections are relative to the visited positions. "
                           "Use --origins with the matching base file, or --base-from-log.")
    print(f"Checked against {os.path.basename(log_path)}: visited positions match the base file.")


if __name__ == "__main__":
    config = load_record_config()
    calibration_config = config.get("calibration") or {}

    parser = argparse.ArgumentParser(description="Write drift-compensated well origins from calibration results.")
    parser.add_argument("folder", nargs="?",
                        help="Folder with circle_detection_results.csv "
                             "(default: paths.output_folder_base in wc_record_config.yaml)")
    base = parser.add_mutually_exclusive_group()
    base.add_argument("--origins", default=DEFAULT_ORIGINS,
                      help=f"Base positions file (default: {DEFAULT_ORIGINS})")
    base.add_argument("--base-from-log", metavar="LOG",
                      help="Use the positions visited in this run log as base "
                           "(file name in the folder, e.g. quick_log.csv, or a path)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help=f"Drift-compensated origins file to write (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Write the output even if some positions have no detected circle "
                             "(those positions are left out of the output)")
    args = parser.parse_args()

    folder = args.folder or (config.get("paths") or {}).get("output_folder_base")
    if not folder:
        raise SystemExit("No folder given, and paths.output_folder_base is not set in wc_record_config.yaml.")

    # Path to the input files
    results_file_path = os.path.join(folder, "circle_detection_results.csv")

    # Path to the output file
    output_file_path = args.output

    if args.base_from_log:
        base_log_path = args.base_from_log if os.path.isabs(args.base_from_log) \
            else os.path.join(folder, args.base_from_log)
        print(f"Base positions: visited in {base_log_path}")
        print(f"Corrections:    {results_file_path}")
        origins_data = origins_from_log(base_log_path)
        corrections = read_corrections(results_file_path)
    else:
        print(f"Base positions: {args.origins}")
        print(f"Corrections:    {results_file_path}")
        origins_data = read_origins(args.origins)
        corrections = read_corrections(results_file_path)
        log_file_path = os.path.join(folder, calibration_config.get("log_filename") or DEFAULT_LOG_FILENAME)
        check_visited_positions(log_file_path, origins_data)

    # Perform calculations and generate new data
    new_data = [["plate", "well", "originX", "originY"]]  # Header row
    missing = []
    for plate, well, originX, originY in origins_data:
        correction = corrections.get(key(plate, well))
        if correction is None:
            missing.append(f"plate {plate} well {well}")
            continue
        correctX, correctY = correction
        new_originX = "{:.3f}".format(float(originX) + correctX)
        new_originY = "{:.3f}".format(float(originY) + correctY)
        new_data.append([plate, well, new_originX, new_originY])

    if missing:
        message = f"No detected circle for {len(missing)} position(s): {', '.join(missing)}"
        if not args.allow_missing:
            raise SystemExit(message + "\nNothing was written. Re-take those images, "
                                       "or use --allow-missing to leave them out of the output.")
        print("WARNING: " + message + " - left out of the output.")

    # Keep a copy of the file that is about to be replaced
    if os.path.exists(output_file_path):
        stem, ext = os.path.splitext(output_file_path)
        backup_path = f"{stem}_backup_{datetime.now().strftime('%Y%m%d-%H%M%S')}{ext}"
        shutil.copy2(output_file_path, backup_path)
        print(f"Previous file backed up to: {backup_path}")

    # Write new data to the output file
    with open(output_file_path, 'w', newline='') as output_file:
        output_writer = csv.writer(output_file)
        output_writer.writerows(new_data)

    print(f"{len(new_data) - 1} positions written to: {output_file_path}")
    print("Next step: wcal_calculate_all_wellpositions.py")
