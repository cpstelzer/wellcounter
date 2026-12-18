# -*- coding: utf-8 -*-
"""
Script: wc_analyze_experiment

This software is part of the following publication:
"Wellcounter: Automated High-Throughput Phenotyping for Aquatic Microinvertebrates"
Methods in Ecology and Evolution

The latest version can be found at https://github.com/cpstelzer/wellcounter

Description:
Analyzes all samples of a Wellcounter experiment, on a PC or on the HPC (there
one SLURM job per date, see start_wc_analyse.sh). Nothing is written into the
experiment's raw-data folder. Every analysis run gets its own folder:

    <analysis root>/<experiment>/<run name>/
        run_info.yml                              code version, settings, packages, command
        results/<experiment>_<date>_results.csv   one row per sample
        logs/<date>_progress.log                  one line per sample
        logs/<date>_errors.csv                    samples that failed or are missing
        samples/<sample>/                         images and tables (only with --images)

Usage:
    python wc_analyze_experiment.py EXPERIMENT_DIR [options]

    EXPERIMENT_DIR      Folder of the experiment, e.g. D:/wellcounter/popgrowth_20251022.
                        The sample folders (<date>_batch<B>_plate<P>_well<W>) may sit in
                        an image_sequences subfolder or directly in this folder.

Options:
    --dates D [D ...]   Dates to analyze (YYYYMMDD). Default: all dates found.
    --analysis-root DIR Default: $WELLCOUNTER_ANALYSIS_ROOT if set, otherwise a folder
                        "analysis" next to the experiment folder.
    --run-name NAME     Default: <today>_<git commit>. A run with an existing name
                        continues where it stopped (samples already in the results are
                        skipped), but only with the same code and settings.
    --treatments FILE   Default: the *treatments.csv in the experiment folder (optional;
                        without one, every sample folder is analyzed). It needs the
                        columns batch, plate and well, one row per well.
    --images MODE       none (default), all, or a number N: images for every N-th
                        sample of each date (for spot checks of large runs).

The analysis settings come from wellcounter_config.yml next to this script. Its
"outputs" section is not used here: --images decides which samples get images.
Step-by-step instructions for a PC and the HPC: experiment_analysis.md.

Example (local):
    python wc_analyze_experiment.py D:/wellcounter/popgrowth_20251022 --analysis-root C:/wellcounter/analysis --images 20

Author: Claus-Peter Stelzer
Date: 2025-02-07
Modification Date: 2026-12-18 (checks of the treatments file)
"""

import argparse
import datetime as dt
import gc
import hashlib
import os
import platform
import re
import subprocess
import sys
import time
import traceback

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_RE = re.compile(r"^(\d{8})_batch(\d+)_plate(\d+)_well(\d+)$")
CODE_FILES = [
    "wc_analyze_experiment.py",
    "wellcounter_config.py",
    "wellcounter_imaging_module.py",
    "wellcounter_male_module.py",
    "wellcounter_motion_module.py",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Analyze a Wellcounter experiment into a separate run folder.")
    parser.add_argument("experiment_dir", help="experiment folder with the sample folders (or an image_sequences subfolder)")
    parser.add_argument("--dates", nargs="+", help="dates to analyze (YYYYMMDD); default: all dates found")
    parser.add_argument("--analysis-root", help="folder that holds the run folders of all experiments")
    parser.add_argument("--run-name", help="name of the run folder; default: <today>_<git commit>")
    parser.add_argument("--treatments", help="treatments CSV; default: *treatments.csv in the experiment folder")
    parser.add_argument("--images", default="none", help="none, all, or N (images for every N-th sample of each date)")
    args = parser.parse_args(argv)

    args.experiment_dir = os.path.abspath(args.experiment_dir)
    if not os.path.isdir(args.experiment_dir):
        parser.error(f"experiment folder not found: {args.experiment_dir}")
    if args.analysis_root is None:
        args.analysis_root = os.environ.get("WELLCOUNTER_ANALYSIS_ROOT") or os.path.join(
            os.path.dirname(args.experiment_dir), "analysis")
    args.analysis_root = os.path.abspath(args.analysis_root)
    if args.treatments:
        args.treatments = os.path.abspath(args.treatments)
    if args.dates:
        bad = [d for d in args.dates if not re.fullmatch(r"\d{8}", d)]
        if bad:
            parser.error(f"dates must look like YYYYMMDD: {bad}")

    images = args.images.strip().lower()
    if images not in ("none", "all"):
        if not images.isdigit() or int(images) < 1:
            parser.error("--images must be none, all, or a positive number")
        images = int(images)
    args.images = images
    return args


# --- Samples ------------------------------------------------------------------

def find_data_dir(experiment_dir):
    sub = os.path.join(experiment_dir, "image_sequences")
    return sub if os.path.isdir(sub) else experiment_dir


def list_sample_folders(data_dir):
    """Return {date: {(batch, plate, well): folder name}} for all sample folders."""
    by_date = {}
    with os.scandir(data_dir) as entries:
        for entry in entries:
            match = SAMPLE_RE.match(entry.name)
            if match and entry.is_dir():
                date, batch, plate, well = match.groups()
                by_date.setdefault(date, {})[(int(batch), int(plate), int(well))] = entry.name
    return by_date


def find_treatments_file(experiment_dir, explicit=None):
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"Treatments file not found: {explicit}")
        return explicit
    matches = sorted(f for f in os.listdir(experiment_dir) if f.lower().endswith("treatments.csv"))
    if len(matches) > 1:
        raise SystemExit(f"Several treatment files in {experiment_dir}: {matches}. Choose one with --treatments.")
    return os.path.join(experiment_dir, matches[0]) if matches else None


KEY_COLUMNS = ["batch", "plate", "well"]


def read_treatments(path):
    """Read and check the treatments file; stop with a clear message if it cannot be used.

    Comma- or semicolon-separated (German Excel saves with semicolons), one row
    per well, whole numbers in batch, plate and well (column names in any case).
    A column named "date" is kept as "treatment_date": the date in the results
    always comes from the sample folders.
    """
    import pandas as pd

    name = os.path.basename(path)
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        header = handle.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    table = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    table.columns = [str(c).strip().lower() if str(c).strip().lower() in KEY_COLUMNS + ["date"] else str(c).strip()
                     for c in table.columns]

    missing = [c for c in KEY_COLUMNS if c not in table.columns]
    if missing:
        raise SystemExit(f"{name} lacks the columns {missing} (columns found: {list(table.columns)}).")

    problems = []
    for col in KEY_COLUMNS:
        values = pd.to_numeric(table[col].astype(str).str.strip(), errors="coerce")
        bad = values.isna() | (values != values.round())
        problems += [(i + 2, col, "empty" if pd.isna(table.at[i, col]) else f"'{table.at[i, col]}'")
                     for i in table.index[bad]]
        table[col] = values
    if problems:
        listed = ", ".join(f"row {row} {col} {value}" for row, col, value in sorted(problems)[:10])
        raise SystemExit(f"{name}: batch, plate and well must be whole numbers in every row (row 1 = header). "
                         f"Problems: {listed}{' ...' if len(problems) > 10 else ''}")
    table[KEY_COLUMNS] = table[KEY_COLUMNS].astype(int)

    duplicated = table[table.duplicated(KEY_COLUMNS, keep=False)]
    if not duplicated.empty:
        wells = sorted(set(map(tuple, duplicated[KEY_COLUMNS].to_numpy().tolist())))
        listed = ", ".join(f"batch {b} plate {p} well {w}" for b, p, w in wells[:10])
        raise SystemExit(f"{name}: wells listed more than once: {listed}{' ...' if len(wells) > 10 else ''}")

    if "date" in table.columns:
        print(f"Note: column 'date' of {name} is saved as 'treatment_date'; "
              "the date in the results comes from the sample folders.")
        table = table.rename(columns={"date": "treatment_date"})
    return table


def samples_for_date(date, folders, treatments):
    """List of (metadata dict, folder name or None) in analysis order."""
    samples = []
    if treatments is None:
        for (batch, plate, well) in sorted(folders):
            samples.append(({"date": date, "batch": batch, "plate": plate, "well": well},
                            folders[(batch, plate, well)]))
        return samples
    for row in treatments.to_dict("records"):
        key = (int(row["batch"]), int(row["plate"]), int(row["well"]))
        meta = {"date": date, "batch": key[0], "plate": key[1], "well": key[2]}
        meta.update({k: v for k, v in row.items() if k not in ("batch", "plate", "well")})
        samples.append((meta, folders.get(key)))
    return samples


def wants_images(images, position):
    if images == "all":
        return True
    if images == "none":
        return False
    return position % images == 0


# --- Run folder and run_info.yml ------------------------------------------------

def code_identity():
    """Git commit (if available) and a hash of the analysis code that also works on copies."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        with open(os.path.join(CODE_DIR, name), "rb") as handle:
            digest.update(name.encode() + b"\0" + handle.read().replace(b"\r\n", b"\n"))
    info = {"dir": CODE_DIR, "hash": digest.hexdigest()[:16], "git_commit": None, "git_uncommitted_changes": None}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=CODE_DIR, text=True, stderr=subprocess.DEVNULL).strip()
        changed = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", *CODE_FILES, "wellcounter_config.yml"],
                                  cwd=CODE_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        info["git_uncommitted_changes"] = changed != 0
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


def package_versions():
    import cv2, numpy, pandas, scipy, skimage, sklearn  # noqa: E401
    return {"python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": numpy.__version__,
            "pandas": pandas.__version__, "scipy": scipy.__version__, "scikit-image": skimage.__version__,
            "scikit-learn": sklearn.__version__}


def claim_run_folder(run_dir, info):
    """Create run_info.yml, or check that an existing run used the same code and settings.

    Parallel HPC jobs of one run share the folder; the first one writes the
    file, the others compare against it. This stops a run from mixing results
    made with different code or settings.
    """
    import yaml

    path = os.path.join(run_dir, "run_info.yml")
    try:
        with open(path, "x", encoding="utf-8") as handle:
            yaml.safe_dump(info, handle, sort_keys=False, allow_unicode=True)
        return
    except FileExistsError:
        pass

    existing = None
    for _ in range(20):  # another job may still be writing it
        try:
            with open(path, encoding="utf-8") as handle:
                existing = yaml.safe_load(handle)
            if isinstance(existing, dict) and "code" in existing and "config" in existing:
                break
        except yaml.YAMLError:
            pass
        time.sleep(0.5)
    else:
        raise SystemExit(f"Could not read {path}.")

    differences = []
    if existing["code"].get("hash") != info["code"]["hash"]:
        differences.append(f"code (hash {existing['code'].get('hash')} vs {info['code']['hash']})")
    if existing["config"] != info["config"]:
        differences.append("settings in wellcounter_config.yml")
    if differences:
        raise SystemExit(f"The run folder {run_dir} was started with different {' and '.join(differences)}. "
                         "Use a new --run-name for a new run.")
    print(f"Continuing run {info['run_name']} (same code and settings).")


# --- Analysis ---------------------------------------------------------------------

def append_row(path, row_df):
    import pandas as pd

    if os.path.exists(path):
        header = pd.read_csv(path, nrows=0).columns
        extra = [c for c in row_df.columns if c not in header]
        if extra:
            print(f"Warning: columns {extra} are not in {os.path.basename(path)} and are not saved.")
        row_df.reindex(columns=header).to_csv(path, mode="a", index=False, header=False)
    else:
        row_df.to_csv(path, index=False)


def log_line(path, text):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def analyze_date(date, samples, data_dir, run_dir, experiment, images, config):
    import pandas as pd
    import wellcounter_imaging_module as wim

    results_path = os.path.join(run_dir, "results", f"{experiment}_{date}_results.csv")
    progress_path = os.path.join(run_dir, "logs", f"{date}_progress.log")
    errors_path = os.path.join(run_dir, "logs", f"{date}_errors.csv")

    done = set()
    if os.path.exists(results_path):
        previous = pd.read_csv(results_path, usecols=["batch", "plate", "well"])
        done = set(map(tuple, previous[["batch", "plate", "well"]].astype(int).to_numpy()))

    counts = {"ok": 0, "skipped": 0, "failed": 0, "missing": 0}
    log_line(progress_path, f"Date {date}: {len(samples)} samples, {len(done)} already done")

    for position, (meta, folder) in enumerate(samples):
        key = (meta["batch"], meta["plate"], meta["well"])
        name = folder or f"{date}_batch{key[0]}_plate{key[1]}_well{key[2]}"
        if key in done:
            counts["skipped"] += 1
            continue
        if folder is None:
            counts["missing"] += 1
            append_row(errors_path, pd.DataFrame([{**meta, "sample": name, "error": "sample folder not found",
                                                   "time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}]))
            log_line(progress_path, f"{name}  missing")
            continue

        with_images = wants_images(images, position)
        started = time.perf_counter()
        try:
            count_df, _, _ = wim.count_complete(
                os.path.join(data_dir, folder),
                config=config,
                output_dir=os.path.join(run_dir, "samples", folder),
                save_outputs=with_images,
            )
            row_df = pd.concat([pd.DataFrame([meta]), count_df.reset_index(drop=True)], axis=1)
            append_row(results_path, row_df)
            counts["ok"] += 1
            log_line(progress_path, f"{name}  ok  {count_df['avg_particles'].iloc[0]} particles  "
                                    f"{time.perf_counter() - started:.0f} s{'  images' if with_images else ''}")
            del count_df, row_df
        except Exception as exc:  # keep going; failed samples are retried when the run is continued
            counts["failed"] += 1
            traceback.print_exc()
            append_row(errors_path, pd.DataFrame([{**meta, "sample": name, "error": repr(exc),
                                                   "time": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}]))
            log_line(progress_path, f"{name}  FAILED  {exc!r}")
        gc.collect()

    log_line(progress_path, f"Date {date} finished: {counts['ok']} analyzed, {counts['skipped']} already done, "
                            f"{counts['failed']} failed, {counts['missing']} missing")
    return counts


def main(argv=None):
    args = parse_args(argv)

    # The modules read wellcounter_config.yml from the current folder: use the one next to this script.
    os.chdir(CODE_DIR)
    sys.path.insert(0, CODE_DIR)
    from wellcounter_config import load_config

    config = load_config()
    experiment = os.path.basename(args.experiment_dir.rstrip("/\\"))
    data_dir = find_data_dir(args.experiment_dir)
    folders_by_date = list_sample_folders(data_dir)
    if not folders_by_date:
        raise SystemExit(f"No sample folders (<date>_batch<B>_plate<P>_well<W>) found in {data_dir}.")

    dates = args.dates or sorted(folders_by_date)
    for date in dates:
        if date not in folders_by_date:
            print(f"Warning: no sample folders for date {date}.")

    treatments_file = find_treatments_file(args.experiment_dir, args.treatments)
    treatments = read_treatments(treatments_file) if treatments_file else None

    code = code_identity()
    run_name = args.run_name or f"{dt.date.today():%Y%m%d}_{code['git_commit'] or code['hash'][:7]}" + (
        "-modified" if code["git_uncommitted_changes"] else "")
    run_dir = os.path.join(args.analysis_root, experiment, run_name)
    for sub in ("results", "logs", "samples"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

    claim_run_folder(run_dir, {
        "run_name": run_name,
        "experiment": experiment,
        "experiment_dir": args.experiment_dir,
        "data_dir": data_dir,
        "treatments_file": treatments_file,
        "images": args.images,
        "created": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}",
        "host": platform.node(),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
        "code": code,
        "environment": package_versions(),
        "config": config,
    })

    print(f"Experiment {experiment}: data in {data_dir}")
    print(f"Treatments: {treatments_file or 'none (all sample folders are analyzed)'}")
    print(f"Run folder: {run_dir}")
    print(f"Images: {args.images}")

    totals = {"ok": 0, "skipped": 0, "failed": 0, "missing": 0}
    for date in dates:
        folders = folders_by_date.get(date, {})
        samples = samples_for_date(date, folders, treatments)
        if treatments is not None:
            listed = {(m["batch"], m["plate"], m["well"]) for m, _ in samples}
            unlisted = len(set(folders) - listed)
            if unlisted:
                print(f"Note: {unlisted} sample folders of {date} are not in the treatments file and are skipped.")
        counts = analyze_date(date, samples, data_dir, run_dir, experiment, args.images, config)
        for key in totals:
            totals[key] += counts[key]

    print(f"\nDone: {totals['ok']} analyzed, {totals['skipped']} already done, "
          f"{totals['failed']} failed, {totals['missing']} missing. Results in {os.path.join(run_dir, 'results')}")


if __name__ == "__main__":
    main()
