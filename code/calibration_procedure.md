# Wellcounter calibration procedure

This procedure (re)calibrates the well positions of the XY table, so that the camera is
centred over each of the 252 wells (42 plates × 6 wells) during an experiment.

## Why the table needs calibrating

- The XY table loses a little position with every well it visits, almost only in Y:
  about −27 µm per visited well (measured on 4 Nov 2026). Over a full run over all
  252 wells this adds up to about −0.7 cm at plate 42.
- The drift is repeatable: the same path gives the same drift, so it can be compensated
  by shifting the target positions.
- Therefore the calibration run must follow **the same path as an experiment**: all
  wells, in the same order. A run that visits only well 6 of each plate builds up almost
  no drift and gives corrections that are far too small.
- The compensation is valid for experiments that visit all wells in this order, or the
  first plates of it (for example plates 1–20). It is **not** valid for runs that skip
  wells; those would be over-corrected by up to 0.7 cm.

## Files and scripts

| Position file | Content | Written by |
|---|---|---|
| `wellpositions_origins.csv` | Uncompensated position of well 6 of each plate (the plate origin), measured by hand | — (reference, never changed by the scripts) |
| `wellpositions_all.csv` | Uncompensated positions of all 252 wells; the path of the calibration run | — |
| `wellpositions_origins_driftcompensated.csv` | Drift-compensated well-6 positions | `wcal_update_tablepositions.py` |
| `wellpositions_all_driftcompensated.csv` | Drift-compensated positions of all wells; used by experiments and quick checks | `wcal_calculate_all_wellpositions.py` |

| Script | What it does |
|---|---|
| `wc_record_experiment.py --run_mode calibration` | Visits all wells (uncompensated) and saves one full-size PNG per well |
| `wcal_center_wells5.py` | Finds the white calibration circle in the well-6 images and calculates the correction per plate |
| `wcal_update_tablepositions.py` | Adds the corrections to the well-6 positions |
| `wcal_calculate_all_wellpositions.py` | Calculates wells 1–5 of each plate from its well-6 position |
| `wc_record_experiment.py --run_mode quick` | Visits all wells (compensated) and saves one small JPEG per well, to check the result by eye |
| `wcal_analyze_deviations.py` | Optional scatter plots of the corrections |

Settings are in `wc_record_config.yaml` (blocks `paths`, `calibration` and `quick`). The
`wcal_` scripts take their folder from `paths.output_folder_base` unless you give a folder
as the first argument.

All commands below are run in the `wellcount6_pi` environment, from the code folder:

```bash
conda activate wellcount6_pi
```

```bash
cd C:/CodeLab/wellcounter/code
```

## Step 1 – Prepare the Wellcounter

1. Start the table from the same zero point you use for experiments (X0 Y0 = well 6 of
   plate 42; see the manual, section *Initial calibration*). All corrections are relative
   to this zero point.
2. Put the white cardboard **in place** behind the ring illumination. Well 6 of each plate
   then shows a small white circle; this circle is what `wcal_center_wells5.py` measures.
3. Put all plates in their positions, remove the lids, and push the plates in columns 3–5
   to the left.
4. Close CONUCON and Pylon Viewer (they block the serial ports and the camera).
5. Turn off the lights in the room.

## Step 2 – Choose a new output folder

In `wc_record_config.yaml`:

- Set `paths.output_folder_base` to a new, empty folder, for example
  `"C:/wellcounter/calibration_20261104/"`. Use a new folder for each calibration; the
  scripts refuse to mix image sets from different dates.
- Check that `calibration.positions_csv` is
  `"C:/CodeLab/wellcounter/code/wellpositions_all.csv"` (the full, uncompensated path).

## Step 3 – Record the calibration images

```bash
python wc_record_experiment.py --run_mode calibration
```

- Confirm the checklist with Return.
- The table visits all 252 wells and saves one full-size PNG at each
  (`<date>_calib_plate<P>_well<W>.png`) plus `calibration_log.csv`. This takes about
  45–50 minutes and a few hundred MB.
- Watch the output: `WARNING: hardly any bright pixels` means the cardboard is missing or
  the light did not switch on. At the end it should say
  `Calibration images: 252 saved, 0 failed`.

## Step 4 – Measure the calibration circles

```bash
python wcal_center_wells5.py
```

- Evaluates well 6 of each plate (use `--wells all` to evaluate every image).
- Writes into the calibration folder:
  - `circle_detection_results.csv`: correction `correctX` / `correctY` in cm per plate
  - `output/*_output.jpg`: each image with the detected circle in green
  - `output/correctx_heatmap.png`, `output/correcty_heatmap.png`
- Check that it says `Circle detected in 42 images, not detected in 0.`, and open a few
  overlay images: the green circle should lie on the white circle.
- Plausible values (Nov 2026): `correctY` from about −0.06 cm (plate 1) to about −0.7 cm
  (plate 42), `correctX` within about ±0.1 cm.
- Optional scatter plots (into `output/`):

```bash
python wcal_analyze_deviations.py
```

## Step 5 – Update the well positions

```bash
python wcal_update_tablepositions.py
```

```bash
python wcal_calculate_all_wellpositions.py
```

- The first script adds the corrections to `wellpositions_origins.csv` and writes
  `wellpositions_origins_driftcompensated.csv`. The previous version is kept as
  `wellpositions_origins_driftcompensated_backup_<timestamp>.csv`.
  - It checks against `calibration_log.csv` that the run visited the matching positions,
    and stops if not.
  - It stops if a plate has no detected circle (see *Troubleshooting*).
- The second script calculates wells 1–5 of each plate from its well-6 position (fixed
  spacing of 3.9 cm) and writes `wellpositions_all_driftcompensated.csv`.

## Step 6 – Check the result with a quick run

```bash
python wc_record_experiment.py --run_mode quick
```

- The table visits `wellpositions_all_driftcompensated.csv`, the same path as an
  experiment, and saves one small JPEG per well into
  `<output_folder_base>/quickcheck_<date>/` (about 45–50 minutes, about 15 MB).
- Each image shows a red circle (the expected well rim, the well size the image analysis
  uses) and a red cross (the image centre).
- Open the folder in Explorer with *Large icons* or *Extra large icons* and check:
  - with the cardboard in place: the small white circle of well 6 sits on the cross, and
    the bright wells 1–5 fill the red circle;
  - with the cardboard removed: each well rim lies on the red circle.
- If all wells are centred, the calibration is done; continue with step 8.
- Optional, to put numbers on it (corrections should be close to 0, below about 0.05 cm):

```bash
python wcal_center_wells5.py C:/wellcounter/calibration_20261104/quickcheck_20261104 --include-quick
```

## Step 7 – Only if needed: refine from the quick run

If the quick run still shows a systematic offset, its well-6 images can refine the
current compensation (this is how the compensation of 4 Nov 2026 was made). Replace the
folder name with your quick-check folder:

```bash
python wcal_center_wells5.py C:/wellcounter/calibration_20261104/quickcheck_20261104 --include-quick
```

```bash
python wcal_update_tablepositions.py C:/wellcounter/calibration_20261104/quickcheck_20261104 --base-from-log quick_log.csv
```

```bash
python wcal_calculate_all_wellpositions.py
```

`--base-from-log quick_log.csv` is essential: the quick run visited the *compensated*
positions, so the new corrections must be added to those (read from `quick_log.csv`), not
to `wellpositions_origins.csv`. Then repeat step 6.

## Step 8 – Back to experiments

1. Remove the white cardboard.
2. Set `paths.output_folder_base` back to your experiment folder.
3. Record as usual (experiment mode uses `wellpositions_all_driftcompensated.csv`):

```bash
python wc_record_experiment.py
```

## Undoing a calibration

Copy the backup `wellpositions_origins_driftcompensated_backup_<timestamp>.csv` back over
`wellpositions_origins_driftcompensated.csv`, then run
`python wcal_calculate_all_wellpositions.py` again.

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `already contains calibration images from <date>` (when recording) | The output folder holds an older set. Choose a new folder (step 2), or type `y` to continue anyway. |
| `contains calibration images from several dates` | Two sets in one folder. Move the older images away, or choose one set with `--date YYYYMMDD`. |
| `No bright circle found` / `NotDetected`, or `No detected circle for N position(s)` | Cardboard missing or light off. Re-take the calibration. `--allow-missing` writes the file anyway, but **leaves those plates out**, so experiments would skip them. |
| `The calibration run visited other positions than the base file holds` | The run did not follow `wellpositions_all.csv`. Use `--base-from-log calibration_log.csv` (base = the positions actually visited), or re-run step 3 with the right positions file. |
| You re-measured `wellpositions_origins.csv` by hand | Regenerate `wellpositions_all.csv` from it, or the check above will fail: edit the file names in the last line of `wcal_calculate_all_wellpositions.py` (input `wellpositions_origins.csv`, output `wellpositions_all.csv`), run it, and change the names back. |
| A COM port cannot be opened | Close CONUCON, Pylon Viewer and any Python console that ran the script before (the port stays open until that console is closed or restarted). |
| The quick check is fine, but an experiment run is off | Check that the experiment visits all wells in the standard order; runs that skip wells build up less drift (see *Why the table needs calibrating*). |
