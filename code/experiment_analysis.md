# Analysing an experiment

`wc_analyze_experiment.py` counts the rotifers (females and males) in every sample of an
experiment. It runs on a Windows PC, or on the UIBK HPC with one SLURM job per date. Both
give the same output.

## What you need

- **Experiment folder** with one folder per sample, named `<date>_batch<B>_plate<P>_well<W>`
  (e.g. `20251027_batch1_plate5_well4`). The sample folders can be in a subfolder
  `image_sequences/` or directly in the experiment folder. The name of the experiment
  folder is used as the experiment name.
- **Treatments file**: optional, see below.
- **Code** from this repository. The analysis settings come from `code/wellcounter_config.yml`.
- **Python environment `wellcount6`**. To create it (once per computer):
  ```
  conda create -n wellcount6 -c conda-forge python=3.10 opencv numpy pandas scipy scikit-image scikit-learn joblib pyyaml
  ```
  The recording environment `wellcount6_pi` cannot be used: it lacks scikit-image.

## Treatments file (optional)

|                      | Without a treatments file     | With a treatments file                                     |
|----------------------|-------------------------------|------------------------------------------------------------|
| Samples analysed     | every sample folder           | only the wells listed in the file                          |
| Columns of results   | date, batch, plate, well, measurements | date, batch, plate, well, the file's other columns, measurements |
| Listed well without a folder | –                     | logged as missing in `logs/<date>_errors.csv`              |
| Folder not listed    | –                             | skipped                                                    |

If you use one:

- **Location**: the experiment folder itself, not `image_sequences/`. A file elsewhere can be
  given with `--treatments <file>`.
- **Name**: must end in `treatments.csv` (upper or lower case), e.g.
  `popgrowth_20251022_treatments.csv`. Only one such file per experiment folder.
- **Content**: a header row, then one row per well. The columns `batch`, `plate` and `well`
  (whole numbers) are required. All other columns are optional and are copied into the
  results. There is no date column: the same list applies to every date.
- **Separator**: comma, or semicolon as saved by German Excel.

```
batch,plate,well,pop,clone,food,initial_count
1,1,1,RC1,1,low,7
1,1,2,RC2,1,low,7
```

The analysis stops before the first sample, with a message, if `batch`, `plate` or `well` is
missing, a cell in these columns is empty or not a whole number, or a well is listed twice.
A column named `date` is saved as `treatment_date`: the date in the results always comes
from the sample folders.

## Output

Nothing is written into the experiment folder. Every analysis run gets its own folder:

```
<analysis root>/<experiment>/<run name>/
    run_info.yml                              code version, settings, packages, command
    results/<experiment>_<date>_results.csv   one row per sample
    logs/<date>_progress.log                  one line per sample
    logs/<date>_errors.csv                    failed and missing samples
    samples/<sample>/                         images, only with --images
```

- **Analysis root**: `--analysis-root`, otherwise the environment variable
  `WELLCOUNTER_ANALYSIS_ROOT`, otherwise a folder `analysis` next to the experiment folder.
- **Run name**: `<today>_<git commit>`, e.g. `20261218_3417ae0`. It ends in `-modified` if the
  analysis code or `wellcounter_config.yml` has uncommitted changes.
- **Continuing**: start the same command again with the same run name. Finished samples are
  skipped, failed ones are retried.
- **Changed code or settings**: an existing run refuses to continue; use a new run name. One
  run never mixes results from different code or settings.

## On a Windows PC

1. Open the Anaconda Prompt and activate the environment:
   ```
   conda activate wellcount6
   ```
2. Start the analysis (with your paths):
   ```
   python C:\CodeLab\wellcounter\code\wc_analyze_experiment.py D:\wellcounter\popgrowth_20251022 --analysis-root C:\wellcounter\analysis
   ```

| Option                      | Effect                                                         |
|-----------------------------|----------------------------------------------------------------|
| `--dates 20251027 20251028` | only these dates (default: all dates found)                    |
| `--analysis-root DIR`       | folder for the run folders (see Output)                        |
| `--run-name NAME`           | continue a run, or choose the name of a new one                |
| `--treatments FILE`         | treatments file outside the experiment folder                  |
| `--images none\|all\|N`     | images for no sample (default), all samples, or every N-th sample of each date |

- The code that is checked out in the repository is used. Analyse with an up-to-date
  `master` without local changes.
- One process takes about one minute per sample, e.g. 8 hours for a date with 492 wells.
  To go faster, run 2–3 processes in separate windows, each with other `--dates` and the
  same `--run-name`. Each process needs several GB of memory.
- Do not run an analysis on the recording PC while it records.

## On the UIBK HPC

Folders in `$SCRATCH/wellcounter`:

```
repo/                  git clone of this repository; the code is in repo/code
analysis/              run folders (created automatically)
popgrowth_20251022/    raw data: image_sequences/ and, optionally, the treatments file
```

**Once**, on the login node:

```bash
cd $SCRATCH/wellcounter
git clone https://github.com/cpstelzer/wellcounter.git repo
```

The jobs activate `wellcount6` after `module load Anaconda3/2023.10/miniconda-base-2023.10`
(see `wc_analyse_date.slrm`); create the environment there with the command above if it
does not exist.

**For each analysis:**

1. Upload the experiment folder (e.g. with WinSCP) to `$SCRATCH/wellcounter/<experiment>/`.
2. Get the latest code:
   ```bash
   git -C $SCRATCH/wellcounter/repo pull
   ```
   Do not edit files in `repo/` on the cluster: change the code on GitHub, then pull.
3. Submit one job per date:
   ```bash
   cd $SCRATCH/wellcounter
   bash repo/code/start_wc_analyse.sh popgrowth_20251022
   ```
   The script prints the dates it submitted and the run folder.
4. Follow the jobs:
   ```bash
   squeue -u $USER
   tail -n 2 analysis/popgrowth_20251022/<run name>/logs/*_progress.log
   ```
5. When all jobs have finished, copy the run folder to permanent storage.

| Command                                                   | Effect                          |
|-----------------------------------------------------------|---------------------------------|
| `bash repo/code/start_wc_analyse.sh EXP`                  | all dates of experiment EXP     |
| `bash repo/code/start_wc_analyse.sh EXP 20251027 20251028`| only these dates                |
| `IMAGES=20 bash repo/code/start_wc_analyse.sh EXP`        | images for every 20th sample    |
| `RUN_NAME=<run name> bash repo/code/start_wc_analyse.sh EXP` | continue that run, e.g. after a time-out |
| `scancel -u $USER --name=wc_analyse`                      | cancel all analysis jobs        |

`EXP` is the name of the experiment folder in `$SCRATCH/wellcounter`, or its path. Each job
gets 2 CPUs, 16 GB and at most 48 hours (set in `wc_analyse_date.slrm`). Its SLURM output is
in `logs/<date>_slurm-<job id>.out` of the run folder.

## Checking a run

- `logs/<date>_progress.log`: the last line gives the number of samples analysed, already
  done, failed and missing.
- `logs/<date>_errors.csv`: which samples failed or are missing, and why.
- `run_info.yml`: git commit, all settings and package versions of the run.
