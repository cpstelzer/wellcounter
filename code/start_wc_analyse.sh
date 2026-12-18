#!/bin/bash
# Submit one SLURM job per date of an experiment (UIBK HPC).
#
# Usage:
#   bash start_wc_analyse.sh EXPERIMENT [DATE ...]
#
#   EXPERIMENT  name of an experiment folder in $WELLCOUNTER_DATA_ROOT
#               (default $SCRATCH/wellcounter), or the path of the folder
#   DATE ...    dates to analyze (YYYYMMDD); default: all dates found
#
# Optional settings, written in front of the command:
#   IMAGES=none|all|N     images for no sample, all samples or every N-th
#                         sample of each date (default none)
#   RUN_NAME=NAME         default <today>_<git commit>; give the name of an
#                         interrupted run to continue it
#   WELLCOUNTER_ANALYSIS_ROOT=DIR   default: folder "analysis" next to the
#                         experiment folder
#
# Examples:
#   bash $SCRATCH/wellcounter/repo/code/start_wc_analyse.sh popgrowth_20251022
#   IMAGES=20 bash .../start_wc_analyse.sh popgrowth_20251022 20251027 20251028
#   RUN_NAME=20261218_3417ae0 bash .../start_wc_analyse.sh popgrowth_20251022
#
# The code used is the folder this script is in. All jobs write into one run
# folder, nothing goes into the raw data:
#   <analysis root>/<experiment>/<run name>/   (results/, logs/, samples/, run_info.yml)
# A run with an existing name continues: finished samples are skipped, failed
# ones are retried. Changed code or changed wellcounter_config.yml needs a new
# run name (the jobs refuse to mix).

if [ $# -lt 1 ] || [ "$1" = -h ] || [ "$1" = --help ]; then
    echo "Usage: bash start_wc_analyse.sh EXPERIMENT [DATE ...]   (details at the top of this script)"
    exit 1
fi

CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA_ROOT=${WELLCOUNTER_DATA_ROOT:-$SCRATCH/wellcounter}

if [ -d "$1" ]; then
    EXP_DIR=$(cd "$1" && pwd)
else
    EXP_DIR=$DATA_ROOT/$1
fi
if [ ! -d "$EXP_DIR" ]; then
    echo "Experiment folder not found: $EXP_DIR" >&2
    exit 1
fi
EXP=$(basename "$EXP_DIR")
shift
DATES=("$@")

for date in "${DATES[@]}"; do
    if [[ ! $date =~ ^[0-9]{8}$ ]]; then
        echo "Not a date (YYYYMMDD): $date" >&2
        exit 1
    fi
done

if [ ${#DATES[@]} -eq 0 ]; then
    DATA_DIR=$EXP_DIR/image_sequences
    [ -d "$DATA_DIR" ] || DATA_DIR=$EXP_DIR
    mapfile -t DATES < <(ls "$DATA_DIR" | grep -E '^[0-9]{8}_batch[0-9]+_plate[0-9]+_well[0-9]+$' | cut -c1-8 | sort -u)
    if [ ${#DATES[@]} -eq 0 ]; then
        echo "No sample folders (<date>_batch<B>_plate<P>_well<W>) found in $DATA_DIR" >&2
        exit 1
    fi
fi

ANALYSIS_ROOT=${WELLCOUNTER_ANALYSIS_ROOT:-$(dirname "$EXP_DIR")/analysis}
IMAGES=${IMAGES:-none}
if [ -z "$RUN_NAME" ]; then
    if COMMIT=$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null); then
        # same files as the code check in wc_analyze_experiment.py
        git -C "$CODE_DIR" diff --quiet HEAD -- wc_analyze_experiment.py wellcounter_config.py \
            wellcounter_imaging_module.py wellcounter_male_module.py wellcounter_motion_module.py \
            wellcounter_config.yml || COMMIT=$COMMIT-modified
    else
        COMMIT=nogit
    fi
    RUN_NAME=$(date +%Y%m%d)_$COMMIT
fi

LOG_DIR=$ANALYSIS_ROOT/$EXP/$RUN_NAME/logs
mkdir -p "$LOG_DIR" || exit 1

for date in "${DATES[@]}"; do
    sbatch --output="$LOG_DIR/${date}_slurm-%j.out" "$CODE_DIR/wc_analyse_date.slrm" \
        "$CODE_DIR" "$EXP_DIR" "$date" "$ANALYSIS_ROOT" "$RUN_NAME" "$IMAGES"
done

echo "Submitted ${#DATES[@]} jobs: ${DATES[*]}"
echo "Code:       $CODE_DIR"
echo "Run folder: $ANALYSIS_ROOT/$EXP/$RUN_NAME"
