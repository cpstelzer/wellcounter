#!/bin/bash
# Submit one SLURM job per date of an experiment (UIBK HPC).
#
# All jobs write into one run folder, nothing goes into the raw data:
#   $ANALYSIS_ROOT/$EXP/$RUN_NAME/   (results/, logs/, samples/, run_info.yml)
# Submitting again with the same RUN_NAME continues an interrupted run:
# finished samples are skipped, failed ones are retried. Changed code or
# changed wellcounter_config.yml needs a new RUN_NAME (the jobs refuse to mix).

EXP=popgrowth_20251022
EXP_DIR=$SCRATCH/wellcounter/$EXP            # raw data: image_sequences/ or the sample folders
CODE_DIR=$SCRATCH/wellcounter/code           # analysis code incl. wellcounter_config.yml
ANALYSIS_ROOT=$SCRATCH/wellcounter/analysis
RUN_NAME=$(date +%Y%m%d)_$(git -C "$CODE_DIR" rev-parse --short HEAD 2>/dev/null || echo nogit)
IMAGES=none                                  # none, all, or N = images for every N-th sample
DATES=()                                     # e.g. (20251022 20251023); empty = all dates found

if [ ${#DATES[@]} -eq 0 ]; then
    DATA_DIR=$EXP_DIR/image_sequences
    [ -d "$DATA_DIR" ] || DATA_DIR=$EXP_DIR
    mapfile -t DATES < <(ls "$DATA_DIR" | grep -E '^[0-9]{8}_batch[0-9]+_plate[0-9]+_well[0-9]+$' | cut -c1-8 | sort -u)
fi

LOG_DIR=$ANALYSIS_ROOT/$EXP/$RUN_NAME/logs
mkdir -p "$LOG_DIR"

for date in "${DATES[@]}"
do
    sbatch --output="$LOG_DIR/${date}_slurm-%j.out" "$CODE_DIR/wc_analyse_date.slrm" \
        "$CODE_DIR" "$EXP_DIR" "$date" "$ANALYSIS_ROOT" "$RUN_NAME" "$IMAGES"
done

echo "Submitted ${#DATES[@]} jobs. Run folder: $ANALYSIS_ROOT/$EXP/$RUN_NAME"
