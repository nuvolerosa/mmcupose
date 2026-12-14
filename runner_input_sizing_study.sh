#!/usr/bin/env bash
set -e

export PYTHONPATH=/home/nrosi/GitHub/mMCUNet_project/main/mMCUNet:$PYTHONPATH

# Naming rule: TRAIN_<parameter>, EVAL_<parameter>, REP_<parameter>.
# Parameter order: TB, CASE, DATASET, HPID, STUDIES; then phase-specific options.

# TRAIN MMCUPOSE ON INPUT-SIZING STUDY LAYOUTS
# command: ./runner_input_sizing_study.sh train
# tb: (lstm, tcn, srnn)
# case: (BGAF_wa, BGF_wa, GF_wa, GF_woa, BGF_woa, GF_woa_1tb, BGF_woa_1tb)
# dataset: (mars)  # study data pipelines are mars-based
# hpid: (_set_A)
# study: (reference, time_frames, point_clouds, features)
TRAIN_TB=srnn
TRAIN_CASE=GF_woa_1tb
TRAIN_DATASET=mars
TRAIN_HPID=_set_A
TRAIN_STUDIES=(reference time_frames point_clouds features)
TRAIN_REPEATS=10

# EVALUATION
# Same parameter names and order as TRAIN_*, using the EVAL_* prefix.
# command: ./runner_input_sizing_study.sh eval
# study: (reference, time_frames, point_clouds, features)
# split: (train, val, test)
EVAL_TB=srnn
EVAL_CASE=GF_woa_1tb
EVAL_DATASET=mars
EVAL_HPID=_set_A
EVAL_STUDIES=(reference time_frames point_clouds features)
EVAL_SPLIT=test

# SHARED STUDY LAYOUTS: used by both training and evaluation.
TIME_FRAMES_SPECS=(f16p64 f8p64 f4p64)
POINT_CLOUDS_SPECS=(f32p32 f32p16 f32p8)
FEATURES_SPECS=(xyz xyzr xyzd xyzi xyzrd xyzri xyzdi)

# REPRESENTATIVE DATASETS (INT8 calibration)
# data_spec: (f32p64, f16p64, f8p64, f4p64, f32p32, f32p16, f32p8)
# channels: (xyzrdi, xyzrd, xyzri, xyzdi, xyzr, xyzd, xyzi, xyz)
REP_DATASET=mars
REP_DATA_SPEC_LIST=(f32p64 f16p64 f8p64 f4p64 f32p32 f32p16 f32p8)
REP_CHANNEL_LIST=(xyzrdi)
REP_SPLIT=val

# Shared layout selection: training and evaluation use the same Bash arrays.
select_study_layouts() {
  case "$1" in
    reference)
      DATA_SPECS=(f32p64)
      FEATURES=(xyzrdi)
      ;;
    time_frames)
      DATA_SPECS=("${TIME_FRAMES_SPECS[@]}")
      FEATURES=(xyzrdi)
      ;;
    point_clouds)
      DATA_SPECS=("${POINT_CLOUDS_SPECS[@]}")
      FEATURES=(xyzrdi)
      ;;
    features)
      DATA_SPECS=(f32p64)
      FEATURES=("${FEATURES_SPECS[@]}")
      ;;
    *)
      echo "Unknown study: $1" >&2
      exit 1
      ;;
  esac
}

# TRAIN MMCUPOSE WITH DIFFERENT INPUT SIZES 
if [ "$1" == "train" ]; then
  for STUDY in "${TRAIN_STUDIES[@]}"; do
    select_study_layouts "$STUDY"

    for ((i=1; i<=TRAIN_REPEATS; i++)); do
      for DATA_SPEC in "${DATA_SPECS[@]}"; do
        for FEATURE in "${FEATURES[@]}"; do
          python ./input_sizing_study/runners/train.py \
            --tb "${TRAIN_TB}" \
            --case "${TRAIN_CASE}" \
            --study "${STUDY}" \
            --dataset "${TRAIN_DATASET}" \
            --hpid "${TRAIN_HPID}" \
            --data_spec "${DATA_SPEC}" \
            --channels "${FEATURE}" 
        done
      done
    done
  done

# PREPARE REPRESENTATIVE DATASET FOR QUANTIZATION
elif [ "$1" == "rep-data" ]; then
  for DATA_SPEC in "${REP_DATA_SPEC_LIST[@]}"; do
    for REP_CHANNEL in "${REP_CHANNEL_LIST[@]}"; do
      python ./input_sizing_study/runners/save_rep_dataset.py \
        --dataset "${REP_DATASET}" \
        --data_spec "${DATA_SPEC}" \
        --channels "${REP_CHANNEL}" \
        --split "${REP_SPLIT}"
    done
  done

# EVALUATE MMCUPOSE WITH DIFFERENT INPUT SIZES 
elif [ "$1" == "eval" ]; then
  for STUDY in "${EVAL_STUDIES[@]}"; do
    select_study_layouts "$STUDY"
    for DATA_SPEC in "${DATA_SPECS[@]}"; do
      for FEATURE in "${FEATURES[@]}"; do
        python ./input_sizing_study/runners/eval.py \
          --tb "${EVAL_TB}" \
          --case "${EVAL_CASE}" \
          --study "${STUDY}" \
          --dataset "${EVAL_DATASET}" \
          --hpid "${EVAL_HPID}" \
          --data_spec "${DATA_SPEC}" \
          --channels "${FEATURE}" \
          --split "${EVAL_SPLIT}"
      done
    done
  done

elif [ "$1" == "plot" ]; then
  # Use the measured f32p64 xyzrdi reference from the study evaluation logs.
  python ./input_sizing_study/runners/plot.py \
    --logs-root ./input_sizing_study/logs/mmcupose
else
  echo "Usage: ./runner_input_sizing_study.sh [train|eval|rep-data|rep-dataset|plot]"
fi



