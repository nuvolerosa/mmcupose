#!/usr/bin/env bash
set -e

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/design_and_train:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# TRAIN BASELINES
# command: ./runner_design_and_train.sh train-baseline
# baseline: (large_baseline)
# dataset: (mars, mmcupose)
# hpid: (_set_A, _set_B)
BASELINE_LIST=(large_baseline)
DATASET_LIST=(mars)
HPID_LIST_BASELINE=(_set_A)

# TRAIN MODEL DESIGN
# command: ./runner_design_and_train.sh train-md
# tb: (lstm, tcn, srnn)
# case: (BGAF_wa, BGF_wa, GF_wa, GF_woa, BGF_woa, GF_woa_1tb, BGF_woa_1tb)
# dataset: (mars, mmfi, mri)
# hpid: (_set_A, _set_B)
TB_LIST_MD=(lstm tcn srnn)
CASE_LIST_MD=(BGAF_wa BGF_wa GF_wa GF_woa BGF_woa GF_woa_1tb BGF_woa_1tb) 
DATASET_LIST_MD=(mars)
HPID_LIST_MD=(_set_A)

# TRAIN MMCUPOSE
# command: ./runner_design_and_train.sh train-mmcupose
# tb: tcn
# case: GF_woa_1tb
# dataset: (mmcupose)
# hpid: (_set_B)
# data_spech: f16p64
# channels: xyzrdi
TB_LIST_MMCUPOSE=(tcn)
CASE_LIST_MMCUPOSE=(GF_woa_1tb)
DATASET_LIST_MMCUPOSE=(mmcupose)
HPID_LIST_MMCUPOSE=(_set_B)
DATA_SPEC_MMCUPOSE=f16p64
CHANNELS_MMCUPOSE=xyzrdi

# TRAIN BASELINES
if [ "$1" == "train-baseline" ]; then
    for BASELINE in "${BASELINE_LIST[@]}"; do
        for HPID in "${HPID_LIST_BASELINE[@]}"; do
            for DATASET in "${DATASET_LIST[@]}"; do
                case "$DATASET" in
                    mars) REPEATS=10 ;;
                    mmfi) REPEATS=26 ;;
                    mri)  REPEATS=13 ;;
                    radar3drehab) REPEATS=30 ;;  
                    *)    REPEATS=1 ;;
                esac
                for ((i=1; i<=REPEATS; i++)); do
                    python ./design_and_train/runners/train_baseline.py \
                        --baseline "${BASELINE}" \
                        --dataset "${DATASET}" \
                        --hpid "${HPID}"
                done
            done
        done
    done

# TRAIN MODEL DESIGN
elif [ "$1" == "train-md" ]; then
    for HPID in "${HPID_LIST_MD[@]}"; do
        for CASE in "${CASE_LIST_MD[@]}"; do
            for TB in "${TB_LIST_MD[@]}"; do
                for DATASET in "${DATASET_LIST_MD[@]}"; do
                    case "$DATASET" in
                        mars) REPEATS=10 ;;
                        mmfi) REPEATS=26 ;;
                        mri)  REPEATS=13 ;;
                        *)    REPEATS=1 ;;
                    esac
                    for ((i=1; i<=REPEATS; i++)); do
                        python ./design_and_train/runners/train_md.py \
                            --tb "${TB}" \
                            --case "${CASE}" \
                            --dataset "${DATASET}" \
                            --hpid "${HPID}"
                    done
                done
            done
        done
    done

# TRAIN MMCUPOSE
elif [ "$1" == "train-mmcupose" ]; then
    for HPID in "${HPID_LIST_MMCUPOSE[@]}"; do
        for CASE in "${CASE_LIST_MMCUPOSE[@]}"; do
            for TB in "${TB_LIST_MMCUPOSE[@]}"; do
                for DATASET in "${DATASET_LIST_MMCUPOSE[@]}"; do
                    case "$DATASET" in
                        mmcupose|signifydemo|walking) REPEATS=6 ;;
                        radar3drehab) REPEATS=30 ;;  # 300 epochs / chunck_size 10
                        *)    REPEATS=1 ;;
                    esac
                    for ((i=1; i<=REPEATS; i++)); do
                        python ./design_and_train/runners/train_mmcupose.py \
                            --tb "${TB}" \
                            --case "${CASE}" \
                            --dataset "${DATASET}" \
                            --hpid "${HPID}" \
                            --data_spec "${DATA_SPEC_MMCUPOSE}" \
                            --channels "${CHANNELS_MMCUPOSE}"
                    done
                done
            done
        done
    done

else
    echo "Usage: ./runner_design_and_train.sh [train-baseline|train-md|train-mmcupose]"
fi
