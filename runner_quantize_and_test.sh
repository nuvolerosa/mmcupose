#!/usr/bin/env bash
set -e

export PYTHONPATH=/home/nrosi/GitHub/mMCUNet_project/main/mMCUNet/design_and_train:/home/nrosi/GitHub/mMCUNet_project/main/mMCUNet${PYTHONPATH:+:$PYTHONPATH}

# Parameter order: model/backbone -> case -> dataset -> hpid -> data_spec -> quantization -> split.
# Parameters unused by a workflow are omitted.

# QUANTIZATION BASELINE
# command: ./runner_quantize_and_test.sh quantize-baseline
# baseline: (tiny_baseline)  # large_baseline quantization is not supported
# dataset: (mars, mmfi, mri, mmcupose)
# hpid: (_set_A, _set_B)
# data_spec: f32p64
# quantization: (int8, int8xint16, dynamic)
Q_MODEL_LIST_BASELINE=(tiny_baseline) 
Q_DATASET_LIST_BASELINE=(mmcupose)
Q_HPID_LIST_BASELINE=(_set_B)
Q_DATA_SPEC_BASELINE=f32p64
Q_QUANT_LIST_BASELINE=(int8)

# EVALUATION BASELINE
# command: ./runner_quantize_and_test.sh eval-baseline
# baseline: (large_baseline, tiny_baseline)
# dataset: (mars, mmcupose)
# hpid: (_set_A, _set_B)
# quantization: large_baseline=no_quant; tiny_baseline=(int8, int8xint16, dynamic)
# split: (train, val, test, seen, unseen)  # seen=train subjects, unseen=new subjects, test=seen+unseen
MODEL_LIST_BASELINE=(large_baseline)
DATASET_LIST_BASELINE=(mars)
HPID_LIST_BASELINE=(_set_A)
QUANT_LIST_BASELINE=(no_quant)
SPLIT_LIST_BASELINE=(test)

# QUANTIZATION MD
# command: ./runner_quantize_and_test.sh quantize-md
# tb (time backbone): (lstm tcn srnn)
# case (ablation case): (BGAF_wa, BGF_wa, GF_wa, BGF_woa, GF_woa, GF_woa_1tb, BGF_woa_1tb)
# dataset: (mars, mmfi, mri)
# hpid: (_set_A, _set_B)
# quantization: (int8, int8xint16, dynamic)
Q_TB_LIST_MD=(lstm tcn srnn) 
Q_CASE_LIST_MD=(GF_woa_1tb)
Q_DATASET_LIST_MD=(mmfi)
Q_HPID_LIST_MD=(_set_B)
Q_QUANT_LIST_MD=(int8)

# EVALUATION MD
# command: ./runner_quantize_and_test.sh eval-md
# tb (time backbone): (lstm, tcn, srnn)
# case (ablation case): (BGAF_wa, BGF_wa, GF_wa, BGF_woa, GF_woa, GF_woa_1tb, BGF_woa_1tb)
# dataset: (mars, mmfi, mri)
# hpid: (_set_A, _set_B)
# quantization: (int8, int8xint16, dynamic)
TB_LIST_MD=(lstm tcn srnn)  
CASE_LIST_MD=(GF_woa_1tb)
DATASET_LIST_MD=(mmfi)
HPID_LIST_MD=(_set_B)
QUANT_LIST_MD=(int8)

# QUANTIZATION MMCUPOSE
# command: ./runner_quantize_and_test.sh quantize-mmcupose
# tb: srnn
# case: BGF_woa_1tb
SPLIT_LIST_MD=(test)  # train, val, test; seen/unseen where supported
# dataset: (mmcupose)
# hpid: (_set_B)
# data_spec: (f16p64)
# quantization: (int8, int8xint16, dynamic)
Q_TB_LIST_MMCUPOSE=(srnn)
Q_CASE_LIST_MMCUPOSE=(BGF_woa_1tb)
Q_DATASET_LIST_MMCUPOSE=(mmcupose)
Q_HPID_LIST_MMCUPOSE=(_set_A)
Q_DATA_SPEC_MMCUPOSE=f16p64
Q_QUANT_LIST_MMCUPOSE=(int8)

# EVALUATION MMCUPOSE
# command: ./runner_quantize_and_test.sh eval-mmcupose
# tb: srnn
# case: BGF_woa_1tb
# dataset: (mmcupose)
# hpid: (_set_B)
# quantization: (int8 int8xint16 dynamic)
# split: (val, test, seen, unseen)  
TB_LIST_MMCUPOSE=(srnn)
CASE_LIST_MMCUPOSE=(BGF_woa_1tb)
DATASET_LIST_MMCUPOSE=(mmcupose)
HPID_LIST_MMCUPOSE=(_set_A)
DATA_SPEC_LIST_MMCUPOSE=(f16p64)
QUANT_LIST_MMCUPOSE=(int8)
SPLIT_LIST_MMCUPOSE=(seen unseen)

# REPRESENTATIVE DATASET
# command: ./runner_quantize_and_test.sh rep-data
# dataset: (mars, mmfi, mri, mmcupose)
# data_spec: (f32p64 f16p64)
# split: (val, test, seen, unseen)  
DATASET_LIST_REP=(mars mmfi mri)
DATA_SPEC=f32p64
REP_SPLIT=val

# SAVE REPRESENTATIVE DATASET
if [ "$1" == "rep-data" ]; then
    for DATASET in "${DATASET_LIST_REP[@]}"; do
        python ./quantize_and_test/runners/save_rep_dataset.py \
                                            --dataset "${DATASET}" \
                                            --data_spec "${DATA_SPEC}" \
                                            --split "${REP_SPLIT}"
    done

# QUANTIZATION BASELINES
elif [ "$1" == "quantize-baseline" ]; then
    for BASELINE in "${Q_MODEL_LIST_BASELINE[@]}"; do
        for DATASET in "${Q_DATASET_LIST_BASELINE[@]}"; do
            for HPID in "${Q_HPID_LIST_BASELINE[@]}"; do
                for QUANT in "${Q_QUANT_LIST_BASELINE[@]}"; do
                    python quantize_and_test/runners/quantize_baseline.py \
                        --baseline "${BASELINE}" \
                        --dataset "${DATASET}" \
                        --hpid "${HPID}" \
                        --data_spec "${Q_DATA_SPEC_BASELINE}" \
                        --quantization "${QUANT}"
                done
            done
        done
    done

# EVALUATION BASELINE
elif [ "$1" == "eval-baseline" ]; then
    for BASELINE in "${MODEL_LIST_BASELINE[@]}"; do
        for HPID in "${HPID_LIST_BASELINE[@]}"; do
            for DATASET in "${DATASET_LIST_BASELINE[@]}"; do
                for SPLIT in "${SPLIT_LIST_BASELINE[@]}"; do
                    for QUANT in "${QUANT_LIST_BASELINE[@]}"; do
                        python quantize_and_test/runners/eval_float_vs_quant_baseline.py \
                            --baseline "${BASELINE}" \
                            --dataset "${DATASET}" \
                            --hpid "${HPID}" \
                            --quantization "${QUANT}" \
                            --split "${SPLIT}"
                    done
                done
            done
        done
    done

# QUANTIZATION MODEL DESIGN (MD)
elif [ "$1" == "quantize-md" ]; then    
    for CASE in "${Q_CASE_LIST_MD[@]}"; do
        for TB in "${Q_TB_LIST_MD[@]}"; do
            for DATASET in "${Q_DATASET_LIST_MD[@]}"; do
                for HPID in "${Q_HPID_LIST_MD[@]}"; do
                    for QUANT in "${Q_QUANT_LIST_MD[@]}"; do
                        python ./quantize_and_test/runners/quantize_md.py \
                            --tb "${TB}" \
                            --case "${CASE}" \
                            --dataset "${DATASET}" \
                            --hpid "${HPID}" \
                            --quantization "${QUANT}"
                    done
                done
            done
        done
    done

# EVALUATION MODEL DESIGN (MD)
elif [ "$1" == "eval-md" ]; then
    for HPID in "${HPID_LIST_MD[@]}"; do
        for CASE in "${CASE_LIST_MD[@]}"; do
            for TB in "${TB_LIST_MD[@]}"; do
                for DATASET in "${DATASET_LIST_MD[@]}"; do
                    for QUANT in "${QUANT_LIST_MD[@]}"; do
                        for SPLIT in "${SPLIT_LIST_MD[@]}"; do
                            python ./quantize_and_test/runners/eval_float_vs_quant_md.py \
                                --tb "${TB}" \
                                --case "${CASE}" \
                                --dataset "${DATASET}" \
                                --hpid "${HPID}" \
                                --quantization "${QUANT}" \
                                --split "${SPLIT}"
                        done
                    done
                done
            done
        done
    done

# QUANTIZATION MMCUPOSE
elif [ "$1" == "quantize-mmcupose" ]; then
    for CASE in "${Q_CASE_LIST_MMCUPOSE[@]}"; do
        for TB in "${Q_TB_LIST_MMCUPOSE[@]}"; do
            for DATASET in "${Q_DATASET_LIST_MMCUPOSE[@]}"; do
                for HPID in "${Q_HPID_LIST_MMCUPOSE[@]}"; do
                    for QUANT in "${Q_QUANT_LIST_MMCUPOSE[@]}"; do
                        python ./quantize_and_test/runners/quantize_mmcupose.py \
                            --tb "${TB}" \
                            --case "${CASE}" \
                            --dataset "${DATASET}" \
                            --hpid "${HPID}" \
                            --data_spec "${Q_DATA_SPEC_MMCUPOSE}" \
                            --quantization "${QUANT}"
                    done
                done
            done
        done
    done

# EVALUATION MMCUPOSE
elif [ "$1" == "eval-mmcupose" ]; then
    for HPID in "${HPID_LIST_MMCUPOSE[@]}"; do
        for CASE in "${CASE_LIST_MMCUPOSE[@]}"; do
            for TB in "${TB_LIST_MMCUPOSE[@]}"; do
                for DATASET in "${DATASET_LIST_MMCUPOSE[@]}"; do
                    for DATA_SPEC in "${DATA_SPEC_LIST_MMCUPOSE[@]}"; do
                        for QUANT in "${QUANT_LIST_MMCUPOSE[@]}"; do
                            for SPLIT in "${SPLIT_LIST_MMCUPOSE[@]}"; do
                                python ./quantize_and_test/runners/eval_float_vs_quant_mmcupose.py \
                                    --tb "${TB}" \
                                    --case "${CASE}" \
                                    --dataset "${DATASET}" \
                                    --hpid "${HPID}" \
                                    --data_spec "${DATA_SPEC}" \
                                    --quantization "${QUANT}" \
                                    --split "${SPLIT}"
                            done
                        done
                    done
                done
            done
        done
    done

# EXPORT MODELS FROM TFLITE TO TFLM
elif [ "$1" == "export" ]; then
    python ./quantize_and_test/runners/export_all.py


# END OF CASES
else
    echo "Usage: ./runner_quantize_and_test.sh [rep-data|quantize-baseline|quantize-md|quantize-mmcupose|eval-baseline|eval-md|eval-mmcupose|export]"
    echo "  Edit lists at top of runner_quantize_and_test.sh for baselines/cases/datasets/hpids/quants"
    echo "  export: quant_models/*.tflite -> externals/tflite-micro/runners_mMCUNet/models/*.cpp|.h"
fi
