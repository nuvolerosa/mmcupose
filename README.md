# mmcupose

![mmcupose overview: mmWave radar point clouds, embedded preprocessing, and 3D pose inference](docs/assets/teaser.png)

mMCUpose is a mmWave-based 3D human pose estimation (HPE) system. In this repository you will find: 

1. How to design and train a deep learning model for mmWave-based HPE. 
2. The workflow for TensorFlow Lite (TFLite) quantization and evaluation.
3. The workflow for TensorFlow Lite Micro (TFLM) profiling.
4. The deployment project on a STM32F746G MCU.
5. Instructions and CAD for mounting your own system. 

## Getting started

Cloning the repository and the submodules: 

```bash
git clone --recurse-submodules https://github.com/nuvolerosa/mmcupose.git
cd mmcupose
git submodule update --init --recursive
```
Creating the conda environment: 

```
conda env create -f environments/tf214_gpu.yml
```

The research training environment uses TensorFlow 2.14; TFLite Micro profiling additionally requires Bazel and a C++ build toolchain.

## Dataset preparation

We use the dataset preparation tools provided by [mwpose3d](https://github.com/barrydoooit/mwpose3d) for **MARS**, **mRI**, and **MMFi**. Refer to its [public dataset preparation guide](https://github.com/nuvolerosa/mmcupose/blob/main/externals/mwpose3d/docs/DATASET_PREPERATION.md) for download links, raw data layout, and preprocessing options. Credit for the original datasets belongs to their respective authors; `mwpose3d` provides the conversion tools.

## Training and testing with the shell runners

All python scripts can be launched from the repository root in the appropriate Python environment using three shell scripts. Each runner accepts a command as its first argument. Experiment options are edited in the arrays and variables at the top of the script, rather than appended as shell command arguments. Lists run sequentially over their selected combinations.

### Training

`runner_design_and_train.sh` selects the model family, dataset, temporal backbone, architecture case, and hyperparameter set.

| Command | Purpose |
| --- | --- |
| `bash runner_design_and_train.sh train-baseline` | Train the selected baseline architectures. |
| `bash runner_design_and_train.sh train-md` | Train the selected model design configurations. |
| `bash runner_design_and_train.sh train-mmcupose` | Train the selected mmcupose configurations. |

For example, to select a MARS large-baseline run, edit these variables before calling `train-baseline`:

```bash
BASELINE_LIST=(large_baseline)
DATASET_LIST=(mars)
HPID_LIST_BASELINE=(_set_A)
```

**Run Parameters explained:**

| Parameter | Purpose |
| --- | --- |
| `DATASET_LIST_*` | Datasets to train on, such as `mars`, `mri`, or `mmfi`, where supported. |
| `HPID_LIST_*` | Hyperparameter configurations, such as `_set_A` or `_set_B`. |
| `TB_LIST_*` | Temporal backbones: `lstm`, `tcn`, or `srnn`. Applies to MD and MMCUPOSE. |
| `CASE_LIST_*` | Architecture variants, such as `GF_woa_1tb`. Applies to MD and MMCUPOSE. |
| `DATA_SPEC_*` | Input dimensions; for example, `f16p64` means 16 frames × 64 points. |
| `BASELINE_LIST` | Baseline architectures: `large_baseline` or `tiny_baseline`. |
| `REPEATS` | Number of training invocations, each resuming from the previous checkpoint. |

\* placeholder for BASELINE, MD, or MMCUPOSE.

**Migration requirements:** replace the old workstation-specific `PYTHONPATH` with a path derived from the repository root (pip installable is WIP). 

### Quantization and evaluation

Use `runner_quantize_and_test.sh`. Set its training identifiers to match the SavedModel you want to convert or evaluate.

| Command | Purpose |
| --- | --- |
| `bash runner_quantize_and_test.sh rep-data` | Save representative inputs for quantization calibration. |
| `bash runner_quantize_and_test.sh quantize-baseline` | Convert selected baseline models to TFLite. |
| `bash runner_quantize_and_test.sh quantize-md` | Convert selected model design configurations to TFLite. |
| `bash runner_quantize_and_test.sh quantize-mmcupose` | Convert selected mmcupose models to TFLite. |
| `bash runner_quantize_and_test.sh eval-baseline` | Evaluate selected baseline models. |
| `bash runner_quantize_and_test.sh eval-md` | Evaluate selected model design configurations. |
| `bash runner_quantize_and_test.sh eval-mmcupose` | Evaluate selected mmcupose models. |

**Run Parameters explained:**

| Parameter | Purpose |
| --- | --- |
| `MODEL_LIST_BASELINE` | Baseline architectures to evaluate: `large_baseline` or `tiny_baseline`. Quantization supports only `tiny_baseline`. |
| `TB_LIST_*` | Temporal backbones: `lstm`, `tcn`, or `srnn`. Applies to MD and MMCUPOSE. |
| `CASE_LIST_*` | Architecture variants, such as `GF_woa_1tb`. Applies to MD and MMCUPOSE. |
| `DATASET_LIST_*` | Datasets to quantize or evaluate, where supported. |
| `HPID_LIST_*` | Hyperparameter identifiers used to locate the trained models, such as `_set_A` or `_set_B`. |
| `DATA_SPEC_*` / `DATA_SPEC_LIST_*` | Model input dimensions; for example, `f16p64` means 16 frames × 64 points. |
| `QUANT_LIST_*` | Quantization modes: `int8`, `int8xint16`, or `dynamic`. Use `no_quant` for large-baseline float evaluation. |
| `SPLIT_LIST_*` | Dataset splits used for evaluation, such as `test`, `seen`, or `unseen`, where supported. |
| `DATASET_LIST_CONVERSION` | Datasets used to generate representative inputs for quantization calibration. |
| `DATA_SPEC` | Input dimensions of the representative dataset. Must match the model being quantized. |
| `REP_SPLIT` | Split supplying calibration samples (mars, mri, mmfi supports `train`, `val`, `test`. mmcupose further supports `seen` and `unseen`). |

* is a placeholder for BASELINE, MD, or MMCUPOSE. 

TFLite models are stored under `quantize_and_test/quant_models/`; calibration arrays under `quantize_and_test/rep_datasets/`. Evaluation prints accuracy metrics and writes reports to the log directory selected by the evaluation runner. The selected dataset, hyperparameter set, architecture, and input dimensions must match the saved model.

### Input sizing study

Once `runner_input_sizing_study.sh` and its Python modules are migrated, select `STUDY_CASES` from `reference`, `time_frames`, `point_clouds`, and `features`. The current study pipelines use MARS.

```bash
bash runner_input_sizing_study.sh train
bash runner_input_sizing_study.sh rep-data
bash runner_input_sizing_study.sh eval
bash runner_input_sizing_study.sh plot
```

The reference input is `f32p64` with `xyzrdi` channels. Each selected input configuration runs in a separate Python invocation for the configured epoch chunk.

## TFLite Micro

The customized [TFLite Micro fork](https://github.com/nuvolerosa/tflite-micro) contains custom operators and a host profiling runner under `externals/tflite-micro/runners_mmcupose/`.

### Build the custom kernels

This target can be built without exported models:

```bash
cd externals/tflite-micro
bazel build //runners_mmcupose:mmcupose_custom_kernels
cd ../..
```

### Export models and build the profiler

After quantization, export the TFLite files as C++ arrays and headers. From the repository root, once the export script has been migrated:

```bash
python quantize_and_test/runners/export_all.py \
  --src quantize_and_test/quant_models \
  --dst externals/tflite-micro/runners_mmcupose/models
```

Use the explicit destination above: the research export script still defaults to the old runner directory name. The exporter preserves the model directory structure and produces a `.cpp` and `.h` pair for each model.

Generate the registry **before** building the profiler:

```bash
cd externals/tflite-micro
python3 runners_mmcupose/generate_models_registry.py
bash runners_mmcupose/runner_build.sh
```

At least one exported model header is required. Whenever models are added, removed, or replaced, regenerate the registry and rebuild the profiler so the executable contains the updated models.

### Profile models

From `externals/tflite-micro`, run all models compiled into the registry:

```bash
bash runners_mmcupose/runner_profile_all_models.sh
```

To profile one model, pass its path relative to `runners_mmcupose/models/`, without the filename extension:

```bash
bash runners_mmcupose/runner_profile_one_model.sh \
  model_family/int8/model_name
```

Replace that example with an actual exported model path. Reports are written beneath `runners_mmcupose/logs/`, preserving the model directory structure. Registry generation excludes `compressed/dynamic/` by default.

The profiler uses generated inputs to measure execution and memory allocation on the machine running the executable. It does not evaluate pose accuracy. Host execution times are host measurements; measuring latency or power on a microcontroller requires a target-specific build and measurements on that hardware.
