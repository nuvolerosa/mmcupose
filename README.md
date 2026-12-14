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
TRHP_LIST=(_set_A)
```

**Run Parameters explained:**

| Parameter | Used for |
| --- | --- |
| `BASELINE_LIST` | Baseline architectures to train: `large_baseline` or `tiny_baseline`. |
| `DATASET_LIST` | Datasets used for baseline training. |
| `TRHP_LIST` | Hyperparameter configurations used for baseline training, such as `_set_A` or `_set_B`. |
| `IDX_LIST_MD` | Temporal backbones used in the model-design study: `lstm`, `tcn`, or `srnn`. |
| `CASE_LIST_MD` | Architecture variants used in the model-design study, such as `GF_woa_1tb` or `BGF_woa_1tb`. |
| `DATASET_LIST_MD` | Datasets used in the model-design study: `mars`, `mri`, or `mmfi`. |
| `HPID_LIST_MD` | Hyperparameter configurations used in the model-design study. |
| `TB_LIST_MMCUPOSE` | Temporal backbones used for mmcupose training. |
| `CASE_LIST_MMCUPOSE` | Architecture variants used for mmcupose training. |
| `DATASET_LIST_MMCUPOSE` | Datasets used for mmcupose training. |
| `HPID_LIST_MMCUPOSE` | Hyperparameter configurations used for mmcupose training. |
| `DATA_SPEC_MMCUPOSE` | Input dimensions. For example, `f16p64` means 16 consecutive frames with 64 points per frame. |
| `REPEATS` | Number of Python training invocations, selected automatically for each dataset. Each invocation resumes its checkpoint and trains another epoch chunk. |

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

Quantization uses the `Q_*` option groups; evaluation has separate option groups. Generating representative inputs does not train a model. Use **training data** for calibration and match its dataset, input dimensions, channels, and split filename to the quantizer's expectations. Do not use the test set for calibration.

For example, select float MARS baseline evaluation with:

```bash
BASELINE_LIST=(large_baseline)
DATASET_LIST=(mars)
HPID_LIST=(_set_A)
SPLIT_LIST=(test)
QUANT_LIST=(no_quant)
```

Then run:

```bash
bash runner_quantize_and_test.sh eval-baseline
```

Quantization modes and split support depend on the selected Python runner. Where subject-based splits are available, `seen` contains subjects shared with training, `unseen` contains subjects absent from training, and `test` contains both. The public dataset converters retain their own split protocols; these labels do not imply that every dataset provides separate seen and unseen metadata.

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
