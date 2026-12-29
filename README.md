# mmcupose

![mmcupose overview: mmWave radar point clouds, embedded preprocessing, and 3D pose inference](docs/assets/teaser.png)

mMCUpose is a mmWave-based 3D human pose estimation (HPE) system. In this repository you will find: 

1. How to design and train a deep learning model for mmWave-based HPE. 
2. The workflow for TensorFlow Lite (TFLite) quantization and evaluation.
3. The workflow for TensorFlow Lite Micro (TFLM) profiling. 
4. The deployment project on a STM32F746G MCU. [--> find here](TBD) 
5. Instructions and CAD for mounting your own system. [--> find here](https://github.com/nuvolerosa/mmcupose/tree/main/hardware) 

Check out mMCUpose demo on [Youtube](https://youtu.be/Ts2RyHDwH6w)!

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
conda activate tf214_gpu
```

The research training environment uses TensorFlow 2.14; TFLite Micro profiling additionally requires Bazel and a C++ build toolchain.

## Dataset preparation

We use the dataset preparation tools provided by [mwpose3d](https://github.com/barrydoooit/mwpose3d) for **MARS**, **mRI**, and **MMFi**. Refer to its [public dataset preparation guide](https://github.com/nuvolerosa/mmcupose/blob/main/externals/mwpose3d/docs/DATASET_PREPERATION.md) for download links, raw data layout, and preprocessing options. Credit for the original datasets belongs to their respective authors; `mwpose3d` provides the conversion tools.

The default pipelines look for prepared data under `externals/mwpose3d/data/`: `mars/woutlier/`, `mri/`, `mmfi/`, or `mmcupose/`, depending on the selected dataset. Prepare or link your datasets there before training or evaluation; cloning does not download the data.

## Training and testing with the shell runners

Use the three shell scripts in the appropriate Python environment. Each launcher resolves the repository root from its own location, so it can also be called by absolute path from another directory. Each runner accepts a command as its first argument. Experiment options are edited in the arrays and variables at the top of the script, rather than appended as shell command arguments. Lists run sequentially over their selected combinations.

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
| `TB_LIST_*` | Temporal backbones: `lstm`, `tcn`, or `srnn` for MD; only `tcn` for MMCUPOSE. |
| `CASE_LIST_*` | Architecture variants for MD; only `GF_woa_1tb` for MMCUPOSE. |
| `DATA_SPEC_*` | Input dimensions; for example, `f16p64` means 16 frames × 64 points. |
| `BASELINE_LIST` | Baseline architectures: `large_baseline` or `tiny_baseline`. |
| `REPEATS` | Number of training invocations, each resuming from the previous checkpoint. |

\* placeholder for BASELINE, MD, or MMCUPOSE.

No package installation or manual `PYTHONPATH` setup is required. Python runners resolve their imports, data paths, and output paths relative to this repository. For example:

```bash
bash /path/to/mmcupose/runner_quantize_and_test.sh eval-md
```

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

We report here the new parameters used in this phase. For all parameters listed above, training and testing option must match. 

| Parameter | Purpose |
| --- | --- |
| `QUANT_LIST_*` | Quantization modes: `int8`, `int8xint16`, or `dynamic`. Use `no_quant` for large-baseline float evaluation. |
| `SPLIT_LIST_*` | Dataset splits used for evaluation, such as `test`, `seen`, or `unseen`, where supported. |
| `REP_SPLIT` | Split supplying calibration samples (mars, mri, mmfi supports `train`, `val`, `test`. mmcupose further supports `seen` and `unseen`). |

\* is a placeholder for BASELINE, MD, or MMCUPOSE. 

TFLite models are stored under `quantize_and_test/quant_models/`; calibration arrays under `quantize_and_test/rep_datasets/`. Evaluation prints accuracy metrics and writes reports to the log directory selected by the evaluation runner. The selected dataset, hyperparameter set, architecture, and input dimensions must match the saved model.

### Input sizing study

Use `runner_input_sizing_study.sh` to study the effect of temporal window length, point-cloud size, and input features. The study uses **MARS** with hyperparameter configuration **`_set_A`**.

| Command | Purpose |
| --- | --- |
| `bash runner_input_sizing_study.sh train` | Train the selected input configurations. |
| `bash runner_input_sizing_study.sh rep-data` | Generate representative inputs for INT8 calibration. |
| `bash runner_input_sizing_study.sh eval` | Quantize each selected model to INT8 and evaluate both float and quantized accuracy. |
| `bash runner_input_sizing_study.sh plot` | Generate comparison plots from the evaluation reports. |

The study supports four groups:

| Study | Input configurations |
| --- | --- |
| `reference` | Full input: `f32p64` with `xyzrdi` channels. |
| `time_frames` | Vary the number of frames, keeping 64 points and all channels. |
| `point_clouds` | Vary the number of points, keeping 32 frames and all channels. |
| `features` | Vary the channels, keeping 32 frames and 64 points. |

**Run Parameters explained:**

| Parameter | Purpose |
| --- | --- |
| `TRAIN_STUDIES` / `EVAL_STUDIES` | Study groups to train or evaluate: `reference`, `time_frames`, `point_clouds`, or `features`. |
| `TIME_FRAMES_SPECS` | Shared input layouts for the temporal study, such as `f16p64`, `f8p64`, and `f4p64`. |
| `POINT_CLOUDS_SPECS` | Shared input layouts for the point-cloud study, such as `f32p32`, `f32p16`, and `f32p8`. |
| `FEATURES_SPECS` / `REP_DATA_SPEC_LIST`  | Shared feature combinations for the feature study, such as `xyz`, `xyzr`, or `xyzdi`. |
| `REP_DATASET` | Dataset supplying calibration samples. |
| `REP_CHANNEL_LIST` | Feature combinations requiring calibration files. Include every combination used by the selected models. |
| `REP_SPLIT` | Calibration split; use `train` or `val`. |

Calibration arrays are saved under `input_sizing_study/rep_datasets/`. Training outputs and evaluation reports are stored under `input_sizing_study/logs/mmcupose/`, grouped by study and configuration. Each evaluated model receives a `saved_model.tflite` file and an `eval.txt` report. Plots are saved under `input_sizing_study/logs/mmcupose/plots/`, using the measured `f32p64_xyzrdi` reference and IQR error bars.

### TFLM profiling

Our customized TFLite Micro script profiles tensor-arena allocation and operator timing on the host computer. Use the quantized `.tflite` models generated in `quantize_and_test/quant_models/`.

Install **Bazel 8.5.1** (the version pinned by the submodule) and a C++ build toolchain. Activate the TensorFlow environment for model export. From the repository root, export the models, build the profiler, and profile all exported models:

```bash
conda activate tf214_gpu
python quantize_and_test/runners/export_all.py --clean

cd externals/tflite-micro/runners_mmcupose
bash runner_build.sh
bash runner_profile_all_models.sh
```

The exporter creates `.cpp`/`.h` model arrays under `externals/tflite-micro/runners_mmcupose/models/` and regenerates `models_registry.h`. `--clean` removes previous generated arrays before exporting the current models. **Rebuild the profiler after every export**, because the arrays and registry are compiled into the executable.

To profile one model, pass its exported path relative to `models/`, without the `.cpp` or `.h` extension. For example, from `runners_mmcupose/`:

```bash
bash runner_profile_one_model.sh \
  model_design/int8/GF_woa_1tb/md_i8_mars_e300_GF_woa_1tb_srnn_set_A
```

Use the path printed by the exporter for your selected model. Reports are written to `externals/tflite-micro/runners_mmcupose/logs/`, preserving the exported model's subdirectory structure. Each report includes per-operator timing ticks and allocator memory statistics from an invocation with random input.

Host timing is not STM32 inference latency. Measure latency on the target board for deployment results; tensor-arena statistics also do not represent the entire firmware RAM usage.
