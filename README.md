# mmcupose

Radar point-cloud based 3D human pose estimation, with model training, TensorFlow Lite quantization and evaluation, and TensorFlow Lite Micro profiling.

## Repository status

The public repository currently contains the `mwpose3d` and customized `tflite-micro` submodules. The training, evaluation, input study, and environment files are being migrated from the research repository. The commands in those sections require the corresponding scripts and configuration files to be present; they are not yet runnable from a fresh clone of this repository.

## Getting started

```bash
git clone --recurse-submodules https://github.com/nuvolerosa/mmcupose.git
cd mmcupose
```

For an existing clone:

```bash
git submodule update --init --recursive
```

The TFLite Micro submodule currently uses an SSH URL, so cloning it requires GitHub SSH authentication. Each submodule is pinned to a specific commit.

Training and TensorFlow Lite conversion use the TensorFlow environment; dataset preparation uses the environment described by `mwpose3d`. Follow the [mwpose3d installation guide](externals/mwpose3d/docs/INSTALLATION.md) for its tools. The research training environment uses TensorFlow 2.14; its environment specification is pending migration. TFLite Micro profiling additionally requires Bazel and a C++ build toolchain.

## Dataset preparation

We use the dataset preparation tools provided by [mwpose3d](https://github.com/barrydoooit/mwpose3d) for **MARS**, **mRI**, and **MMFi**. Refer to its [public dataset preparation guide](externals/mwpose3d/docs/DATASET_PREPERATION.md) for download links, raw data layout, and preprocessing options. Credit for the original datasets belongs to their respective authors; `mwpose3d` provides the conversion tools.

Run the conversion commands from the submodule directory, using the paths to your downloaded datasets:

```bash
cd externals/mwpose3d

python tools/create_data.py mars \
  --root-path /path/to/MARS \
  --out-dir data/mars

python tools/create_data.py mri \
  --root-path /path/to/mRI/dataset_release \
  --out-dir data/mri

# MMFi: first align the filtered radar data, as described in the guide.
python tools/dataset_converters/mmfi_align_filtered.py \
  -d /path/to/mmfi/MMFi_Dataset \
  -f /path/to/mmfi/filtered_mmwave

python tools/create_data.py mmfi \
  --root-path /path/to/mmfi/MMFi_Dataset \
  --out-dir data/mmfi

cd ../..
```

The converters have interactive prompts. Match their choices to the training configuration: the existing MARS pipelines use the **with-outliers** variant (`woutlier`), and the existing MMFi pipelines use the `mmwave` modality. Record the split, coordinate transformation, and other conversion options when reporting experiments; different choices produce different datasets. In the upstream guide, the MMFi conversion command omits `.py`; use `tools/create_data.py` as above.

The existing training configurations expect:

```text
externals/mwpose3d/data/
├── mars/woutlier/
├── mri/
└── mmfi/
```

Prepared datasets contain HDF5 recordings and split metadata such as `info_train.pkl`, `info_val.pkl`, and, where provided, `info_test.pkl`. Check the selected pipeline configuration for the actual metadata file used for evaluation. Dataset files are prepared locally and are not supplied by cloning this repository.

## Training and testing with the shell runners

Run the shell scripts from the repository root in the appropriate Python environment. Each runner accepts a command as its first argument. Experiment options are edited in the arrays and variables at the top of the script, rather than appended as shell command arguments. Lists run sequentially over their selected combinations.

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

Use dataset identifiers `mars`, `mri`, or `mmfi` for this release. Hyperparameter identifiers such as `_set_A` and `_set_B` refer to configuration files; check those files for the actual training settings. Input specifications such as `f32p64` mean 32 frames with 64 points per frame.

Training is split into repeated Python invocations controlled by the shell runner. Each invocation resumes from the available checkpoint and runs up to the configured epoch chunk or stopping limit. `REPEATS` counts invocations, not independent training seeds. Checkpoints, exported SavedModels, and training history are written under the training log directories defined by the selected configuration.

Migration requirements: replace the old workstation-specific `PYTHONPATH` with a path derived from the repository root. The research runner also defines model design arrays with a `_QILA` suffix but reads `_MD` arrays in `train-md`; these names must be made consistent before using that command in the public repository.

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
