# mmcupose application layer

This directory contains the application-owned part of the STM32F746G/IWR6843
pose-estimation demo. It is intentionally separate from the vendor integration
project in `../embedded/`.

The files in this directory are distributed under the repository MIT License.
They include the radar protocol code, preprocessing pipeline, model runner,
LCD visualization, model arrays, dataset configuration, and host-side utilities.

## Important licensing boundary

This directory does **not** redistribute the following external components:

- STM32CubeF7 HAL, BSP, CMSIS device files, startup files, linker scripts, or
  STM32 utilities;
- Arm CMSIS-NN;
- TensorFlow Lite Micro;
- FlatBuffers, gemmlowp, or ruy;
- the TI IWR6843 mmWave firmware;
- the Python `pyserial` package itself.

Those dependencies retain their own licenses and must be obtained separately.
The MIT license in this directory applies only to the files actually present
here. Do not copy the vendor-generated STM32 files into this directory and
relicense them as MIT.

## Directory contents

```text
Core/
  main.cpp                 Application entry point
  Cfg/                     Dataset, preprocessing, and radar configuration
  Models/                  Model selection, runner, and project-owned arrays
  Preprocessing/           Point-cloud transformation and padding pipeline
  Utils/                   UART, LCD, error, and SRAM helper code
host/
  collect_pc.py            Host radar point-cloud bridge
  cfg/                     Radar configuration files
  requirements.txt         Host Python dependencies
LICENSE                    MIT License for this application layer
```

The generated model arrays under `Core/Models/` are project-owned artifacts and
are covered by the repository MIT License. They are not TensorFlow Lite Micro
source code.

## What is required to build

The application layer is deliberately source-only; it is not a standalone
CubeIDE project. A build requires an STM32F746G-DISCO integration project that
provides the hardware and third-party files listed below.

### Required tools

1. STM32CubeIDE with the STM32F7 device support package.
2. The GNU Arm Embedded toolchain supplied by CubeIDE (`arm-none-eabi-*`).
3. Python 3.10 or newer for the host tools.
4. An ST-LINK connection to the STM32F746G-DISCO board.
5. A separately flashed IWR6843 radar running the compatible TI mmWave demo.

### Required external source trees

Provide these outside this application directory:

| Dependency | Used for | License |
|---|---|---|
| STM32CubeF7 | HAL, BSP, CMSIS device support, startup, linker integration | ST component licenses |
| Arm CMSIS | Cortex-M7 core headers | Apache-2.0 |
| TensorFlow Lite Micro | Embedded inference runtime | Apache-2.0 |
| CMSIS-NN | Arm-optimized kernels | Apache-2.0 |
| FlatBuffers | TFLM model/schema support | Apache-2.0 |
| gemmlowp | TFLM numerical support | Apache-2.0 |
| ruy | TFLM numerical support | Apache-2.0 |
| TI IWR6843 mmWave demo | Radar firmware and point-cloud producer | TI terms |
| pyserial | Host serial communication | BSD-3-Clause |

Use the existing full integration project under `../embedded/` as a reference
for the expected STM32CubeIDE settings and source selection. That directory is
not part of this application-only distribution.

## Building the firmware

### Option A: use the existing local integration project

This is the simplest route for development. The integration project already
contains the CubeIDE metadata, vendor files, linker script, and external
runtime sources.

1. Open the STM32CubeIDE project at:

   ```text
   ../embedded/stm32f746g_iwr6843/
   ```

2. Import it as an existing STM32CubeIDE project.
3. Copy the application layer into the integration project, preserving the
   relative paths. For example:

   ```bash
   APP=/path/to/mmcupose/application
   FW=/path/to/mmcupose/embedded/stm32f746g_iwr6843

   cp "$APP/Core/main.cpp" "$FW/Core/main.cpp"
   cp -a "$APP/Core/Cfg/." "$FW/Core/Cfg/"
   cp -a "$APP/Core/Models/." "$FW/Core/Models/"
   cp -a "$APP/Core/Preprocessing/." "$FW/Core/Preprocessing/"
   cp -a "$APP/Core/Utils/." "$FW/Core/Utils/"
   ```

4. In `Core/Models/CONTROL.h`, select exactly one dataset/model pair.
5. Choose the radar startup mode:
   - `CONTROL_RADAR_LISTEN_ONLY=1` when the radar is already autonomous and
     streaming;
   - `CONTROL_RADAR_SEND_CONFIG=1` when the STM32 should configure the radar
     through the CLI UART.
6. Build the `Debug` or `Release` configuration in CubeIDE.
7. Flash the resulting `IWR6843_to_F746G.elf` through ST-LINK.

The current listen-only configuration expects the radar data UART at
`460800` baud and the STM32 debug VCP at `230400` baud. The radar CLI, when
used, is `115200` baud.

### Option B: create a clean integration project

To build without the local reference project:

1. Create a new STM32CubeIDE project for the STM32F746G-DISCO and STM32F746NGHx.
2. Keep the CubeMX-generated ST startup, system, HAL configuration, interrupt,
   linker, CMSIS, BSP, and utility files in that integration project.
3. Add the application files from this directory under the same `Core/` paths.
4. Add the external TFLM and numerical-runtime source trees separately.
5. Add include paths for the application `Core/`, TFLM root, CMSIS-NN, FlatBuffers,
   gemmlowp, ruy, CMSIS core/device headers, HAL headers, BSP headers, and font
   headers.
6. Compile the application C/C++ sources together with the required TFLM and
   CMSIS-NN sources. Do not add TFLM test sources or unused kernels.
7. Define `USE_HAL_DRIVER` and `STM32F746xx`, select the STM32F7 linker script,
   and use the CubeIDE GCC Arm toolchain.
8. Build and flash through ST-LINK.

The exact TFLM operator set is selected in `Core/Models/model_runner.cpp`.
The mmcupose model is a TCN and uses the TCN operator resolver.

## Radar setup

The application does not include TI radar firmware. Flash the compatible
IWR6843 firmware separately, put the radar in functional mode, and connect the
radar data UART to STM32 UART7. For autonomous operation, use the corresponding
TI configuration/autostart image and leave `CONTROL_RADAR_LISTEN_ONLY=1`.

If the STM32 sends the configuration, select `CONTROL_RADAR_SEND_CONFIG=1`,
connect the CLI UART to USART6, and ensure the radar CLI is wired separately
from the data UART.

## Host-side tools

Create a virtual environment and install only the host dependency:

```bash
cd /path/to/mmcupose
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r application/host/requirements.txt
```

List serial ports:

```bash
python3 application/host/collect_pc.py --list-ports
```

Parse radar frames without forwarding them to the STM32:

```bash
python3 application/host/collect_pc.py \
  --radar-data /dev/ttyACM1 \
  --radar-only
```

Forward radar frames to the STM32 VCP:

```bash
python3 application/host/collect_pc.py \
  --radar-data /dev/ttyACM1 \
  --stm32 /dev/ttyACM0
```

The default host settings are radar data `460800` baud and STM32 VCP
`230400` baud. Use `--radar-data-baud` if the radar firmware uses a different
configured data rate.

## Validation checklist

After flashing:

1. Confirm the STM32 reports the selected dataset and tensor arena size.
2. Confirm `Listening on data UART (UART7)...` appears.
3. Confirm `DATA bytes=... packets=...` increases continuously.
4. Confirm the LCD view button changes between the supported views.
5. Confirm `invoke=` increases when a complete temporal window is available.
6. If the radar is autonomous, verify the radar itself is streaming before
   diagnosing the STM32 application.

## Reproducibility note

Record the versions of STM32CubeF7, TFLM, CMSIS-NN, the TI radar firmware,
CubeIDE, and the selected model when publishing measurements. The application
source alone is not sufficient to reproduce a binary without those external
components and their build settings.
