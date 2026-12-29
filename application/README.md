# mmcupose application layer

This directory contains the application-specific source code for the STM32F746G/IWR6843 human pose estimation system. It is not a standalone STM32CubeIDE project and requires an STM32F746G-DISCO integration project providing the necessary hardware support and third-party dependencies.

The directory includes:
- Radar communication protocol and configuration.
- Point-cloud preprocessing pipeline.
- Model runner and model arrays.
- LCD visualization.

The following instructions describe how to integrate the application-specific files and required dependencies into an STM32CubeIDE project to obtain firmware that can be compiled and flashed onto the target MCU.

## Directory contents

```text
Core/
  main.cpp                 Application entry point
  Cfg/                     Dataset, preprocessing, and radar configuration
  Models/                  Model selection, runner, and project-owned arrays
  Preprocessing/           Point-cloud transformation and padding pipeline
  Utils/                   UART, LCD, error, and SRAM helper code
host/
  cfg/                     Radar configuration files
```

### Required tools

1. STM32CubeIDE with the STM32F7 device support package (v1.18 is reccomended).
2. An ST-LINK connection to the STM32F746G-DISCO board.
3. A separately flashed IWR6843 radar running the TI mmWave demo ([Out-of-Box (OOB) demo](https://www.ti.com/tool/MMWAVE-SDK)).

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


## Building the firmware

Firstly, create a clean integration project:

1. Create a new STM32CubeIDE project for the STM32F746G-DISCO and STM32F746NGHx.
2. Keep the Cube-generated ST startup, system, HAL configuration, interrupt,
   linker, CMSIS, BSP, and utility files in that integration project.
3. Add the application files from this directory under the same `Core/` paths.
4. Add the following external source trees separately:
   - TensorFlow Lite Micro: `tensorflow/`
   - CMSIS-NN: `third_party/CMSIS-NN/`
   - FlatBuffers: `third_party/flatbuffers/`
   - gemmlowp: `third_party/gemmlowp/`
   - ruy: `third_party/ruy/`
5. Add include paths for the application `Core/`, TFLM root, CMSIS-NN, FlatBuffers,
   gemmlowp, ruy, CMSIS core/device headers, HAL headers, BSP headers, and font
   headers.
6. Compile the application C/C++ sources together with the required TFLM and
   CMSIS-NN sources. Do not add TFLM test sources or unused kernels.
7. Define `USE_HAL_DRIVER` and `STM32F746xx`, select the STM32F7 linker script,
   and use the CubeIDE GCC Arm toolchain.
8. Build the firmware and flash through ST-LINK.

This is the project reccomended structure:

```text
embedded/stm32f746g_iwr6843/
├── Core/                         # application layer
│   ├── Cfg/                      # copy application/Core/Cfg/
│   ├── Models/                   # copy application/Core/Models/
│   ├── Preprocessing/            # copy application/Core/Preprocessing/
│   ├── Utils/                    # copy application/Core/Utils/
│   ├── main.cpp                  # copy application/Core/main.cpp
│   ├── stm32f7xx_hal_conf.h
│   └── stm32f7xx_it.{c,h}
├── Core/Startup/                 # CubeIDE-generated startup files
├── Drivers/
│   ├── BSP/STM32746G-Discovery/  # Discovery board and LCD support
│   ├── CMSIS/                    # Arm CMSIS and STM32 device headers
│   └── STM32F7xx_HAL_Driver/     # STM32 HAL headers and sources
├── Utilities/
│   └── Fonts/                    # LCD font tables
├── tensorflow/                   # TensorFlow Lite Micro sources
├── third_party/
│   ├── CMSIS-NN/                 # Include/ and required Source/
│   ├── flatbuffers/              # FlatBuffers headers
│   ├── gemmlowp/                 # gemmlowp headers
│   └── ruy/                      # ruy headers and sources
├── .project                      # STM32CubeIDE metadata
├── .cproject                     # STM32CubeIDE build settings
├── STM32F746NGHx_FLASH.ld        # linker script
└── host/
    └── cfg/                      # optional radar configuration files
```

## Radar setup

The application does not include TI radar firmware. We use [Out-of-Box (OOB) demo](https://www.ti.com/tool/MMWAVE-SDK) to flash IWR6843 with our custom configuration before connecting with the microcontroller.


## Validation checklist

After flashing the microcontroller:

1. Confirm the STM32 reports the selected dataset and tensor arena size.
2. Confirm `Listening on data UART (UART7)...` appears.
3. Confirm `DATA bytes=... packets=...` increases continuously.
4. Confirm the LCD view button changes between the supported views.
5. Confirm `invoke=` increases when a complete temporal window is available.
6. If the radar is autonomous, verify the radar itself is streaming before
   diagnosing the STM32 application.

