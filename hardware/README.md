# Hardware setup

The mmcupose prototype combines a TI mmWave radar with an STM32 microcontroller for embedded preprocessing and 3D human pose inference.

## Hardware used

| Component | Role | Reference |
| --- | --- | --- |
| **STM32F746G-DISCO** | Runs preprocessing and pose inference; provides the onboard LCD. | [UM1907 board manual](https://www.st.com/resource/en/user_manual/um1907-discovery-kit-with-stm32f746ng-mcu-stmicroelectronics.pdf) |
| **TI IWR6843ISK** | Captures mmWave radar measurements and produces the point-cloud stream using the radar firmware. | [SWRU546E sensor EVM guide](https://www.ti.com/lit/ug/swru546e/swru546e.pdf) |
| **TI MMWAVEICBOOST** | Carrier board for the radar module, exposing the communication headers used below. | [SWRU546E carrier-board guide](https://www.ti.com/lit/ug/swru546e/swru546e.pdf) |
| **Jumper wires** | Connect the radar configuration UART, data UART, and common ground to the STM32 board. | — |
| **3D-printed mount** | Holds the boards together and provides a tripod attachment. | [OpenSCAD source](tripod_mount.scad) |

![Prototype components and UART wiring](images/hw_components.png)

## Suggested communication wiring

The following connections reproduce the prototype shown above. TI connector references refer to the **MMWAVEICBOOST** carrier; STM32 references refer to the **STM32F746G-DISCO** headers.

| Connection | MMWAVEICBOOST | STM32F746G-DISCO | Direction | Baud rate |
| --- | --- | --- | --- | --- |
| Radar point-cloud data | J6, pin 9 | CN5, A5 | Radar → STM32 | **468080** |
| Radar CLI commands | J5, pin 7 | CN4, D1 | STM32 → radar | **115200** |
| Radar CLI responses | J5, pin 5 | CN4, D0 | Radar → STM32 | **115200** |
| Common ground | J6, pin 2 | CN7, GND | Ground reference | — |

## 3D-printable mount

This directory includes:

- [`mount.stl`](mount.stl): the exported mesh for 3D printing.
- [`tripod_mount.scad`](tripod_mount.scad): the editable OpenSCAD source, including board dimensions, mounting-hole positions, cable openings, and the tripod attachment.

Additional views are available in [`images/`](images/), including the [assembled orientation](images/v_inuse.png), [front](images/plan_front.png), and [back](images/plan_back.png).
