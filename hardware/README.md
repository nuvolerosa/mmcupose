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

## Switch and SOP configurations

The tables summarize the demo procedure. **ON/OFF** refers to the switch marking; **closed/open** means an SOP jumper is fitted/removed. After selecting the configuration, apply power and press **S2** for the standalone radar or **NRST** when using MMWAVEICBOOST.

### Radar switches

| Configuration | S1.1 | S1.2 | S1.3 | S1.4 | S1.5 | S1.6 |
| --- | --- | --- | --- | --- | --- | --- |
| Standalone radar: flash | ON | OFF | ON | ON | OFF | OFF |
| Standalone radar: operational | OFF | OFF | ON | ON | OFF | OFF |
| Radar with ICBOOST: all configurations below | OFF | OFF | OFF | OFF | ON | OFF |

### MMWAVEICBOOST switches

| Switch | Flash via USB | Operational via USB | Operational via jumper wires |
| --- | --- | --- | --- |
| S1.1 | OFF | OFF | OFF |
| S1.2 | ON | ON | ON |
| S1.3 | ON | ON | OFF |
| S1.4 | ON | ON | ON |
| S1.5 | ON | ON | OFF |
| S1.6 | ON | ON | OFF |
| S1.7 | ON | ON | OFF |
| S1.8 | ON | ON | ON |
| S1.9 | OFF | OFF | ON |
| S1.10 | OFF | OFF | OFF |
| S1.11 | ON | ON | OFF |
| S1.12 | ON | ON | ON |

### MMWAVEICBOOST SOP jumpers

| Configuration | SOP0 | SOP1 | SOP2 |
| --- | --- | --- | --- |
| Flash via USB | Closed | Open | Closed |
| Operational via USB | Closed | Open | Open |
| Operational via jumper wires | Closed | Open | Open |

Use **Operational via jumper wires** for the STM32 communication wiring shown above. After flashing through ICBOOST, change SOP2 from closed to open and reset before running the radar.

**Source numbering note:** the demo procedure repeats `S1.5` in several switch-table headers. The tables above interpret the six radar positions as S1.1-S1.6 and the twelve ICBOOST positions as S1.1-S1.12, preserving the listed ON/OFF order. Confirm that numbering against the board markings.

## 3D-printable mount

This directory includes:

- [`mount.stl`](mount.stl): the exported mesh for 3D printing.
- [`tripod_mount.scad`](tripod_mount.scad): the editable OpenSCAD source, including board dimensions, mounting-hole positions, cable openings, and the tripod attachment.

Additional views are available in [`images/`](images/), including the [assembled orientation](images/v_inuse.png), [front](images/plan_front.png), and [back](images/plan_back.png).
