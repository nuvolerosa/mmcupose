# Hardware setup

The mmcupose prototype combines a TI mmWave radar with an STM32 microcontroller for embedded preprocessing and 3D human pose inference.

## Hardware used

| Component | Role |
| --- | --- |
| **STM32F746G-DISCO** | Runs preprocessing and pose inference; provides the onboard LCD. |
| **TI IWR6843ISK** | Captures mmWave radar measurements and produces the point-cloud stream using the radar firmware. |
| **TI MMWAVEICBOOST** | Carrier board for the radar module, exposing the communication headers used below. |
| **Jumper wires** | Connect the radar configuration UART, data UART, and common ground to the STM32 board. |
| **3D-printed mount** | Holds the boards together and provides a tripod attachment. |

![Prototype components and UART wiring](images/hw_components.png)

## Suggested communication wiring

The following connections reproduce the prototype shown above. TI connector references refer to the **MMWAVEICBOOST** carrier; STM32 references refer to the **STM32F746G-DISCO** headers.

| Connection | MMWAVEICBOOST | STM32F746G-DISCO | Direction | Baud rate |
| --- | --- | --- | --- | --- |
| Radar point-cloud data | J6, pin 9 | CN5, A5 | Radar → STM32 | **468080** |
| Radar CLI commands | J5, pin 7 | CN4, D1 | STM32 → radar | **115200** |
| Radar CLI responses | J5, pin 5 | CN4, D0 | Radar → STM32 | **115200** |
| Common ground | J6, pin 2 | CN7, GND | Ground reference | — |

The data-UART rate is **468080 baud**, as used by this prototype. Configure matching rates on both devices. The CLI uses a separate UART from the point-cloud stream; on the STM32, D1 and D0 are USART6 TX and RX, respectively.

Configure the STM32 receive peripheral for the CN5/A5 connection and the carrier's UART routing to match the firmware and board revision. Check connector numbering before wiring, since the photograph shows the assembly from behind. These are logic-level UART connections, not RS-232. Power each board through its supported power input; the table specifies communication connections, not a power supply connection.

For connector pinouts, routing, and power requirements, refer to the [TI MMWAVEICBOOST and antenna-module guide](https://www.ti.com/lit/ug/swru546e/swru546e.pdf) and the [STM32F746G-DISCO user manual](https://www.st.com/resource/en/user_manual/um1907-discovery-kit-with-stm32f746ng-mcu-stmicroelectronics.pdf).

## 3D-printable mount

This directory includes:

- [`mount.stl`](mount.stl): the exported mesh for 3D printing.
- [`tripod_mount.scad`](tripod_mount.scad): the editable OpenSCAD source, including board dimensions, mounting-hole positions, cable openings, and the tripod attachment.

![Mount layout](images/layout_labelled.png)

The mount places the STM32 board and radar carrier side by side, with the STM32 LCD facing forward. The CAD source specifies M3 board fasteners and a captive **1/4″-20 nut** for the tripod connection. Check fastener lengths, clearances, and fit for your board revisions before assembly.

Print with the plate flat on the bed and the standoffs and foot facing upward, as described in the OpenSCAD source. The design is intended to print without supports; check the sliced model for your printer and material. Rotate the assembled mount upright for use.

Additional views are available in [`images/`](images/), including the [assembled orientation](images/v_inuse.png), [front](images/plan_front.png), and [back](images/plan_back.png).
