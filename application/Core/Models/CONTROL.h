#ifndef MODELS_CONTROL_H_
#define MODELS_CONTROL_H_

/*
 * Radar startup mode.
 *
 * SEND_CONFIG: initialize USART6 and configure/start the radar from STM32.
 * LISTEN_ONLY: do not touch the radar CLI; expect autonomous radar firmware
 *              and receive its point clouds on UART7.
 *
 * Select exactly one mode by setting its macro to 1 and the other to 0.
 */
#define CONTROL_RADAR_SEND_CONFIG  0
#define CONTROL_RADAR_LISTEN_ONLY  1

#if (CONTROL_RADAR_SEND_CONFIG + CONTROL_RADAR_LISTEN_ONLY) != 1
#error "Select exactly one radar startup mode in Models/CONTROL.h"
#endif

/* The application currently contains one model: the mmcupose TCN. */
#define CONTROL_DATASET_MMCUPOSE  1

#if !CONTROL_DATASET_MMCUPOSE
#error "Enable the mmcupose model in Models/CONTROL.h"
#endif

#include "Models/mmcupose.h"
#define CONTROL_MODEL_DATA  mmcupose
#define CONTROL_MODEL_LEN   mmcupose_len
#define CONTROL_DATASET_NAME "mmcupose"
#define CONTROL_TRANS_XYZ       { 0.00000f, -1.92000f, 0.00000f}
#define CONTROL_ROTATE_XYZ      { 0.00000f,  0.00000f, 0.00000f}
#define CONTROL_DISPLAY_IN_RADAR_FRAME 0
#define CONTROL_NORMALISE_MEAN  {-0.00096f, 43.60179f}
#define CONTROL_NORMALISE_STD   { 0.49076f, 63.31943f}

#endif /* MODELS_CONTROL_H_ */
