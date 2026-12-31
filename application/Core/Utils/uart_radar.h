/*
 * uart_radar.h
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */

#ifndef UART_RADAR_H_
#define UART_RADAR_H_

/* Include libraries */
#include "stm32f7xx_hal.h"
#include <stdbool.h>

/* Define Macros */
#ifndef RADAR_CLI_BAUD
#define RADAR_CLI_BAUD 115200u
#endif

#ifndef RADAR_DATA_BAUD
#define RADAR_DATA_BAUD 921600u
#endif

#ifndef REPLY_CAP
#define REPLY_CAP 384u
#endif

#ifndef RX_DATA_BUF_CAP
#define RX_DATA_BUF_CAP 8192u
#endif

#ifndef DATA_IRQ_RX_CAP
#define DATA_IRQ_RX_CAP 16384u /* ~178 ms @ 921600; covers NN+LCD block */
#endif

#ifndef HEADER_LEN
#define HEADER_LEN 40u
#endif

#ifndef RADAR_MAX_POINTS
#define RADAR_MAX_POINTS 64u  /* match TARGET_NUM_POINTS / f16p64 models */
#endif

#ifndef RADAR_FLOATS_PER_POINT
#define RADAR_FLOATS_PER_POINT 5u  /* x y z doppler snr */
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Declare variables */
extern UART_HandleTypeDef CLIUartHandler;
extern UART_HandleTypeDef DataUartHandler;

/* Declare functions */
void uart_CLI_init(void);
void uart_data_init(void);

void CLI_send_config(void);
uint32_t data_uart_drain(void);
uint32_t data_uart_rx_len(void);
uint32_t data_uart_irq_used(void);
uint32_t data_uart_total_bytes(void);
uint32_t data_uart_ore_count(void);
uint32_t data_uart_fe_count(void);
uint32_t data_uart_ne_count(void);
uint32_t data_uart_drop_count(void);
uint32_t data_uart_packet_count(void);
uint32_t data_uart_bad_packet_count(void);
uint32_t data_uart_recovery_count(void);
uint32_t data_uart_hw_cr1(void);
uint32_t data_uart_hw_isr(void);
uint32_t data_uart_nvic_enabled(void);
uint32_t data_uart_rx_pin_high(void);
void data_uart_recover(void);
void data_uart_irq_handler(void); /* called from UART7_IRQHandler */
bool take_one_frame(uint32_t* frame_num, uint32_t* n_points, float* pc);
void print_pc_debug(bool* got_frame, uint32_t* t0, uint32_t dt, uint32_t last_fnum, uint32_t last_npts, float* pc);

#ifdef __cplusplus
}
#endif

#endif /* UART_RADAR_H_ */
