/*
 * uart_debug.h
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */

#ifndef UTILS_UART_DEBUG_H_
#define UTILS_UART_DEBUG_H_

/* Include libraries */
#include "stm32f7xx_hal.h"

/* Default ST-link VCP baud */
#ifndef DEBUG_UART_BAUD
#define DEBUG_UART_BAUD 230400u
#endif

/* Declare variables */
extern UART_HandleTypeDef DebugUartHandler;

/* Declare functions */
void uart_debug_init(void);
void uart_print_line(const char* s);

#endif /* UTILS_UART_DEBUG_H_ */
