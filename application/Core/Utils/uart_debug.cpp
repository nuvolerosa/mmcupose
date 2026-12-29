/*
 * uart_debug.cpp
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */

/* Include libraries */
#include "uart_debug.h"
#include "error_handling.h"
#include "stm32746g_discovery.h"
#include <cstring>

/* Define variables */
UART_HandleTypeDef DebugUartHandler;

/* Define functions */
void uart_debug_init(void)
{
    DebugUartHandler.Instance 						= DISCOVERY_COM1;
    DebugUartHandler.Init.BaudRate 					= DEBUG_UART_BAUD;
    DebugUartHandler.Init.WordLength 				= UART_WORDLENGTH_8B;
    DebugUartHandler.Init.StopBits 					= UART_STOPBITS_1;
    DebugUartHandler.Init.Parity 					= UART_PARITY_NONE;
    DebugUartHandler.Init.HwFlowCtl 				= UART_HWCONTROL_NONE;
    DebugUartHandler.Init.Mode 						= UART_MODE_TX_RX;
    DebugUartHandler.AdvancedInit.AdvFeatureInit 	= UART_ADVFEATURE_NO_INIT;

    if (HAL_UART_Init(&DebugUartHandler) != HAL_OK) {
        error_handler();
    }
}

void uart_print_line(const char* s)
{
    const size_t n = std::strlen(s);
    if (n > 0) {
        (void)HAL_UART_Transmit(&DebugUartHandler, const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(s)),
                                static_cast<uint16_t>(n), HAL_MAX_DELAY);
    }
    static const char kCrLf[] = "\r\n";
    (void)HAL_UART_Transmit(&DebugUartHandler, const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(kCrLf)), 2u,
                            HAL_MAX_DELAY);
}

