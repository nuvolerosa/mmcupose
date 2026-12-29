/*
 * error_handling.cpp
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */

#include "error_handling.h"
#include "stm32746g_discovery.h"

void error_handler(void)
{
    BSP_LED_On(LED_GREEN);
    while (1) {
    }
}



