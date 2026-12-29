/*
 * uart_radar.cpp
 *
 *  Created on: Jul 27, 2026
 *      Author: nuvolerosa
 */

/* Include libraries */
#include "uart_radar.h"
#include "uart_debug.h"
#include "error_handling.h"
#include "Cfg/radar_cfg.h"

#include <cstdio>
#include <cstring>

/* Define variables */
UART_HandleTypeDef CLIUartHandler;
UART_HandleTypeDef DataUartHandler;

static uint8_t  rx_buf[RX_DATA_BUF_CAP];
static uint32_t rx_len 			= 0;
static const uint8_t kMagic[8] 	= {0x02,0x01,0x04,0x03,0x06,0x05,0x08,0x07};

/* IRQ ring: keeps absorbing bytes while NN/LCD block the main loop. */
static uint8_t irq_rx[DATA_IRQ_RX_CAP];
static volatile uint32_t irq_w = 0;
static volatile uint32_t irq_r = 0;
static volatile uint32_t irq_byte_count = 0;
static volatile uint32_t ore_count = 0;
static volatile uint32_t fe_count = 0;
static volatile uint32_t ne_count = 0;
static volatile uint32_t irq_drop_count = 0;
static uint32_t recovery_count = 0;
static uint32_t packet_count = 0;
static uint32_t bad_packet_count = 0;

/* CLI diagnostics survive retries so a final timeout can distinguish a quiet
 * wire from wrong-baud/framing trouble. */
static uint32_t cli_rx_byte_count = 0u;
static uint32_t cli_ore_count = 0u;
static uint32_t cli_fe_count = 0u;
static uint32_t cli_ne_count = 0u;

/* The radar and the STM32 are commonly powered at the same time.  The radar
 * needs considerably longer to boot, so do not make configuration depend on
 * one fixed delay.  sensorStop is idempotent and is therefore also our CLI
 * readiness probe. */
static constexpr uint32_t CLI_STARTUP_TIMEOUT_MS = 2000u;
static constexpr uint32_t CLI_STARTUP_RETRY_MS   = 250u;
static constexpr uint32_t CLI_COMMAND_TIMEOUT_MS = 800u;

enum class CLI_LineResult : uint8_t {
    Done,
    RadarError,
    Timeout,
    TxError
};

/* Define static functions */
static void CLI_rx_append(char* reply, uint32_t* n, uint32_t cap, uint8_t b)
{
    if (*n + 1u < cap) {
        reply[(*n)++] = static_cast<char>(b);
    }
}

/* Clear overrun/framing noise and empty the CLI RX FIFO.
 * Without this, a flooded mmWave boot banner sets ORE and HAL_UART_Receive
 * never returns HAL_OK again — every cfg line then times out. */
static void CLI_rx_clear(void)
{
    if (__HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_ORE)) {
        ++cli_ore_count;
        __HAL_UART_CLEAR_OREFLAG(&CLIUartHandler);
        (void)CLIUartHandler.Instance->RDR;
    }
    if (__HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_FE)) {
        ++cli_fe_count;
        __HAL_UART_CLEAR_FEFLAG(&CLIUartHandler);
        (void)CLIUartHandler.Instance->RDR;
    }
    if (__HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_NE)) {
        ++cli_ne_count;
        __HAL_UART_CLEAR_NEFLAG(&CLIUartHandler);
        (void)CLIUartHandler.Instance->RDR;
    }
    {
        uint8_t b = 0;
        while (HAL_UART_Receive(&CLIUartHandler, &b, 1u, 2u) == HAL_OK) {
            ++cli_rx_byte_count;
        }
    }
}

static bool CLI_rx_byte(uint8_t* b, uint32_t timeout_ms)
{
    const HAL_StatusTypeDef st = HAL_UART_Receive(&CLIUartHandler, b, 1u, timeout_ms);
    if (st == HAL_OK) {
        ++cli_rx_byte_count;
        return true;
    }
    /* Recover from overrun so later bytes can still be read. */
    if (__HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_ORE) ||
        __HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_FE) ||
        __HAL_UART_GET_FLAG(&CLIUartHandler, UART_FLAG_NE)) {
        CLI_rx_clear();
    }
    return false;
}

/* Send one CLI line (no CR/LF in `line`) and collect the reply.
 *
 * The TI command UART echoes received characters.  Sending an entire long
 * command in one blocking HAL call would overrun the STM32 RX register, so
 * transmit one character and drain its echo before sending the next one. */
static CLI_LineResult CLI_send_line(const char* line, char* reply, uint32_t reply_cap,
                                    uint32_t wait_ms){

	// Define variables
    uint32_t n = 0;

    // Sanity check
    if (reply == nullptr || reply_cap == 0u) {
        return CLI_LineResult::TxError;
    }else{
    	reply[0] = '\0';
    }

    // Send command characters, drain echo as we go
    for (size_t i = 0; line[i] != '\0'; ++i) {

        uint8_t tx = static_cast<uint8_t>(line[i]);
        if (HAL_UART_Transmit(&CLIUartHandler, &tx, 1u, 100u) != HAL_OK) {
            reply[n] = '\0';
            return CLI_LineResult::TxError;
        }
        uint8_t b = 0;
		while (CLI_rx_byte(&b, 5u)) {
			CLI_rx_append(reply, &n, reply_cap, b); // Remove after debug
		}
    }

    // Send end of cfg line for the radar
    const uint8_t crlf[2] = { '\r', '\n' };
    for (size_t i = 0; i < 2u; ++i) {
        uint8_t tx = crlf[i];
        if (HAL_UART_Transmit(&CLIUartHandler, &tx, 1u, 100u) != HAL_OK) {
            reply[n] = '\0';
            return CLI_LineResult::TxError;
        }
        uint8_t b = 0;
        while (CLI_rx_byte(&b, 5u)) {
        	CLI_rx_append(reply, &n, reply_cap, b); // Remove after debug
        }
    }

    // Wait for Done / Error
    const uint32_t t0 = HAL_GetTick();
    while ((HAL_GetTick() - t0) < wait_ms && n + 1u < reply_cap) {
        uint8_t b = 0;
        if (CLI_rx_byte(&b, 20u)) {
        	CLI_rx_append(reply, &n, reply_cap, b); // Remove after debug
            reply[n] = '\0';
            if (std::strstr(reply, "Error") != nullptr) {
                return CLI_LineResult::RadarError;
            }
            if (std::strstr(reply, "Done") != nullptr) {
                HAL_Delay(20);
                while (CLI_rx_byte(&b, 5u)) {
                	CLI_rx_append(reply, &n, reply_cap, b); // Remove after debug
                }
                reply[n] = '\0';
                return CLI_LineResult::Done;
            }
        }
    }
    reply[n] = '\0';
    return (std::strstr(reply, "Done") != nullptr) ? CLI_LineResult::Done
                                                     : CLI_LineResult::Timeout;

}

/* Wait until the radar CLI really executes a command.  This works whether the
 * radar was powered before, after, or at the same time as the STM32. */
static CLI_LineResult CLI_wait_until_ready(char* reply, uint32_t reply_cap)
{
    const uint32_t started_at = HAL_GetTick();
    uint32_t attempt = 0u;

    {
        char msg[72];
        std::snprintf(msg, sizeof(msg), "Waiting for radar CLI (up to %lu ms)...",
                      static_cast<unsigned long>(CLI_STARTUP_TIMEOUT_MS));
        uart_print_line(msg);
    }

    while ((HAL_GetTick() - started_at) < CLI_STARTUP_TIMEOUT_MS) {
        ++attempt;
        CLI_rx_clear();

        const CLI_LineResult result = CLI_send_line("sensorStop", reply, reply_cap,
                                                     CLI_COMMAND_TIMEOUT_MS);
        if (result == CLI_LineResult::Done) {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "Radar CLI ready after %lu ms (%lu attempt%s)",
                          static_cast<unsigned long>(HAL_GetTick() - started_at),
                          static_cast<unsigned long>(attempt), attempt == 1u ? "" : "s");
            uart_print_line(msg);
            return CLI_LineResult::Done;
        }

        /* A real CLI error proves that the UART path is alive.  Retrying the
         * same valid command would hide a wrong/incompatible radar firmware. */
        if (result == CLI_LineResult::RadarError) {
            uart_print_line("Radar CLI answered, but rejected sensorStop:");
            uart_print_line(reply);
            return CLI_LineResult::RadarError;
        }
        if (result == CLI_LineResult::TxError) {
            uart_print_line("USART6 transmit failed while probing radar CLI");
            return CLI_LineResult::TxError;
        }

        HAL_Delay(CLI_STARTUP_RETRY_MS);
    }

    return CLI_LineResult::Timeout;
}

static void CLI_print_diagnostics(void)
{
    char msg[144];
    const char* const pc7_level = ((GPIOC->IDR & GPIO_PIN_7) != 0u) ? "HIGH" : "LOW";
    std::snprintf(msg, sizeof(msg),
                  "USART6 diag: RX=%lu ORE=%lu FE=%lu NE=%lu PC7=%s",
                  static_cast<unsigned long>(cli_rx_byte_count),
                  static_cast<unsigned long>(cli_ore_count),
                  static_cast<unsigned long>(cli_fe_count),
                  static_cast<unsigned long>(cli_ne_count), pc7_level);
    uart_print_line(msg);
}

static int find_magic(void)
{
	if (rx_len < sizeof(kMagic)) {
		return -1;
	}
	for (uint32_t i = 0; i + sizeof(kMagic) <= rx_len; ++i) {
		if (std::memcmp(&rx_buf[i], kMagic, sizeof(kMagic)) == 0) {
			return static_cast<int>(i);
		}
	}
	return -1;
}


/* Define functions */
void uart_CLI_init(void)
{
    CLIUartHandler.Instance = USART6;
    CLIUartHandler.Init.BaudRate = RADAR_CLI_BAUD;
    CLIUartHandler.Init.WordLength = UART_WORDLENGTH_8B;
    CLIUartHandler.Init.StopBits = UART_STOPBITS_1;
    CLIUartHandler.Init.Parity = UART_PARITY_NONE;
    CLIUartHandler.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    CLIUartHandler.Init.Mode = UART_MODE_TX_RX;
    CLIUartHandler.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;

    if (HAL_UART_Init(&CLIUartHandler) != HAL_OK) {
        error_handler();
    }
}

void uart_data_init(void)
{
    DataUartHandler.Instance = UART7;
    DataUartHandler.Init.BaudRate = RADAR_DATA_BAUD;
    DataUartHandler.Init.WordLength = UART_WORDLENGTH_8B;
    DataUartHandler.Init.StopBits = UART_STOPBITS_1;
    DataUartHandler.Init.Parity = UART_PARITY_NONE;
    DataUartHandler.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    DataUartHandler.Init.Mode = UART_MODE_RX;
    DataUartHandler.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;

    if (HAL_UART_Init(&DataUartHandler) != HAL_OK) {
        error_handler();
    }

    /* RX IRQ so bytes are not lost during model_run / LCD (~60–100 ms). */
    HAL_NVIC_SetPriority(UART7_IRQn, 5, 0);
    HAL_NVIC_EnableIRQ(UART7_IRQn);
    __HAL_UART_ENABLE_IT(&DataUartHandler, UART_IT_RXNE);
    __HAL_UART_ENABLE_IT(&DataUartHandler, UART_IT_ERR);
}

void data_uart_recover(void)
{
    /* Reinitialize only the STM32 receiver.  This neither resets nor sends a
     * command to the radar, so it is safe in autonomous/listen-only mode. */
    HAL_NVIC_DisableIRQ(UART7_IRQn);
    __HAL_UART_DISABLE_IT(&DataUartHandler, UART_IT_RXNE);
    __HAL_UART_DISABLE_IT(&DataUartHandler, UART_IT_ERR);
    (void)HAL_UART_DeInit(&DataUartHandler);

    /* Discard a partial packet/ring after a receiver restart and resynchronize
     * on the next TI magic word.  Lifetime diagnostics remain cumulative. */
    irq_w = 0u;
    irq_r = 0u;
    rx_len = 0u;
    recovery_count++;

    uart_data_init();
}

void CLI_send_config(void)
{
	char reply[REPLY_CAP];
	char msg[160];

    uart_print_line("Sending radar config");

    /* sensorStop is both the readiness probe and configuration line zero. */
    const CLI_LineResult startup_result = CLI_wait_until_ready(reply, sizeof(reply));
    if (startup_result != CLI_LineResult::Done) {
        if (startup_result == CLI_LineResult::Timeout) {
            char msg[88];
            std::snprintf(msg, sizeof(msg),
                          "!!! Radar CLI startup timeout: no valid reply within %lu ms",
                          static_cast<unsigned long>(CLI_STARTUP_TIMEOUT_MS));
            uart_print_line(msg);
            uart_print_line(reply[0] != '\0' ? reply : "(zero bytes received on USART6/PC7)");
        } else if (startup_result == CLI_LineResult::TxError) {
            uart_print_line("!!! Radar CLI startup failed: USART6 transmit error");
        } else {
            uart_print_line("!!! Radar CLI startup failed: sensorStop was rejected");
        }
        CLI_print_diagnostics();
        uart_print_line("HINT: ICBOOST S1 40-pin: 1OFF 2ON 3OFF 4ON 5OFF 6OFF 7OFF 8ON 9ON 10OFF 11OFF 12ON");
        uart_print_line("HINT: PC6->J5.7 PC7<-J5.5 GND-J5.4; data PF6<-J6.9");
        uart_print_line("WARN: CLI config aborted — continuing; ensure radar is already streaming");
        return;
    }
    uart_print_line(reply);

    for (unsigned i = 1; i < RADAR_CFG_LINE_COUNT; ++i){
    	const uint32_t wait_ms = (std::strcmp(RADAR_CFG_LINES[i], "sensorStart") == 0) ? 3000u : 800u;
    	CLI_rx_clear();
		const CLI_LineResult result = CLI_send_line(RADAR_CFG_LINES[i], reply, sizeof(reply), wait_ms);
		if (result != CLI_LineResult::Done){
    		std::snprintf(msg, sizeof(msg), "!!! Config fail @%u: %s", i, RADAR_CFG_LINES[i]);
    		uart_print_line(msg);
			if (result == CLI_LineResult::TxError) {
				uart_print_line("(USART6 transmit failed)");
			} else if (result == CLI_LineResult::RadarError) {
				uart_print_line(reply[0] != '\0' ? reply : "(radar returned Error)");
			} else {
				uart_print_line(reply[0] != '\0' ? reply : "(reply timeout — no bytes received)");
			}
    		uart_print_line("HINT: ICBOOST S1 40-pin: 1OFF 2ON 3OFF 4ON 5OFF 6OFF 7OFF 8ON 9ON 10OFF 11OFF 12ON");
    		uart_print_line("HINT: PC6->J5.7 PC7<-J5.5 GND-J5.4; data PF6<-J6.9");
    		/* Do not halt: allow data-UART demo if radar was already configured (e.g. via USB). */
    		uart_print_line("WARN: CLI config aborted — continuing; ensure radar is already streaming");
    		return;
    	}
        uart_print_line(reply);
    }

    uart_print_line("Config sent correctly");
}

void data_uart_irq_handler(void)
{
    if (__HAL_UART_GET_FLAG(&DataUartHandler, UART_FLAG_ORE)) {
        __HAL_UART_CLEAR_OREFLAG(&DataUartHandler);
        (void)DataUartHandler.Instance->RDR;
        ore_count++;
    }
    if (__HAL_UART_GET_FLAG(&DataUartHandler, UART_FLAG_FE)) {
        __HAL_UART_CLEAR_FEFLAG(&DataUartHandler);
        (void)DataUartHandler.Instance->RDR;
        fe_count++;
    }
    if (__HAL_UART_GET_FLAG(&DataUartHandler, UART_FLAG_NE)) {
        __HAL_UART_CLEAR_NEFLAG(&DataUartHandler);
        (void)DataUartHandler.Instance->RDR;
        ne_count++;
    }

    while (__HAL_UART_GET_FLAG(&DataUartHandler, UART_FLAG_RXNE)) {
        const uint8_t b = static_cast<uint8_t>(DataUartHandler.Instance->RDR & 0xFFu);
        irq_byte_count++;
        const uint32_t next = (irq_w + 1u) % DATA_IRQ_RX_CAP;
        if (next == irq_r) {
            irq_drop_count++;
            break; /* ring full */
        }
        irq_rx[irq_w] = b;
        irq_w = next;
    }
}

uint32_t data_uart_rx_len(void)
{
    return rx_len;
}

uint32_t data_uart_irq_used(void)
{
    const uint32_t w = irq_w;
    const uint32_t r = irq_r;
    if (w >= r) {
        return w - r;
    }
    return DATA_IRQ_RX_CAP - (r - w);
}

uint32_t data_uart_total_bytes(void)
{
    return irq_byte_count;
}

uint32_t data_uart_ore_count(void)
{
    return ore_count;
}

uint32_t data_uart_fe_count(void)
{
    return fe_count;
}

uint32_t data_uart_ne_count(void)
{
    return ne_count;
}

uint32_t data_uart_drop_count(void)
{
    return irq_drop_count;
}

uint32_t data_uart_packet_count(void)
{
    return packet_count;
}

uint32_t data_uart_bad_packet_count(void)
{
    return bad_packet_count;
}

uint32_t data_uart_recovery_count(void)
{
    return recovery_count;
}

uint32_t data_uart_hw_cr1(void)
{
    return DataUartHandler.Instance->CR1;
}

uint32_t data_uart_hw_isr(void)
{
    return DataUartHandler.Instance->ISR;
}

uint32_t data_uart_nvic_enabled(void)
{
    return NVIC_GetEnableIRQ(UART7_IRQn) != 0u ? 1u : 0u;
}

uint32_t data_uart_rx_pin_high(void)
{
    return HAL_GPIO_ReadPin(GPIOF, GPIO_PIN_6) == GPIO_PIN_SET ? 1u : 0u;
}

uint32_t data_uart_drain(void)
{
    uint32_t n_added = 0;
    while (irq_r != irq_w) {
        if (rx_len >= RX_DATA_BUF_CAP) {
            break;
        }
        rx_buf[rx_len++] = irq_rx[irq_r];
        irq_r = (irq_r + 1u) % DATA_IRQ_RX_CAP;
        n_added++;
    }
    return n_added;
}

bool take_one_frame(uint32_t* frame_num, uint32_t* n_points, float* pc){

	uint32_t offset = HEADER_LEN;
	uint32_t npcs   = 0;

	const int idx = find_magic();

	// Case: Magic not found — if buffer is full, drop old bytes or we stall forever
	if (idx < 0) {
		if (rx_len >= RX_DATA_BUF_CAP) {
			const uint32_t keep = 7u; /* may hold a partial magic */
			std::memmove(rx_buf, &rx_buf[rx_len - keep], keep);
			rx_len = keep;
		}
		return false;
	}

	// Remove garbage before magic
	if (idx > 0) {
		std::memmove(rx_buf, &rx_buf[idx], rx_len - static_cast<uint32_t>(idx));
		rx_len -= static_cast<uint32_t>(idx);
	}

	// Need full 40-byte header before trusting totalLen / numTLVs / etc.
	if (rx_len < HEADER_LEN) {
		return false;
	}

	// Measure the total length of this frame
	const uint32_t total_len =	(uint32_t)rx_buf[12] |
								((uint32_t)rx_buf[13] << 8) |
								((uint32_t)rx_buf[14] << 16) |
								((uint32_t)rx_buf[15] << 24);

	// Case: frame expected len is corrupted — skip 1 byte past this false magic
	if (total_len < HEADER_LEN || total_len > RX_DATA_BUF_CAP) {
		bad_packet_count++;
		std::memmove(rx_buf, &rx_buf[1], rx_len - 1u);
		rx_len -= 1u;
		return false;
	}

	// Case: Magic found but frame is still incomplete
	if (rx_len < total_len) {
		return false;
	}

	// Find frame id number
	if (frame_num != nullptr) {
		*frame_num = 	(uint32_t)rx_buf[20] |
						((uint32_t)rx_buf[21] << 8) |
						((uint32_t)rx_buf[22] << 16) |
						((uint32_t)rx_buf[23] << 24);
	}

	// Measure the number of TLVs (Type, Length, Value) in this frame (Magic + Header + TLV + TLV ...)
	uint32_t num_tlvs =	(uint32_t)rx_buf[32] |
						((uint32_t)rx_buf[33] << 8) |
						((uint32_t)rx_buf[34] << 16) |
						((uint32_t)rx_buf[35] << 24);

	/* Walk TLVs; count points from type-1 (16 bytes per point). */
	for (uint32_t t = 0; t < num_tlvs; ++t) {

		if (offset + 8u > total_len) break;

		// tlv_type (1 for coordinates and doppler, 7 for SNS and noise)
		uint32_t tlv_type =	(uint32_t)rx_buf[offset] |
							((uint32_t)rx_buf[offset + 1] << 8) |
							((uint32_t)rx_buf[offset + 2] << 16) |
							((uint32_t)rx_buf[offset + 3] << 24);

		// tlv_len (length in bites of the TVL)
		uint32_t tlv_len =	(uint32_t)rx_buf[offset + 4] |
							((uint32_t)rx_buf[offset + 5] << 8) |
							((uint32_t)rx_buf[offset + 6] << 16) |
							((uint32_t)rx_buf[offset + 7] << 24);

		offset += 8u; // move on after tlv_type and tlv_len
		if (offset + tlv_len > total_len) break;

		if (tlv_type == 1u) {

			npcs = tlv_len / 16u;   // first win: just count

			if (npcs > RADAR_MAX_POINTS) {
				npcs = RADAR_MAX_POINTS;
			}

			if (pc != nullptr) {

				for (uint32_t i = 0; i < npcs; ++i) {

					float xyz_d[4];

					std::memcpy(xyz_d, &rx_buf[offset + i * 16u], sizeof(xyz_d));

					const uint32_t base = i * RADAR_FLOATS_PER_POINT;

					pc[base + 0] = xyz_d[0]; // x
					pc[base + 1] = xyz_d[1]; // y
					pc[base + 2] = xyz_d[2]; // z
					pc[base + 3] = xyz_d[3]; // doppler
					pc[base + 4] = 0.0f;     // snr filled by type 7 if present

				}
			}
		} else if (tlv_type == 7u && pc != nullptr && npcs > 0u) {
			/* Side info: per point uint16 snr, uint16 noise (0.1 dB units). Keep SNR only. */
			const uint32_t n_side = tlv_len / 4u;
			const uint32_t n = (n_side < npcs) ? n_side : npcs;
			for (uint32_t i = 0; i < n; ++i) {
				const uint32_t p = offset + i * 4u;
				const uint16_t snr_u =
					(uint16_t)rx_buf[p] |
					((uint16_t)rx_buf[p + 1] << 8);
				pc[i * RADAR_FLOATS_PER_POINT + 4] = (float)snr_u * 0.1f;
			}
		}

		offset += tlv_len;
	}

	if (n_points != nullptr) {
		*n_points = npcs;
	}
	packet_count++;

	// Consume rx buffer
	std::memmove(rx_buf, &rx_buf[total_len], rx_len - total_len);
	rx_len -= total_len;

	return true;
}

void print_pc_debug(bool* got_frame, uint32_t* t0, uint32_t dt, uint32_t last_fnum, uint32_t last_npts, float* pc){

	/*
	 * debug only, print:
	 * - frame id number
	 * - number of point in frame
	 * - pc content
	 * */

	char msg[96];

    // print at 1 Hz
    if (got_frame != nullptr && t0 != nullptr && *got_frame && (HAL_GetTick() - *t0) >= dt) {
        std::snprintf(msg, sizeof(msg),
                      "frame=%lu  npts=%lu",
                      (unsigned long)last_fnum,
                      (unsigned long)last_npts);
        uart_print_line(msg);
        for (uint32_t i = 0; i < last_npts; ++i) {
            const float* p = &pc[i * RADAR_FLOATS_PER_POINT];
            /* nano.specs: avoid %f and %ld — use %d with milli-units */
            std::snprintf(msg, sizeof(msg),
                          "  [%u] x=%d y=%d z=%d d=%d snr=%d",
                          (unsigned)i,
                          (int)(p[0] * 1000.0f),
                          (int)(p[1] * 1000.0f),
                          (int)(p[2] * 1000.0f),
                          (int)(p[3] * 1000.0f),
                          (int)(p[4] * 10.0f)); /* snr in 0.1 dB units on print */
            uart_print_line(msg);
        }
        *t0 = HAL_GetTick();
        *got_frame = false;
    }
}
