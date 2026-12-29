/**
 ******************************************************************************
 * @file    main.cpp
 * @brief   Radar point-cloud receiver and on-device pose inference demo.
 ******************************************************************************
 */

/* Includes ------------------------------------------------------------------*/
#include "Utils/uart_debug.h"
#include "Utils/uart_radar.h"
#include "Utils/error_handling.h"
#include "Utils/prof.h"
#include "Utils/lcd.h"
#include "Cfg/app_cfg.h"
#include "Preprocessing/helper.h"
#include "Models/CONTROL.h"
#include "Models/model_runner.h"

#include "stm32746g_discovery.h"
#include "stm32f7xx_hal.h"
#include <cstdio>
#include <cstdint>
#include <cstring>

/* Private function prototypes -----------------------------------------------*/
static void system_clock_config(void);
static void cpu_cache_enable(void);
static void lcd_fb_mpu_config(void);

namespace {

constexpr uint32_t kRamReportEvery = 25u;

} /* namespace */

/* Application entry point -----------------------------------------------*/
int main(void)
{
	prof_init();                    // Start stack high-water and heap tracking
	// Init peripherals
    cpu_cache_enable();				//Setup I- and D- caches
    HAL_Init();						//Setup HAL utilities
    system_clock_config();			//Setup clock frequency 200MHz (usual STM32F746G value)
    BSP_LED_Init(LED_GREEN);		//Setup green led (error handling utils)
    LCD_Init();						//Setup LCD

    uart_debug_init();				//Configure and enable Debug UART
#if CONTROL_RADAR_SEND_CONFIG
    uart_CLI_init();				//Configure and enable UART for radar configuration
#elif CONTROL_RADAR_LISTEN_ONLY
    /* Leave USART6 uninitialized so listen-only mode cannot transmit CLI data. */
#endif
    uart_data_init();				//Configure and enable data receiving UART
    Init_TFLM_functionalities();	//Initialize TFLM functionalities

#if CONTROL_RADAR_SEND_CONFIG
    uart_print_line("UARTs ready (Debug USART1, Radar-CLI USART6, data UART7)");
    CLI_send_config();
#elif CONTROL_RADAR_LISTEN_ONLY
    uart_print_line("UARTs ready (Debug USART1, data UART7; radar CLI disabled)");
    uart_print_line("Radar startup: listen only (expects autonomous streaming)");
#endif

    // Print once so picocom/screen can verify STM is listening to the radar.
    uart_print_line("Listening on data UART (UART7)...");

    /* Show a known-good LCD frame before waiting for radar packets.  If this
     * remains black, the fault is in the LCD path rather than UART7/parser. */
    LCD_ClearPose(0u);

    // Define variables useful in the main body
    float pc[RADAR_MAX_POINTS * RADAR_FLOATS_PER_POINT];				//UART HELPER: Rescues the next pc frame from UART
    float last_pc[RADAR_MAX_POINTS * RADAR_FLOATS_PER_POINT];			//UART HELPER: Keep a copy of the last pc frame for printing on screen
    uint32_t last_npts = 0;												//UART HELPER: Remember how many points are in the last pc frame

    static float pp_buffer_fp[WINDOW_SIZE * TARGET_NUM_POINTS * 6u];	//PREPROCESSING HELPER: Buffer for the whole preprocessing pipeline
    uint8_t counts_copy[WINDOW_SIZE];									//PREPROCESSING HELPER: Remember how many points are kept per frame

    uint32_t ram_report_invocations = 0u;
    const uint32_t stack_after_init = prof_stack_used_bytes();
    uint32_t stack_after_preprocessing = stack_after_init;
    uint32_t stack_after_model = stack_after_init;

    uint32_t pipe_t0 = HAL_GetTick();									//DEBUG HELPER Remember last invoke()
    uint32_t data_diag_t0 = HAL_GetTick();
    uint32_t data_last_progress_t0 = HAL_GetTick();
    uint32_t data_last_recovery_t0 = 0u;
    uint32_t data_last_bytes = 0u;
    bool data_seen = false;
    bool window_updated = false;										//LOOP HELPER: Flag when a new data sample is ready for prediction

    while (1) {

    	/* Drain data accumulated on UART ring very fast */
        (void)data_uart_drain();

        /* Touch VIEW button / blue user button → cycle x-z, y-z, iso. */
        LCD_PollViewInput();

        /* Save the point cloud */
        uint32_t fnum = 0, npts = 0;
        while (take_one_frame(&fnum, &npts, pc)) {
            /* Snapshot newest raw frame for LCD overlay with the pose. */
            if (npts > RADAR_MAX_POINTS) {
                npts = RADAR_MAX_POINTS;
            }
            std::memcpy(last_pc, pc, npts * RADAR_FLOATS_PER_POINT * sizeof(float));
            last_npts = npts;

            if (frames_filled < WINDOW_SIZE){ // Warm-up: only important at first round
            	/* (warmup) fill up the full pcd window */
            	fill_frames_window(npts, pc);

            }else if (frames_filled == WINDOW_SIZE){
                /* window already full: drop oldest pc, append newest pc */
                slide_frames_window(npts, pc);
                window_updated = true;
            }
        }

        /* Temporary 1 Hz end-to-end diagnostic.  It identifies whether a
         * stall is electrical (bytes=0), UART/framing, parser, window, or NN. */
        if ((HAL_GetTick() - data_diag_t0) >= 1000u) {
            char diag[208];
            const uint32_t now = HAL_GetTick();
            const uint32_t total_bytes = data_uart_total_bytes();
            data_diag_t0 = now;
            std::snprintf(diag, sizeof(diag),
                          "DATA bytes=%lu ring=%lu buf=%lu packets=%lu bad=%lu "
                          "ORE=%lu FE=%lu NE=%lu drop=%lu rec=%lu win=%lu/%u upd=%u",
                          static_cast<unsigned long>(total_bytes),
                          static_cast<unsigned long>(data_uart_irq_used()),
                          static_cast<unsigned long>(data_uart_rx_len()),
                          static_cast<unsigned long>(data_uart_packet_count()),
                          static_cast<unsigned long>(data_uart_bad_packet_count()),
                          static_cast<unsigned long>(data_uart_ore_count()),
                          static_cast<unsigned long>(data_uart_fe_count()),
                          static_cast<unsigned long>(data_uart_ne_count()),
                          static_cast<unsigned long>(data_uart_drop_count()),
                          static_cast<unsigned long>(data_uart_recovery_count()),
                          static_cast<unsigned long>(frames_filled),
                          static_cast<unsigned>(WINDOW_SIZE),
                          window_updated ? 1u : 0u);
            uart_print_line(diag);

            if (total_bytes != data_last_bytes) {
                data_last_bytes = total_bytes;
                data_last_progress_t0 = now;
                data_seen = true;
            } else if (data_seen &&
                       (now - data_last_progress_t0) >= 2000u &&
                       (now - data_last_recovery_t0) >= 5000u) {
                std::snprintf(diag, sizeof(diag),
                              "STALL UART7 quiet=%lu ms CR1=%08lx ISR=%08lx "
                              "NVIC=%lu PF6=%s; reinitializing receiver",
                              static_cast<unsigned long>(now - data_last_progress_t0),
                              static_cast<unsigned long>(data_uart_hw_cr1()),
                              static_cast<unsigned long>(data_uart_hw_isr()),
                              static_cast<unsigned long>(data_uart_nvic_enabled()),
                              data_uart_rx_pin_high() != 0u ? "HIGH" : "LOW");
                uart_print_line(diag);
                data_uart_recover();
                data_last_recovery_t0 = now;
            }
        }

        /* Invoke when the window has new data; rate knob in Cfg/app_cfg.h. */
        if (window_updated && frames_filled == WINDOW_SIZE &&
            (HAL_GetTick() - pipe_t0) >= PIPE_PERIOD_MS) {

	        	/* Snapshot window metadata and wrap raw pcd_flat as pipeline input. */
            std::memcpy(counts_copy, per_frame_n, sizeof(counts_copy));

            pipe_t0 = HAL_GetTick();
            window_updated = false;

            /* Run every updated window, including windows containing empty
             * point-cloud frames.  The pipeline zero-fills empty frames. */
            PointCloudArray tf0 = {
                .num_frames = WINDOW_SIZE,
                .load_pcd_dim = PREPROC_DIM,
                .float_count = flat_write,
                .per_frame_num_points = counts_copy,
                .pcd_flat = pcd_flat,
            };

            (void)data_uart_drain();
            single_pass_pipeline(&tf0, &default_config, pp_buffer_fp);
            stack_after_preprocessing = prof_stack_used_bytes();
            (void)data_uart_drain();
            model_run(pp_buffer_fp, true, last_pc, last_npts);
            stack_after_model = prof_stack_used_bytes();
            (void)data_uart_drain();

            ++ram_report_invocations;
            if ((ram_report_invocations % kRamReportEvery) == 0u) {
                    const uint32_t arena_reserved =
                        model_tensor_arena_reserved_bytes();
                    const uint32_t arena_used = model_tensor_arena_used_bytes();
                    const uint32_t preprocessing_static =
                        static_cast<uint32_t>(sizeof(pp_buffer_fp)) +
                        TARGET_NUM_POINTS * 3u * sizeof(float);
                    const uint32_t communication_static =
                        DATA_IRQ_RX_CAP + RX_DATA_BUF_CAP +
                        static_cast<uint32_t>(sizeof(pcd_flat)) +
                        static_cast<uint32_t>(sizeof(per_frame_n));
                    const uint32_t static_bytes = prof_static_bytes();
                    const uint32_t assigned_static =
                        arena_reserved + preprocessing_static + communication_static;
                    const uint32_t other_static =
                        (static_bytes >= assigned_static)
                            ? (static_bytes - assigned_static)
                            : 0u;
                    const uint32_t stack_peak = prof_stack_used_bytes();
                    const uint32_t heap_peak = prof_heap_peak_bytes();
                    const uint32_t peak_reserved =
                        static_bytes + stack_peak + heap_peak;
                    const uint32_t peak_used =
                        peak_reserved - arena_reserved + arena_used;

                    char ram_msg[240];
                    std::snprintf(
                        ram_msg, sizeof(ram_msg),
                        "RAM bytes static=%lu arena=%lu/%lu pre=%lu comm=%lu "
                        "other=%lu stack=%lu heap=%lu used=%lu reserved=%lu",
                        static_cast<unsigned long>(static_bytes),
                        static_cast<unsigned long>(arena_used),
                        static_cast<unsigned long>(arena_reserved),
                        static_cast<unsigned long>(preprocessing_static),
                        static_cast<unsigned long>(communication_static),
                        static_cast<unsigned long>(other_static),
                        static_cast<unsigned long>(stack_peak),
                        static_cast<unsigned long>(heap_peak),
                        static_cast<unsigned long>(peak_used),
                        static_cast<unsigned long>(peak_reserved));
                    uart_print_line(ram_msg);

                    char stack_msg[128];
                    std::snprintf(
                        stack_msg, sizeof(stack_msg),
                        "STACK high-water bytes init=%lu after_pre=%lu "
                        "after_model=%lu",
                        static_cast<unsigned long>(stack_after_init),
                        static_cast<unsigned long>(stack_after_preprocessing),
                        static_cast<unsigned long>(stack_after_model));
                uart_print_line(stack_msg);
            }

        }

    }
}

void system_clock_config(void)
{
    RCC_OscInitTypeDef RCC_OscInitStruct = {0};
    RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

    RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    RCC_OscInitStruct.HSEState = RCC_HSE_ON;
    RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
    RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    RCC_OscInitStruct.PLL.PLLM = 25;
    RCC_OscInitStruct.PLL.PLLN = 400;
    RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
    RCC_OscInitStruct.PLL.PLLQ = 9;

    if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK) {
        error_handler();
    }

    if (HAL_PWREx_EnableOverDrive() != HAL_OK) {
        error_handler();
    }

    RCC_ClkInitStruct.ClockType =
        RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;

    if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_6) != HAL_OK) {
        error_handler();
    }
}

static void lcd_fb_mpu_config(void)
{
    /* LCD FB + DMA2D share SDRAM; with D-Cache on and no MPU, clears can hang/ghost. */
    MPU_Region_InitTypeDef mpu = {};
    mpu.Enable = MPU_REGION_ENABLE;
    mpu.Number = MPU_REGION_NUMBER0;
    mpu.BaseAddress = 0xC0000000U;
    mpu.Size = MPU_REGION_SIZE_2MB; /* two ARGB8888 layers ~1MB */
    mpu.SubRegionDisable = 0x00U;
    mpu.TypeExtField = MPU_TEX_LEVEL1; /* Normal, non-cacheable */
    mpu.AccessPermission = MPU_REGION_FULL_ACCESS;
    mpu.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
    mpu.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
    mpu.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
    mpu.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;

    HAL_MPU_Disable();
    HAL_MPU_ConfigRegion(&mpu);
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

static void cpu_cache_enable(void)
{
    lcd_fb_mpu_config();
    SCB_EnableICache();
    SCB_EnableDCache();
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t* file, uint32_t line)
{
    (void)file;
    (void)line;
}
#endif
