/*
 * model_runner.h
 *
 *  Created on: Aug 3, 2026
 *      Author: nuvolerosa
 */

#ifndef MODELS_MODEL_RUNNER_H_
#define MODELS_MODEL_RUNNER_H_

#include <cstdint>

void Init_TFLM_functionalities(void);

/*
 * Run the selected pose model and update the LCD.
 * raw_pc contains (x,y,z,doppler,snr) for each point in the newest frame.
 */
void model_run(const float* out_f32, bool present,
               const float* raw_pc, uint32_t n_raw);

uint32_t model_tensor_arena_reserved_bytes(void);
uint32_t model_tensor_arena_used_bytes(void);

#endif /* MODELS_MODEL_RUNNER_H_ */
