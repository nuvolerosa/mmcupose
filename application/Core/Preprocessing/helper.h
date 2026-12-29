/*
 * helper.h
 *
 *  Created on: Jul 29, 2026
 *      Author: nuvolerosa
 */

#ifndef PREPROCESSING_HELPER_H_
#define PREPROCESSING_HELPER_H_

#include <stdint.h>
#include <cstring>
#include "Utils/uart_radar.h" 		/* RADAR_MAX_POINTS, RADAR_FLOATS_PER_POINT */
#include "Cfg/preprocessing_cfg.h" 	/* WINDOW_SIZE */
#include "Preprocessing/pipeline_transform.h"

/* Prefer #define (or constexpr in a .cpp) over static const in a shared header. */
#define PREPROC_MAX_PTS RADAR_MAX_POINTS
#define PREPROC_DIM     RADAR_FLOATS_PER_POINT

extern uint32_t frames_filled;
extern uint32_t flat_write;
extern uint8_t  per_frame_n[WINDOW_SIZE];
extern float    pcd_flat[WINDOW_SIZE * PREPROC_MAX_PTS * PREPROC_DIM];

/* Declare functions */
void fill_frames_window(uint32_t npts, float* pc);
void slide_frames_window(uint32_t npts, float* pc);

/* Debug (UART) — comment calls out when done */
void print_fill_debug(uint32_t npts);
void print_slide_debug(uint32_t npts);
void print_window_debug(uint32_t* t0, uint32_t dt_ms);

/**
 * Check pipeline output shape + sanity (finite values, range≈‖xyz‖).
 * Prints a short UART summary. Returns true if checks pass.
 */
bool verify_pipeline_out(const PointCloudArray* tf0, const float* out,
                         uint32_t n_frames, uint32_t n_pts, uint32_t n_dim);

#endif /* PREPROCESSING_HELPER_H_ */
