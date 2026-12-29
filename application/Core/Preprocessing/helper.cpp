/*
 * helper.cpp
 *
 *  Created on: Jul 29, 2026
 *      Author: nuvolerosa
 */

#include "Preprocessing/helper.h"
#include "Utils/uart_debug.h"
#include "Cfg/preprocessing_cfg.h"

#include <cstdio>
#include <cstring>
#include <cmath>

static_assert(RADAR_MAX_POINTS <= 255u,
              "per-frame point counts require a wider integer type");

/* Define and initialize variables */
uint8_t  per_frame_n[WINDOW_SIZE];								// how many points are in each frame of the window (0..RADAR_MAX_POINTS).
float    pcd_flat[WINDOW_SIZE * PREPROC_MAX_PTS * PREPROC_DIM];	// big flat array to host all points from all frames.

uint32_t flat_write		= 0;	// Next free index in pcd_flat
uint32_t frames_filled 	= 0;	// how many frames stored so far

static uint32_t window_float_sum(void)
{
	uint32_t sum = 0;
	for (uint32_t i = 0; i < frames_filled; ++i) {
		sum += per_frame_n[i] * PREPROC_DIM;
	}
	return sum;
}

/* Define functions */
void fill_frames_window(uint32_t npts, float* pc){

	if (frames_filled >= WINDOW_SIZE) {
		return;
	}

	/* Empty frames still advance the window (else an empty room never clears). */
	if (npts > 0u && pc != nullptr) {
		const uint32_t n_floats = npts * PREPROC_DIM;
		std::memcpy(&pcd_flat[flat_write], pc, n_floats * sizeof(float));
		flat_write += n_floats;
	}

	per_frame_n[frames_filled] = static_cast<uint8_t>(npts);
	frames_filled += 1u;
}

void slide_frames_window(uint32_t npts, float* pc){

	uint32_t old_n      = per_frame_n[0];
	uint32_t old_floats = old_n * PREPROC_DIM;
	uint32_t new_floats = npts * PREPROC_DIM;

	if (old_floats > 0u) {
		float* src = &pcd_flat[old_floats];
		float* dst = &pcd_flat[0];
		const uint32_t count = flat_write - old_floats;
		std::memmove(dst, src, count * sizeof(float));
		flat_write = flat_write - old_floats;
	}

	for (uint32_t i = 0; i < WINDOW_SIZE - 1u; ++i) {
		per_frame_n[i] = per_frame_n[i + 1];
	}
	per_frame_n[WINDOW_SIZE - 1] = static_cast<uint8_t>(npts);

	if (npts > 0u && pc != nullptr) {
		std::memcpy(&pcd_flat[flat_write], pc, new_floats * sizeof(float));
		flat_write += new_floats;
	}
}

void print_fill_debug(uint32_t npts)
{
	char msg[96];
	std::snprintf(msg, sizeof(msg),
	              "FILL npts=%u filled=%u/%u flat=%u sum=%u",
	              (unsigned)npts,
	              (unsigned)frames_filled,
	              (unsigned)WINDOW_SIZE,
	              (unsigned)flat_write,
	              (unsigned)window_float_sum());
	uart_print_line(msg);
}

void print_slide_debug(uint32_t npts)
{
	/* 1 Hz only — slide runs ~10 Hz and would flood the debug UART */
	static uint32_t t_last = 0;
	const uint32_t now = HAL_GetTick();
	if ((now - t_last) < 1000u) {
		return;
	}
	t_last = now;

	char msg[96];
	std::snprintf(msg, sizeof(msg),
	              "SLIDE npts=%u filled=%u flat=%u sum=%u n0=%u n31=%u",
	              (unsigned)npts,
	              (unsigned)frames_filled,
	              (unsigned)flat_write,
	              (unsigned)window_float_sum(),
	              (unsigned)per_frame_n[0],
	              (unsigned)per_frame_n[WINDOW_SIZE - 1u]);
	uart_print_line(msg);
}

void print_window_debug(uint32_t* t0, uint32_t dt_ms)
{
	if (t0 == nullptr) {
		return;
	}
	const uint32_t now = HAL_GetTick();
	if ((now - *t0) < dt_ms) {
		return;
	}
	*t0 = now;

	char msg[96];
	const uint32_t sum = window_float_sum();
	std::snprintf(msg, sizeof(msg),
	              "WIN filled=%u flat=%u sum=%u %s",
	              (unsigned)frames_filled,
	              (unsigned)flat_write,
	              (unsigned)sum,
	              (sum == flat_write) ? "OK" : "MISMATCH");
	uart_print_line(msg);
}

static bool float_is_bad(float x)
{
	union {
		float f;
		uint32_t u;
	} v;
	v.f = x;
	/* NaN or Inf: exponent bits all 1 */
	return ((v.u & 0x7F800000u) == 0x7F800000u);
}

bool verify_pipeline_out(const PointCloudArray* tf0, const float* out,
                         uint32_t n_frames, uint32_t n_pts, uint32_t n_dim)
{
	char msg[112];
	bool ok = true;

	const uint32_t expect_floats = n_frames * n_pts * n_dim;

	if (tf0 == nullptr || out == nullptr) {
		uart_print_line("OUT ERR: null ptr");
		return false;
	}

	/* Shape after single_pass_pipeline */
	if (tf0->num_frames != n_frames ||
	    tf0->load_pcd_dim != n_dim ||
	    tf0->float_count != expect_floats ||
	    tf0->pcd_flat != out) {
		std::snprintf(msg, sizeof(msg),
		              "OUT SHAPE bad: frames=%u dim=%u floats=%u (exp %ux%ux%u=%u)",
		              (unsigned)tf0->num_frames,
		              (unsigned)tf0->load_pcd_dim,
		              (unsigned)tf0->float_count,
		              (unsigned)n_frames, (unsigned)n_pts, (unsigned)n_dim,
		              (unsigned)expect_floats);
		uart_print_line(msg);
		ok = false;
	} else {
		std::snprintf(msg, sizeof(msg),
		              "OUT SHAPE OK: %u x %u x %u = %u floats",
		              (unsigned)n_frames, (unsigned)n_pts, (unsigned)n_dim,
		              (unsigned)expect_floats);
		uart_print_line(msg);
	}

	uint32_t bad = 0;
	uint32_t range_bad = 0;
	float min_r = 1e9f, max_r = -1e9f;
	float min_snr = 1e9f, max_snr = -1e9f;

	for (uint32_t i = 0; i < expect_floats; i += n_dim) {
		const float x = out[i + 0];
		const float y = out[i + 1];
		const float z = out[i + 2];
		const float r = out[i + 3];
		const float d = out[i + 4];
		const float s = out[i + 5];

		if (float_is_bad(x) || float_is_bad(y) || float_is_bad(z) ||
		    float_is_bad(r) || float_is_bad(d) || float_is_bad(s)) {
			++bad;
			continue;
		}

		const float r2 = x * x + y * y + z * z;
		const float rr = r * r;
		const float err = (rr > r2) ? (rr - r2) : (r2 - rr);
		if (r < -1e-3f || err > 1e-2f * (1.0f + r2)) {
			++range_bad;
		}

		if (r < min_r) {
			min_r = r;
		}
		if (r > max_r) {
			max_r = r;
		}
		if (s < min_snr) {
			min_snr = s;
		}
		if (s > max_snr) {
			max_snr = s;
		}
	}

	if (bad != 0u || range_bad != 0u) {
		ok = false;
	}

	std::snprintf(msg, sizeof(msg),
	              "OUT VAL %s bad=%u range_mismatch=%u r=[%d,%d]mm snr*10=[%d,%d]",
	              ok ? "OK" : "FAIL",
	              (unsigned)bad,
	              (unsigned)range_bad,
	              (int)(min_r * 1000.0f),
	              (int)(max_r * 1000.0f),
	              (int)(min_snr * 10.0f),
	              (int)(max_snr * 10.0f));
	uart_print_line(msg);

	const float* p0 = &out[0];
	const float* p1 = &out[n_dim];
	std::snprintf(msg, sizeof(msg),
	              "OUT p0 xyzr=%d,%d,%d,%d d*10=%d s*10=%d",
	              (int)(p0[0] * 1000.0f), (int)(p0[1] * 1000.0f),
	              (int)(p0[2] * 1000.0f), (int)(p0[3] * 1000.0f),
	              (int)(p0[4] * 10.0f), (int)(p0[5] * 10.0f));
	uart_print_line(msg);
	std::snprintf(msg, sizeof(msg),
	              "OUT p1 xyzr=%d,%d,%d,%d d*10=%d s*10=%d",
	              (int)(p1[0] * 1000.0f), (int)(p1[1] * 1000.0f),
	              (int)(p1[2] * 1000.0f), (int)(p1[3] * 1000.0f),
	              (int)(p1[4] * 10.0f), (int)(p1[5] * 10.0f));
	uart_print_line(msg);

	return ok;
}
