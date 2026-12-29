/*
 * preprocessing_cfg.cpp
 *
 *  Created on: Jul 29, 2026
 *      Author: nuvolerosa
 */

#include "preprocessing_cfg.h"
#include "Models/CONTROL.h"

static_assert(WINDOW_SIZE == 16u, "Selected f16 models require WINDOW_SIZE == 16");
static_assert(TARGET_NUM_POINTS == 64u,
              "Selected p64 models require TARGET_NUM_POINTS == 64");

/* Match the model and inference pipeline selected in CONTROL.h. */
const PipelineConfig default_config = {
    .sequence_num      = WINDOW_SIZE,           /* 16 frames */
    .trans_xyz         = CONTROL_TRANS_XYZ,
    .rotate_xyz        = CONTROL_ROTATE_XYZ,
    .target_num_points = TARGET_NUM_POINTS,     /* 64 points */
    .sort_asc          = 0,                     /* desc — keep highest SNR */
    .sort_dims         = {4, 0, 1, 2, 3},        /* sort_dim=4 (snr) first */
    .normalise_mean    = CONTROL_NORMALISE_MEAN, /* doppler, snr */
    .normalise_std     = CONTROL_NORMALISE_STD,
};
