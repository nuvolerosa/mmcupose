/* Single-pass radar point-cloud preprocessing used by the embedded demo. */
#include "stm32f746xx.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "Cfg/preprocessing_cfg.h"
#include <Preprocessing/pipeline_transform.h>

#define MIN(a, b) ((a) > (b) ? (b) : (a))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define CLAMP(x, l, u) ((MIN((u), MAX((l), (x)))))
#define SQUARE(a) ((a)*(a))

extern const PipelineConfig default_config;
// Arbitrarily chosen initial random states
static uint32_t rand_state = 545134543U;
// Required to maintain independence between samples
static uint32_t aux_rand_state = 986968U;
// More states may be used for greater independence

// Algorithm "xor" from p. 4 of Marsaglia, "Xorshift RNGs"
static inline uint32_t xorshift32(uint32_t* x) {
	*x ^= *x << 13;
	*x ^= *x >> 17;
	*x ^= *x << 5;
	return *x;
}


/**
 * @brief Generates normally distributed noise using the Box-Muller transform.
 *
 * This function fills a buffer with values drawn from a normal distribution
 * with a mean of 0 and the specified standard deviation. The values are
 * clamped to the range [-0.01, 0.01].
 *
 * @param standard_dev The standard deviation of the normal distribution.
 * @param buf Pointer to the buffer to be filled. Must be of size `size`
 * @param size The number of float elements to generate.
 */
static inline __attribute__((always_inline)) void normally_distribute(float standard_dev, float * restrict buf, size_t size){
  for(size_t i=0;i<size; i+=2){
    uint32_t u1=xorshift32(&rand_state) >> 1, u2=xorshift32(&aux_rand_state) >> 1;
    float f1=(float)u1 / (float)RAND_MAX , f2=(float)u2 / (float) RAND_MAX;
    if (f1 == 0.0f) f1 = 1e-7f; 
    float z0=sqrtf((-2)*logf(f1))*cosf(2*(float)M_PI*f2);
    buf[i]=CLAMP(z0*standard_dev, -0.01f, 0.01f);
    if(i+1<size){
      float z1=sqrtf((-2)*logf(f1))*sinf(2*(float)M_PI*f2);
      buf[i+1]=CLAMP(z1*standard_dev, -0.01f, 0.01f);
    }
  }
}

typedef struct{
  const int8_t asc;
  const int8_t* dims;
} CompConfig;

/**
 * Used for qsort_r. Caution: different libc implementations require different function signatures for this method
 * context mus tbe of type `CompConfig`
 */
int single_pass_compare_points(void* context, const void* p1, const void* p2){
  const float* fp1 = (const float*)p1;
  const float* fp2 = (const float*)p2;
  const CompConfig* conf = (const CompConfig*)context;
  const int8_t asc = conf->asc;
  const int8_t* dims = conf->dims;
  for(int8_t i=0; i<5; i++){
    int8_t dim = dims[i];
    if(fp1[dim] < fp2[dim]) return asc ? -1 : 1;
    if(fp1[dim] > fp2[dim]) return asc ? 1 : -1;
  }
  return 0;
}

void single_pass_pipeline(PointCloudArray * restrict tf0, const PipelineConfig * restrict conf, float * restrict output_buf) {
  if (!conf)
    conf = &default_config;

  uint32_t clipped_frames = MIN(conf->sequence_num, tf0->num_frames);
  tf0->num_frames = clipped_frames;

  float trans_x = conf->trans_xyz[0];
  float trans_y = conf->trans_xyz[1];
  float trans_z = conf->trans_xyz[2];

  float rx = conf->rotate_xyz[0] * (float)M_PI / 180.0f;
  float ry = conf->rotate_xyz[1] * (float)M_PI / 180.0f;
  float rz = conf->rotate_xyz[2] * (float)M_PI / 180.0f;

  float cx = cosf(rx), sx = sinf(rx);
  float cy = cosf(ry), sy = sinf(ry);
  float cz = cosf(rz), sz = sinf(rz);

  float m00 = cy * cz;
  float m01 = sx * sy * cz - cx * sz;
  float m02 = cx * sy * cz + sx * sz;

  float m10 = cy * sz;
  float m11 = sx * sy * sz + cx * cz;
  float m12 = cx * sy * sz - sx * cz;

  float m20 = -sy;
  float m21 = sx * cy;
  float m22 = cx * cy;

  CompConfig comp_conf = { conf->sort_asc, conf->sort_dims };
  uint32_t flat_iter = 0;

  for (uint32_t frame = 0; frame < clipped_frames; frame++) {
    uint32_t points_in_frame = tf0->per_frame_num_points[frame];

    if (points_in_frame > conf->target_num_points) {
      qsort_r(tf0->pcd_flat + flat_iter, points_in_frame, sizeof(float) * tf0->load_pcd_dim, &comp_conf, &single_pass_compare_points);
    }

    uint32_t clipped_points = MIN(points_in_frame, conf->target_num_points);

    for (uint32_t p = 0; p < clipped_points; p++) {
      uint32_t old_idx = flat_iter + p * tf0->load_pcd_dim;
      uint32_t new_idx = (frame * conf->target_num_points + p) * 6;

      float px = tf0->pcd_flat[old_idx];
      float py = tf0->pcd_flat[old_idx + 1];
      float pz = tf0->pcd_flat[old_idx + 2];

      float new_x = (m00 * px + m01 * py + m02 * pz) + trans_x;
      float new_y = (m10 * px + m11 * py + m12 * pz) + trans_y;
      float new_z = (m20 * px + m21 * py + m22 * pz) + trans_z;

      float new_doppler = tf0->pcd_flat[old_idx + 3] - conf->normalise_mean[0];
      new_doppler /= conf->normalise_std[0];

      float new_intensity = tf0->pcd_flat[old_idx + 4] - conf->normalise_mean[1];
      new_intensity /= conf->normalise_std[1];

      float range = sqrtf(SQUARE(new_x) + SQUARE(new_y) + SQUARE(new_z));

      output_buf[new_idx]     = new_x;
      output_buf[new_idx + 1] = new_y;
      output_buf[new_idx + 2] = new_z;
      output_buf[new_idx + 3] = range;
      output_buf[new_idx + 4] = new_doppler;
      output_buf[new_idx + 5] = new_intensity;
    }

    if (clipped_points == 0u) {
      /* No detections this frame: write zeros (avoid % 0 HardFault when padding). */
      const uint32_t base = frame * conf->target_num_points * 6u;
      memset(&output_buf[base], 0, conf->target_num_points * 6u * sizeof(float));
    } else if (clipped_points < conf->target_num_points) {
      uint32_t extra_points = conf->target_num_points - clipped_points;

      /* One XYZ perturbation per target point; keep this static and off the stack. */
      static float shift_scratch[TARGET_NUM_POINTS * 3u];
      if (extra_points * 3u > (uint32_t)(sizeof(shift_scratch) / sizeof(shift_scratch[0]))) {
        extra_points = (uint32_t)(sizeof(shift_scratch) / sizeof(shift_scratch[0])) / 3u;
      }
      normally_distribute(0.005f, shift_scratch, extra_points * 3);

      for (uint32_t p = clipped_points; p < clipped_points + extra_points; p++) {
        uint32_t point_to_dup = xorshift32(&rand_state) % clipped_points;
        uint32_t dup_idx = (frame * conf->target_num_points + point_to_dup) * 6;
        uint32_t new_idx = (frame * conf->target_num_points + p) * 6;

        uint32_t shift_idx = (p - clipped_points) * 3;
        output_buf[new_idx]     = output_buf[dup_idx]     + shift_scratch[shift_idx];
        output_buf[new_idx + 1] = output_buf[dup_idx + 1] + shift_scratch[shift_idx + 1];
        output_buf[new_idx + 2] = output_buf[dup_idx + 2] + shift_scratch[shift_idx + 2];

        float sx = output_buf[new_idx];
        float sy = output_buf[new_idx + 1];
        float sz = output_buf[new_idx + 2];
        output_buf[new_idx + 3] = sqrtf(SQUARE(sx) + SQUARE(sy) + SQUARE(sz));

        output_buf[new_idx + 4] = output_buf[dup_idx + 4];
        output_buf[new_idx + 5] = output_buf[dup_idx + 5];
      }
      /* If target > scratch capacity, zero the remainder. */
      for (uint32_t p = clipped_points + extra_points; p < conf->target_num_points; p++) {
        uint32_t new_idx = (frame * conf->target_num_points + p) * 6;
        memset(&output_buf[new_idx], 0, 6u * sizeof(float));
      }
    }

    /* Do NOT overwrite tf0->per_frame_num_points[] — that may be the live window counts. */
    flat_iter += points_in_frame * tf0->load_pcd_dim;
  }

  // Set pcd_flat to the output buffer
  tf0->pcd_flat = output_buf;
  tf0->load_pcd_dim = 6;
  tf0->float_count = clipped_frames * conf->target_num_points * 6;

}

