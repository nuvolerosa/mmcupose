#ifndef pipeline_transform_h
#define pipeline_transform_h

#include <stddef.h>
#include <stdint.h>

/* Handle 'restrict' keyword for C++ compatibility */
#ifdef __cplusplus
#define restrict __restrict
extern "C" {
#endif

/**
 * @brief Computes a checksum using XOR and a 1-bit left circular shift.
 *
 * @param flattened_array Pointer to the array of floats to process.
 * @param size The number of float elements in the array.
 * @return The computed 32-bit checksum.
 */
#ifdef DEBUG
uint32_t circular_shift_checksum(const float *flattened_array,
                                 const size_t size);
#endif

/**
 * @brief Represents a point cloud sequence.
 */
typedef struct {
  uint32_t num_frames;        /**< Number of frames in the sequence */
  uint32_t load_pcd_dim;      /**< Dimension of each point (e.g., 5 for x, y, z, intensity, timestamp) */
  uint32_t float_count;       /**< Total number of floats in the flattened array */
  uint8_t *per_frame_num_points; /**< Array containing the number of points for each frame */
  float *pcd_flat;            /**< Pointer to the flattened point cloud data */
} PointCloudArray;

/**
 * @brief Configuration parameters for the preprocessing pipeline.
 */
typedef struct {
  const size_t sequence_num;      /**< Max number of frames to keep */
  const float trans_xyz[3];       /**< [x, y, z] translation offsets */
  const float rotate_xyz[3];      /**< [x, y, z] rotation angles in degrees */
  const uint32_t target_num_points; /**< Target number of points per frame for duplication */
  const int8_t sort_asc;          /**< 1 for ascending sort, 0 for descending */
  const int8_t sort_dims[5];      /**< Dimension priority for sorting */
  const float normalise_mean[2];
  const float normalise_std[2];
} PipelineConfig;

extern const PipelineConfig default_config;
/**
 * @brief Executes the full point cloud preprocessing pipeline.
 * @deprecated Use the single-pass function instead.
 * @param tf0 Pointer to the PointCloudArray to be transformed.
 * @param conf Pointer to the PipelineConfig. If NULL, [default_config] is used.
 */
void pipeline_transform(PointCloudArray * restrict tf0,
                       const PipelineConfig * restrict conf);

/**
 * @brief Executes the full point cloud pre-processing pipeline using a single-pass approach. 
 * @param tf0 Pointer to the PointCloudArray to be transformed.
 * @param conf Pointer to the PipelineConfig. If NULL, [default_config] is used.
 * @param output_buf Pointer to the output float buffer. Must be of size `conf->sequence_num * conf->target_num_points * 6`. 
 *  This function assigns tf0->pcd_flat to output_buf. 
 *  If applicable, tf0->pcd_flat should be freed by the caller after execution of this function
 */
void single_pass_pipeline(PointCloudArray * restrict tf0, const PipelineConfig * restrict conf, float * restrict output_buf);

#ifdef __cplusplus
}
#endif

#endif // !pipeline_transform_h
