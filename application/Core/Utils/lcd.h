/**
  ******************************************************************************
  * @file    lcd.h
  * @author  Fahad Mirza (fahadmirza8@gmail.com)
  * @brief   Header file for LCD functionalities
  ******************************************************************************
  */

#ifndef LCD_H_
#define LCD_H_

#include <stdint.h>

#ifdef __cplusplus
 extern "C" {
#endif

typedef enum {
    LCD_VIEW_FRONT_XZ = 0,      /* frontal x–z; out-of-window points clamped to rim */
    LCD_VIEW_SIDE_YZ  = 1,      /* side y–z */
    LCD_VIEW_ISO      = 2,      /* fixed isometric */
    LCD_VIEW_COUNT
} LCD_ViewMode;

/* Public functions ---------------------------------------------------------*/
void LCD_Init(void);
/* Poll FT5336 + blue user button; tap VIEW (or press button) cycles view mode. */
void LCD_PollViewInput(void);
LCD_ViewMode LCD_GetViewMode(void);

void LCD_ClearPose(uint32_t invoke_n); /* studio backdrop + "no person" */
/* mmcupose/Kinect 19-joint skeleton (hands 7 and 11 dropped).
 * Skeleton is in the *preprocessed* frame (raw + PipelineConfig.trans_xyz).
 * LiveView-style draw; projection follows LCD_GetViewMode(). */
void LCD_DrawSkeletonDots(const float *x, const float *y, const float *z,
                          int count, uint32_t invoke_n);
/* Skeleton + latest raw OOB points. If trans_xyz != NULL, cloud is drawn as
 * (x,y,z)+trans so it matches the NN/skeleton frame (same as single_pass_pipeline). */
void LCD_DrawPoseWithCloud(const float *x, const float *y, const float *z, int count,
                           const float *raw_pc, uint32_t n_raw, uint32_t floats_per_pt,
                           const float *trans_xyz, uint32_t invoke_n);
/* MMFi 17-joint skeleton (bones from train-repo joint_cnxn), same LiveView style. */
void mmFi_LCD_DrawSkeletonDots(const float *x, const float *y, const float *z,
                               int count, uint32_t invoke_n);

#ifdef __cplusplus
}
#endif

#endif  // LCD_H_
