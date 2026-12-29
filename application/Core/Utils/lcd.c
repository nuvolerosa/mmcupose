/**
  ******************************************************************************
  * @file    lcd.c
  * @author  Fahad Mirza (fahadmirza8@gmail.com)
  * @brief   LCD pose/cloud overlay — DatasetCollectionV3 LiveView style
  ******************************************************************************
  */

/* Includes ------------------------------------------------------------------*/
#include <stdio.h>
#include <stdint.h>
#include <Utils/lcd.h>
#include "stm32746g_discovery.h"
#include "stm32746g_discovery_lcd.h"

/* TS_IO_* live in stm32746g_discovery.c (used by FT5336). */
void TS_IO_Init(void);
uint8_t TS_IO_Read(uint8_t Addr, uint8_t Reg);

/* Private variables ---------------------------------------------------------*/
/* LiveView (DatasetCollectionV3 Plot3D): pastel grey RGB(70,72,79). */
static const uint32_t STUDIO_BG_COLOR = 0xFF46484FU;
static const uint32_t GRID_COLOR      = 0xFF5A5C63U;
static const uint32_t CLOUD_COLOR     = 0xFF208FA8U;
static const uint32_t SKEL_COLOR      = LCD_COLOR_GREEN;
static const uint32_t LABEL_COLOR     = LCD_COLOR_LIGHTGRAY;
static const uint32_t BTN_COLOR       = LCD_COLOR_DARKCYAN;
static const uint32_t FOREGROUND_COLOR = LCD_COLOR_GREEN;

static LCD_ViewMode s_view = LCD_VIEW_FRONT_XZ;
static uint8_t s_ts_ok = 0u;
static uint8_t s_touch_down = 0u;
static uint8_t s_btn_down = 0u;
static uint32_t s_last_cycle_ms = 0u;
static uint32_t s_front_fb = LCD_FB_START_ADDRESS;
static uint32_t s_back_fb = LCD_FB_START_ADDRESS;
static uint32_t s_pending_front_fb = LCD_FB_START_ADDRESS;
static uint32_t s_pending_back_fb = LCD_FB_START_ADDRESS;
static uint8_t s_swap_pending = 0u;

#define LCD_DISPLAY_LAYER              0u
#define LCD_DRAW_LAYER                 1u
#define LCD_DMA2D_IDLE_TIMEOUT_MS    100u
#define LCD_DMA2D_ABORT_TIMEOUT_MS    10u

/*
 * LTDC layer 0 is the only visible hardware layer.  Layer 1 stays disabled and
 * is used only as the BSP drawing context for the off-screen framebuffer page.
 * At vertical blank, layer 0 changes address to the newly completed page.
 */
static int lcd_begin_frame(void)
{
    /* A vertical-blank reload is asynchronous.  Do not reuse the old visible
     * page until LTDC has completed the previous address swap. */
    if (s_swap_pending != 0u) {
        if ((LTDC->SRCR & LTDC_SRCR_VBR) != 0u) {
            /* Drop this LCD update instead of blocking the NN pipeline. */
            return 0;
        }

        s_front_fb = s_pending_front_fb;
        s_back_fb = s_pending_back_fb;
        s_swap_pending = 0u;
    }

    /* Layer 1 is never displayed; repointing it only tells the BSP drawing
     * primitives which framebuffer page is currently safe to modify. */
    BSP_LCD_SetLayerAddress_NoReload(LCD_DRAW_LAYER, s_back_fb);
    BSP_LCD_SelectLayer(LCD_DRAW_LAYER);
    return 1;
}

/*
 * The BSP's DMA2D helpers discard the result of their 10 ms completion poll.
 * If a transfer outlives that poll, a CPU barrier alone does not wait for it.
 */
static int lcd_wait_dma2d_idle(void)
{
    const uint32_t start_ms = HAL_GetTick();

    while ((DMA2D->CR & DMA2D_CR_START) != 0u) {
        if ((HAL_GetTick() - start_ms) >= LCD_DMA2D_IDLE_TIMEOUT_MS) {
            const uint32_t abort_start_ms = HAL_GetTick();
            SET_BIT(DMA2D->CR, DMA2D_CR_ABORT);
            while ((DMA2D->CR & DMA2D_CR_START) != 0u) {
                /* A broken DMA2D must not freeze radar reception / inference. */
                if ((HAL_GetTick() - abort_start_ms) >= LCD_DMA2D_ABORT_TIMEOUT_MS) {
                    return 0;
                }
            }
            WRITE_REG(DMA2D->IFCR, DMA2D_IFCR_CTEIF | DMA2D_IFCR_CTCIF
                                    | DMA2D_IFCR_CCEIF);
            return 0;
        }
    }

    if ((DMA2D->ISR & (DMA2D_ISR_TEIF | DMA2D_ISR_CEIF)) != 0u) {
        WRITE_REG(DMA2D->IFCR, DMA2D_IFCR_CTEIF | DMA2D_IFCR_CCEIF);
        return 0;
    }
    return 1;
}

/*
 * Clear with synchronous CPU stores.  A partial DMA2D clear would leave the
 * skeleton from two frames ago in this alternating back buffer.
 */
static void lcd_clear_back_buffer(uint32_t color)
{
    const uint32_t pixels = BSP_LCD_GetXSize() * BSP_LCD_GetYSize();
    __IO uint32_t *dst = (__IO uint32_t *)s_back_fb;
    uint32_t i;

    for (i = 0u; i < pixels; ++i) {
        dst[i] = color;
    }
    __DSB();
}

static void lcd_present_frame(void)
{
    /* Keep the last complete frame visible if rendering did not finish. */
    if (!lcd_wait_dma2d_idle()) {
        return;
    }

    /* Make every SDRAM write visible before LTDC starts scanning this buffer. */
    __DSB();

    /* Queue one framebuffer-address change on the permanently visible layer.
     * Never use IMR here: an immediate reload can occur mid-scan and tear. */
    BSP_LCD_SetLayerAddress_NoReload(LCD_DISPLAY_LAYER, s_back_fb);
    s_pending_front_fb = s_back_fb;
    s_pending_back_fb = s_front_fb;
    s_swap_pending = 1u;
    WRITE_REG(LTDC->SRCR, LTDC_SRCR_VBR);
}

/* Function definitions -----------------------------------------------------*/
void LCD_Init(void)
{
    uint32_t framebuffer_bytes;
    uint32_t framebuffer_0;
    uint32_t framebuffer_1;

    BSP_LCD_Init();

    framebuffer_bytes = BSP_LCD_GetXSize() * BSP_LCD_GetYSize() * sizeof(uint32_t);
    framebuffer_0 = LCD_FB_START_ADDRESS;
    framebuffer_1 = framebuffer_0 + framebuffer_bytes;

    BSP_LCD_LayerDefaultInit(LCD_DISPLAY_LAYER, framebuffer_0);
    BSP_LCD_LayerDefaultInit(LCD_DRAW_LAYER, framebuffer_1);

    BSP_LCD_SelectLayer(LCD_DISPLAY_LAYER);
    BSP_LCD_Clear(STUDIO_BG_COLOR);
    BSP_LCD_SetTextColor(FOREGROUND_COLOR);

    BSP_LCD_SelectLayer(LCD_DRAW_LAYER);
    BSP_LCD_Clear(STUDIO_BG_COLOR);
    BSP_LCD_SetTextColor(FOREGROUND_COLOR);

    /* Layer 0 stays visible for the whole run.  The two framebuffer addresses,
     * rather than the two hardware layers, alternate front/back roles. */
    s_front_fb = framebuffer_0;
    s_back_fb = framebuffer_1;
    s_pending_front_fb = framebuffer_0;
    s_pending_back_fb = framebuffer_1;
    s_swap_pending = 0u;
    BSP_LCD_SetTransparency(LCD_DISPLAY_LAYER, 255);
    BSP_LCD_SetTransparency(LCD_DRAW_LAYER, 255);
    BSP_LCD_SetLayerVisible_NoReload(LCD_DISPLAY_LAYER, ENABLE);
    BSP_LCD_SetLayerVisible_NoReload(LCD_DRAW_LAYER, DISABLE);
    SET_BIT(LTDC->SRCR, LTDC_SRCR_IMR);
    BSP_LCD_SetLayerAddress_NoReload(LCD_DRAW_LAYER, s_back_fb);
    BSP_LCD_SelectLayer(LCD_DRAW_LAYER);

    BSP_LCD_DisplayOn();

    /* Blue user button (same physical key as WAKEUP on this board). */
    BSP_PB_Init(BUTTON_KEY, BUTTON_MODE_GPIO);

    /* FT5336 on I2C3 via TS_IO_*; chip id 0xA8 == 0x51 when present. */
    TS_IO_Init();
    {
        const uint8_t id = TS_IO_Read(TS_I2C_ADDRESS, 0xA8u);
        s_ts_ok = (id == 0x51u) ? 1u : 0u;
    }
}

/*
 * Radar / collection frame (DatasetCollectionV3 LiveView mirror):
 *   x = lateral (m), y = forward/range (m), z = up (m)
 * Views: front x–z (clamp), side y–z, and isometric — cycled by touch
 * VIEW / blue button.
 */
#define SKEL_DOT_R     4U
#define CLOUD_DOT_R    3U
#define SKEL_MARGIN    16U
#define SKEL_ZOOM      (1.5f)
#define SKEL_PAN_UP_PX    0
#define SKEL_PAN_RIGHT_PX (-60)
#define SKEL_X_MIN    (-1.0f)
#define SKEL_X_MAX    ( 1.0f)
#define SKEL_Y_MIN    (-1.0f)
#define SKEL_Y_MAX    ( 2.0f)
#define SKEL_Z_MIN    (-0.5f)
#define SKEL_Z_MAX    ( 2.0f)
#define GRID_STEP_M   (0.5f)
#define AXIS_LEN_M    (0.6f)
#define VIEW_DEBOUNCE_MS  300u
#define VIEW_BTN_W        96
#define VIEW_BTN_H        36

#define FT5336_TD_STATUS  0x02u
#define FT5336_P1_XH      0x03u
#define FT5336_P1_XL      0x04u
#define FT5336_P1_YH      0x05u
#define FT5336_P1_YL      0x06u

/* mmcupose 19 joints = Kinect25 minus hands 7 & 11 (spine_shoulder kept as last). */
#define MMCUPOSE_NUM_JOINTS  19
#define MMCUPOSE_NUM_BONES   17
static const uint8_t MMCUPOSE_BONES[MMCUPOSE_NUM_BONES][2] = {
    {0, 1}, {1, 2}, {2, 3},
    {4, 5}, {5, 6},
    {7, 8}, {8, 9},
    {10, 11}, {11, 12}, {12, 13},
    {14, 15}, {15, 16}, {16, 17},
    {0, 10}, {0, 14},
    {4, 18}, {7, 18},
};

static const char *view_mode_name(LCD_ViewMode m)
{
    switch (m) {
    case LCD_VIEW_SIDE_YZ:       return "y-z";
    case LCD_VIEW_ISO:           return "iso";
    case LCD_VIEW_FRONT_XZ:
    default:                     return "x-z";
    }
}

LCD_ViewMode LCD_GetViewMode(void)
{
    return s_view;
}

static void cycle_view_mode(void)
{
    const uint32_t now = HAL_GetTick();
    if ((now - s_last_cycle_ms) < VIEW_DEBOUNCE_MS) {
        return;
    }
    s_last_cycle_ms = now;
    s_view = (LCD_ViewMode)(((int)s_view + 1) % (int)LCD_VIEW_COUNT);
}

/* Project world (x,y,z) → plot (u,v) and axis-aligned bounds for the active view. */
static void view_project(float wx, float wy, float wz,
                         float *plot_u, float *plot_v,
                         float *u_min, float *u_max,
                         float *v_min, float *v_max)
{
    switch (s_view) {
    case LCD_VIEW_SIDE_YZ:
        /* Upright (y,z), +90° CCW → (-z, y). */
        *plot_u = -wz;
        *plot_v = wy;
        *u_min = -SKEL_Z_MAX;
        *u_max = -SKEL_Z_MIN;
        *v_min = SKEL_Y_MIN;
        *v_max = SKEL_Y_MAX;
        break;
    case LCD_VIEW_ISO:
        /* Classic isometric: keep all three axes visible. */
        *plot_u = wx - wy;
        *plot_v = wz + 0.5f * (wx + wy);
        *u_min = SKEL_X_MIN - SKEL_Y_MAX;
        *u_max = SKEL_X_MAX - SKEL_Y_MIN;
        *v_min = SKEL_Z_MIN + 0.5f * (SKEL_X_MIN + SKEL_Y_MIN);
        *v_max = SKEL_Z_MAX + 0.5f * (SKEL_X_MAX + SKEL_Y_MAX);
        break;
    case LCD_VIEW_FRONT_XZ:
    default:
        /* Upright (x,z), +90° CCW → (-z, x). */
        *plot_u = -wz;
        *plot_v = wx;
        *u_min = -SKEL_Z_MAX;
        *u_max = -SKEL_Z_MIN;
        *v_min = SKEL_X_MIN;
        *v_max = SKEL_X_MAX;
        break;
    }
}

/* Returns 1 if inside the zoomed metric window (what fills the LCD). */
static int skel_world_to_screen_ex(float wx, float wy, float wz,
                                   uint32_t W, uint32_t H,
                                   int clamp, int *sx, int *sy)
{
    float plot_u, plot_v, u_min, u_max, v_min, v_max;
    view_project(wx, wy, wz, &plot_u, &plot_v, &u_min, &u_max, &v_min, &v_max);

    const float drawable_w = (W > 2U * SKEL_MARGIN) ? (float)(W - 2U * SKEL_MARGIN) : 1.f;
    const float drawable_h = (H > 2U * SKEL_MARGIN) ? (float)(H - 2U * SKEL_MARGIN) : 1.f;
    const float span_u = (u_max - u_min) / SKEL_ZOOM;
    const float span_v = (v_max - v_min) / SKEL_ZOOM;
    const float u_mid = 0.5f * (u_min + u_max);
    const float v_mid = 0.5f * (v_min + v_max);
    const float u0 = u_mid - 0.5f * span_u;
    const float v0 = v_mid - 0.5f * span_v;
    const float u1 = u_mid + 0.5f * span_u;
    const float v1 = v_mid + 0.5f * span_v;

    float mpp = (u1 - u0) / drawable_w;
    const float mpp_v = (v1 - v0) / drawable_h;
    if (mpp_v > mpp) {
        mpp = mpp_v;
    }

    const float used_w = (u1 - u0) / mpp;
    const float used_h = (v1 - v0) / mpp;
    const float ox = (float)SKEL_MARGIN + 0.5f * (drawable_w - used_w)
                     + (float)SKEL_PAN_RIGHT_PX;
    const float oy = (float)SKEL_MARGIN + 0.5f * (drawable_h - used_h)
                     - (float)SKEL_PAN_UP_PX;

    float u = (plot_u - u0) / mpp;
    float v = (v1 - plot_v) / mpp;

    int ix = (int)(ox + u + 0.5f);
    int iy = (int)(oy + v + 0.5f);
    const int inside = (plot_u >= u0 && plot_u <= u1 && plot_v >= v0 && plot_v <= v1);

    if (clamp) {
        if (ix < (int)SKEL_DOT_R) {
            ix = (int)SKEL_DOT_R;
        }
        if (iy < (int)SKEL_DOT_R) {
            iy = (int)SKEL_DOT_R;
        }
        if (ix > (int)W - (int)SKEL_DOT_R - 1) {
            ix = (int)W - (int)SKEL_DOT_R - 1;
        }
        if (iy > (int)H - (int)SKEL_DOT_R - 1) {
            iy = (int)H - (int)SKEL_DOT_R - 1;
        }
    }
    *sx = ix;
    *sy = iy;
    return inside;
}

static int clampi(int v, int lo, int hi)
{
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static void draw_line_clamped(int x0, int y0, int x1, int y1, uint32_t W, uint32_t H)
{
    const int xmax = (int)W - 1;
    const int ymax = (int)H - 1;
    x0 = clampi(x0, 0, xmax);
    y0 = clampi(y0, 0, ymax);
    x1 = clampi(x1, 0, xmax);
    y1 = clampi(y1, 0, ymax);
    BSP_LCD_DrawLine((uint16_t)x0, (uint16_t)y0, (uint16_t)x1, (uint16_t)y1);
}

static void draw_thick_line(int x0, int y0, int x1, int y1, uint32_t W, uint32_t H)
{
    draw_line_clamped(x0, y0, x1, y1, W, H);
    draw_line_clamped(x0, y0 + 1, x1, y1 + 1, W, H);
    draw_line_clamped(x0 + 1, y0, x1 + 1, y1, W, H);
}

static void view_btn_rect(uint32_t W, uint32_t H, int *x0, int *y0, int *x1, int *y1)
{
    *x1 = (int)W - 8;
    *y1 = (int)H - 8;
    *x0 = *x1 - VIEW_BTN_W;
    *y0 = *y1 - VIEW_BTN_H;
    if (*x0 < 0) {
        *x0 = 0;
    }
    if (*y0 < 0) {
        *y0 = 0;
    }
}

static int touch_in_view_btn(uint16_t tx, uint16_t ty, uint32_t W, uint32_t H)
{
    int x0, y0, x1, y1;
    view_btn_rect(W, H, &x0, &y0, &x1, &y1);
    return ((int)tx >= x0 && (int)tx <= x1 && (int)ty >= y0 && (int)ty <= y1);
}

static void draw_view_button(uint32_t W, uint32_t H)
{
    int x0, y0, x1, y1;
    char label[16];
    view_btn_rect(W, H, &x0, &y0, &x1, &y1);

    BSP_LCD_SetTextColor(BTN_COLOR);
    BSP_LCD_FillRect((uint16_t)x0, (uint16_t)y0,
                     (uint16_t)(x1 - x0), (uint16_t)(y1 - y0));
    BSP_LCD_SetTextColor(LCD_COLOR_LIGHTCYAN);
    BSP_LCD_DrawRect((uint16_t)x0, (uint16_t)y0,
                     (uint16_t)(x1 - x0), (uint16_t)(y1 - y0));

    (void)snprintf(label, sizeof(label), "VIEW %s", view_mode_name(s_view));
    BSP_LCD_SetFont(&Font12);
    BSP_LCD_SetBackColor(BTN_COLOR);
    BSP_LCD_SetTextColor(LCD_COLOR_WHITE);
    BSP_LCD_DisplayStringAt((uint16_t)(x0 + 6), (uint16_t)(y0 + 10),
                            (uint8_t *)label, LEFT_MODE);
}

/* Metric grid for the active view. */
static void draw_liveview_grid(uint32_t W, uint32_t H)
{
    float a;
    float b;

    BSP_LCD_SetTextColor(GRID_COLOR);

    if (s_view == LCD_VIEW_ISO) {
        /* Floor grid at z=0 in x–y, projected isometrically. */
        for (a = SKEL_X_MIN; a <= SKEL_X_MAX + 0.001f; a += GRID_STEP_M) {
            int x0, y0, x1, y1;
            (void)skel_world_to_screen_ex(a, SKEL_Y_MIN, 0.f, W, H, 0, &x0, &y0);
            (void)skel_world_to_screen_ex(a, SKEL_Y_MAX, 0.f, W, H, 0, &x1, &y1);
            draw_line_clamped(x0, y0, x1, y1, W, H);
        }
        for (b = SKEL_Y_MIN; b <= SKEL_Y_MAX + 0.001f; b += GRID_STEP_M) {
            int x0, y0, x1, y1;
            (void)skel_world_to_screen_ex(SKEL_X_MIN, b, 0.f, W, H, 0, &x0, &y0);
            (void)skel_world_to_screen_ex(SKEL_X_MAX, b, 0.f, W, H, 0, &x1, &y1);
            draw_line_clamped(x0, y0, x1, y1, W, H);
        }
        return;
    }

    if (s_view == LCD_VIEW_SIDE_YZ) {
        for (a = SKEL_Y_MIN; a <= SKEL_Y_MAX + 0.001f; a += GRID_STEP_M) {
            int x0, y0, x1, y1;
            (void)skel_world_to_screen_ex(0.f, a, SKEL_Z_MIN, W, H, 0, &x0, &y0);
            (void)skel_world_to_screen_ex(0.f, a, SKEL_Z_MAX, W, H, 0, &x1, &y1);
            draw_line_clamped(x0, y0, x1, y1, W, H);
        }
        for (b = SKEL_Z_MIN; b <= SKEL_Z_MAX + 0.001f; b += GRID_STEP_M) {
            int x0, y0, x1, y1;
            (void)skel_world_to_screen_ex(0.f, SKEL_Y_MIN, b, W, H, 0, &x0, &y0);
            (void)skel_world_to_screen_ex(0.f, SKEL_Y_MAX, b, W, H, 0, &x1, &y1);
            draw_line_clamped(x0, y0, x1, y1, W, H);
        }
        return;
    }

    /* Front x–z */
    for (a = SKEL_X_MIN; a <= SKEL_X_MAX + 0.001f; a += GRID_STEP_M) {
        int x0, y0, x1, y1;
        (void)skel_world_to_screen_ex(a, 0.f, SKEL_Z_MIN, W, H, 0, &x0, &y0);
        (void)skel_world_to_screen_ex(a, 0.f, SKEL_Z_MAX, W, H, 0, &x1, &y1);
        draw_line_clamped(x0, y0, x1, y1, W, H);
    }
    for (b = SKEL_Z_MIN; b <= SKEL_Z_MAX + 0.001f; b += GRID_STEP_M) {
        int x0, y0, x1, y1;
        (void)skel_world_to_screen_ex(SKEL_X_MIN, 0.f, b, W, H, 0, &x0, &y0);
        (void)skel_world_to_screen_ex(SKEL_X_MAX, 0.f, b, W, H, 0, &x1, &y1);
        draw_line_clamped(x0, y0, x1, y1, W, H);
    }
}

static void draw_liveview_axes(uint32_t W, uint32_t H)
{
    int ox, oy, ax, ay, bx, by, cx, cy;

    (void)skel_world_to_screen_ex(0.f, 0.f, 0.f, W, H, 0, &ox, &oy);

    if (s_view == LCD_VIEW_SIDE_YZ) {
        (void)skel_world_to_screen_ex(0.f, AXIS_LEN_M, 0.f, W, H, 0, &ax, &ay); /* +y green */
        (void)skel_world_to_screen_ex(0.f, 0.f, AXIS_LEN_M, W, H, 0, &bx, &by); /* +z blue */
        BSP_LCD_SetTextColor(LCD_COLOR_GREEN);
        draw_thick_line(ox, oy, ax, ay, W, H);
        BSP_LCD_SetTextColor(LCD_COLOR_BLUE);
        draw_thick_line(ox, oy, bx, by, W, H);
    } else if (s_view == LCD_VIEW_ISO) {
        (void)skel_world_to_screen_ex(AXIS_LEN_M, 0.f, 0.f, W, H, 0, &ax, &ay); /* +x red */
        (void)skel_world_to_screen_ex(0.f, AXIS_LEN_M, 0.f, W, H, 0, &bx, &by); /* +y green */
        (void)skel_world_to_screen_ex(0.f, 0.f, AXIS_LEN_M, W, H, 0, &cx, &cy); /* +z blue */
        BSP_LCD_SetTextColor(LCD_COLOR_RED);
        draw_thick_line(ox, oy, ax, ay, W, H);
        BSP_LCD_SetTextColor(LCD_COLOR_GREEN);
        draw_thick_line(ox, oy, bx, by, W, H);
        BSP_LCD_SetTextColor(LCD_COLOR_BLUE);
        draw_thick_line(ox, oy, cx, cy, W, H);
    } else {
        /* FRONT_XZ axes. */
        (void)skel_world_to_screen_ex(AXIS_LEN_M, 0.f, 0.f, W, H, 0, &ax, &ay); /* +x red */
        (void)skel_world_to_screen_ex(0.f, 0.f, AXIS_LEN_M, W, H, 0, &bx, &by); /* +z blue */
        BSP_LCD_SetTextColor(LCD_COLOR_RED);
        draw_thick_line(ox, oy, ax, ay, W, H);
        BSP_LCD_SetTextColor(LCD_COLOR_BLUE);
        draw_thick_line(ox, oy, bx, by, W, H);
    }

    BSP_LCD_SetTextColor(LCD_COLOR_WHITE);
    if (ox >= 0 && oy >= 0 && ox < (int)W && oy < (int)H) {
        BSP_LCD_FillCircle((uint16_t)ox, (uint16_t)oy, 2U);
    }
}

static void draw_status_label(uint32_t invoke_n, uint32_t n_raw, const char *tag)
{
    char label[56];
    if (tag != NULL && tag[0] != '\0') {
        (void)snprintf(label, sizeof(label), "%s  %s  #%lu  pts=%lu",
                       tag, view_mode_name(s_view),
                       (unsigned long)invoke_n, (unsigned long)n_raw);
    } else {
        (void)snprintf(label, sizeof(label), "%s  invoke=%lu  pts=%lu",
                       view_mode_name(s_view),
                       (unsigned long)invoke_n, (unsigned long)n_raw);
    }
    BSP_LCD_SetFont(&Font16);
    BSP_LCD_SetBackColor(STUDIO_BG_COLOR);
    BSP_LCD_SetTextColor(LABEL_COLOR);
    BSP_LCD_DisplayStringAt(4, 4, (uint8_t *)label, LEFT_MODE);
}

void LCD_PollViewInput(void)
{
    const uint32_t W = BSP_LCD_GetXSize();
    const uint32_t H = BSP_LCD_GetYSize();

    /* Blue button: cycle on press edge. */
    {
        const uint8_t pressed = (BSP_PB_GetState(BUTTON_KEY) != GPIO_PIN_RESET) ? 1u : 0u;
        if (pressed && !s_btn_down) {
            cycle_view_mode();
        }
        s_btn_down = pressed;
    }

    if (!s_ts_ok) {
        return;
    }

    /* FT5336: one-finger poll; cycle only when VIEW button is hit. */
    {
        const uint8_t n = TS_IO_Read(TS_I2C_ADDRESS, FT5336_TD_STATUS) & 0x0Fu;
        if (n > 0u) {
            const uint8_t xh = TS_IO_Read(TS_I2C_ADDRESS, FT5336_P1_XH);
            const uint8_t xl = TS_IO_Read(TS_I2C_ADDRESS, FT5336_P1_XL);
            const uint8_t yh = TS_IO_Read(TS_I2C_ADDRESS, FT5336_P1_YH);
            const uint8_t yl = TS_IO_Read(TS_I2C_ADDRESS, FT5336_P1_YL);
            const uint16_t tx = (uint16_t)(((uint16_t)(xh & 0x0Fu) << 8) | xl);
            const uint16_t ty = (uint16_t)(((uint16_t)(yh & 0x0Fu) << 8) | yl);
            if (!s_touch_down && touch_in_view_btn(tx, ty, W, H)) {
                cycle_view_mode();
            }
            s_touch_down = 1u;
        } else {
            s_touch_down = 0u;
        }
    }
}

void LCD_ClearPose(uint32_t invoke_n)
{
    const uint32_t W = BSP_LCD_GetXSize();
    const uint32_t H = BSP_LCD_GetYSize();

    if (!lcd_begin_frame()) {
        return;
    }
    lcd_clear_back_buffer(STUDIO_BG_COLOR);
    draw_liveview_grid(W, H);
    draw_liveview_axes(W, H);
    draw_status_label(invoke_n, 0u, "no person");
    draw_view_button(W, H);
    lcd_present_frame();
}

void LCD_DrawPoseWithCloud(const float *x, const float *y, const float *z, int count,
                           const float *raw_pc, uint32_t n_raw, uint32_t floats_per_pt,
                           const float *trans_xyz, uint32_t invoke_n)
{
    int i;
    const float tx = (trans_xyz != NULL) ? trans_xyz[0] : 0.f;
    const float ty = (trans_xyz != NULL) ? trans_xyz[1] : 0.f;
    const float tz = (trans_xyz != NULL) ? trans_xyz[2] : 0.f;
    if (x == NULL || y == NULL || z == NULL || count <= 0) {
        return;
    }

    {
        const uint32_t W = BSP_LCD_GetXSize();
        const uint32_t H = BSP_LCD_GetYSize();
        uint32_t sx[MMCUPOSE_NUM_JOINTS];
        uint32_t sy[MMCUPOSE_NUM_JOINTS];
        const int n_joints = (count < MMCUPOSE_NUM_JOINTS) ? count : MMCUPOSE_NUM_JOINTS;

        if (!lcd_begin_frame()) {
            return;
        }
        lcd_clear_back_buffer(STUDIO_BG_COLOR);
        draw_liveview_grid(W, H);
        draw_liveview_axes(W, H);

        if (raw_pc != NULL && n_raw > 0u && floats_per_pt >= 3u) {
            uint32_t p;
            BSP_LCD_SetTextColor(CLOUD_COLOR);
            for (p = 0u; p < n_raw; ++p) {
                const float *pt = &raw_pc[p * floats_per_pt];
                const float px = pt[0] + tx;
                const float py = pt[1] + ty;
                const float pz = pt[2] + tz;
                int ix;
                int iy;
                if (px != px || py != py || pz != pz) {
                    continue;
                }
                (void)skel_world_to_screen_ex(px, py, pz, W, H, 1, &ix, &iy);
                BSP_LCD_FillCircle((uint16_t)ix, (uint16_t)iy, CLOUD_DOT_R);
            }
        }

        for (i = 0; i < n_joints; i++) {
            int ix;
            int iy;
            (void)skel_world_to_screen_ex(x[i], y[i], z[i], W, H, 1, &ix, &iy);
            sx[i] = (uint32_t)ix;
            sy[i] = (uint32_t)iy;
        }

        BSP_LCD_SetTextColor(SKEL_COLOR);
        if (n_joints >= MMCUPOSE_NUM_JOINTS) {
            for (i = 0; i < MMCUPOSE_NUM_BONES; i++) {
                const uint8_t a = MMCUPOSE_BONES[i][0];
                const uint8_t b = MMCUPOSE_BONES[i][1];
                draw_thick_line((int)sx[a], (int)sy[a], (int)sx[b], (int)sy[b], W, H);
            }
        } else {
            for (i = 1; i < n_joints; i++) {
                draw_thick_line((int)sx[i - 1], (int)sy[i - 1], (int)sx[i], (int)sy[i], W, H);
            }
        }

        for (i = 0; i < n_joints; i++) {
            BSP_LCD_FillCircle(sx[i], sy[i], SKEL_DOT_R);
        }

        draw_status_label(invoke_n, n_raw, NULL);
        draw_view_button(W, H);
        lcd_present_frame();
    }
}

void LCD_DrawSkeletonDots(const float *x, const float *y, const float *z,
                          int count, uint32_t invoke_n)
{
    LCD_DrawPoseWithCloud(x, y, z, count, NULL, 0u, 0u, NULL, invoke_n);
}

/* MMFi 17 joints */
#define MMFI_NUM_JOINTS  17
#define MMFI_NUM_BONES   16

static const uint8_t MMFI_BONES[MMFI_NUM_BONES][2] = {
    {0, 1}, {1, 2}, {2, 3},
    {0, 4}, {4, 5}, {5, 6},
    {0, 7}, {7, 8}, {8, 9}, {9, 10},
    {8, 11}, {11, 12}, {12, 13},
    {8, 14}, {14, 15}, {15, 16},
};

void mmFi_LCD_DrawSkeletonDots(const float *x, const float *y, const float *z,
                               int count, uint32_t invoke_n)
{
    int i;
    if (x == NULL || y == NULL || z == NULL || count < MMFI_NUM_JOINTS) {
        return;
    }

    {
        const uint32_t W = BSP_LCD_GetXSize();
        const uint32_t H = BSP_LCD_GetYSize();
        uint32_t sx[MMFI_NUM_JOINTS];
        uint32_t sy[MMFI_NUM_JOINTS];
        for (i = 0; i < MMFI_NUM_JOINTS; i++) {
            int ix;
            int iy;
            (void)skel_world_to_screen_ex(x[i], y[i], z[i], W, H, 1, &ix, &iy);
            sx[i] = (uint32_t)ix;
            sy[i] = (uint32_t)iy;
        }

        if (!lcd_begin_frame()) {
            return;
        }
        lcd_clear_back_buffer(STUDIO_BG_COLOR);
        draw_liveview_grid(W, H);
        draw_liveview_axes(W, H);

        BSP_LCD_SetTextColor(SKEL_COLOR);
        for (i = 0; i < MMFI_NUM_BONES; i++) {
            const uint8_t a = MMFI_BONES[i][0];
            const uint8_t b = MMFI_BONES[i][1];
            draw_thick_line((int)sx[a], (int)sy[a], (int)sx[b], (int)sy[b], W, H);
        }

        for (i = 0; i < MMFI_NUM_JOINTS; i++) {
            BSP_LCD_FillCircle(sx[i], sy[i], SKEL_DOT_R);
        }

        draw_status_label(invoke_n, 0u, "mmfi");
        draw_view_button(W, H);
        lcd_present_frame();
    }
}
