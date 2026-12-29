/*
 * model_runner.cpp
 *
 *  Created on: Aug 3, 2026
 *      Author: nuvolerosa
 */

#include "model_runner.h"
#include "Models/CONTROL.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/cortex_m_generic/debug_log_callback.h"

#include "Utils/lcd.h"
#include "Utils/uart_debug.h"
#include "Utils/uart_radar.h"
#include "Cfg/preprocessing_cfg.h"

#include <cstring>

extern const PipelineConfig default_config;

namespace {

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

/* The mmcupose f16p64 TCN requires 135,716 bytes in this arena. */
constexpr uint32_t kTensorArenaSize = 140000u;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

constexpr int kNumJoints = 19;
constexpr int kCoordinatesPerJoint = 3;
constexpr int kExpectedInputElements =
    static_cast<int>(WINDOW_SIZE * TARGET_NUM_POINTS * 6u);

using ModelResolver = tflite::MicroMutableOpResolver<5>;

void TflmDebugLogToUart(const char* text)
{
    const size_t length = std::strlen(text);
    if (length > 0u) {
        (void)HAL_UART_Transmit(
            &DebugUartHandler,
            const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(text)),
            static_cast<uint16_t>(length), HAL_MAX_DELAY);
    }

    static const char kCrLf[] = "\r\n";
    (void)HAL_UART_Transmit(
        &DebugUartHandler,
        const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(kCrLf)), 2u,
        HAL_MAX_DELAY);
}

TfLiteStatus RegisterModelOps(ModelResolver& resolver)
{
    TfLiteStatus status;

    /* Common GF encoder and output-head operators. */
    status = resolver.AddReshape();
    if (status != kTfLiteOk) return status;
    status = resolver.AddConv2D(tflite::Register_CONV_2D_INT8());
    if (status != kTfLiteOk) return status;
    status = resolver.AddMean();
    if (status != kTfLiteOk) return status;
    status = resolver.AddFullyConnected(tflite::Register_FULLY_CONNECTED_INT8());
    if (status != kTfLiteOk) return status;

    /* mmcupose TCN temporal block. */
    status = resolver.AddPad();
    if (status != kTfLiteOk) return status;

    return kTfLiteOk;
}

} /* namespace */

void Init_TFLM_functionalities(void)
{
    tflite::InitializeTarget();
    RegisterDebugLogCallback(TflmDebugLogToUart);

    model = tflite::GetModel(CONTROL_MODEL_DATA);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        MicroPrintf("Model schema %d != supported %d.", model->version(),
                    TFLITE_SCHEMA_VERSION);
        while (1) {
        }
    }

    MicroPrintf("Dataset: %s", CONTROL_DATASET_NAME);
    MicroPrintf("Model size: %d bytes", CONTROL_MODEL_LEN);
    MicroPrintf("Tensor arena configured: %u bytes",
                static_cast<unsigned>(kTensorArenaSize));

    static ModelResolver resolver;
    if (RegisterModelOps(resolver) != kTfLiteOk) {
        MicroPrintf("Operator resolver setup failed.");
        while (1) {
        }
    }

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        MicroPrintf("AllocateTensors() failed. Increase kTensorArenaSize (%u bytes).",
                    static_cast<unsigned>(kTensorArenaSize));
        while (1) {
        }
    }

    MicroPrintf("Tensor arena used: %u bytes",
                static_cast<unsigned>(interpreter->arena_used_bytes()));

    model_input = interpreter->input(0);
    model_output = interpreter->output(0);

    if ((model_input == nullptr) || (model_input->type != kTfLiteInt8) ||
        (static_cast<int>(model_input->bytes) != kExpectedInputElements)) {
        MicroPrintf("Unexpected model input: type=%d bytes=%d expected=%d",
                    (model_input == nullptr) ? -1 : static_cast<int>(model_input->type),
                    (model_input == nullptr) ? -1 : static_cast<int>(model_input->bytes),
                    kExpectedInputElements);
        while (1) {
        }
    }

    if ((model_output == nullptr) || (model_output->type != kTfLiteInt8)) {
        MicroPrintf("Unexpected model output type: %d",
                    (model_output == nullptr) ? -1 : static_cast<int>(model_output->type));
        while (1) {
        }
    }
}

uint32_t model_tensor_arena_reserved_bytes(void)
{
    return static_cast<uint32_t>(sizeof(tensor_arena));
}

uint32_t model_tensor_arena_used_bytes(void)
{
    return (interpreter == nullptr)
               ? 0u
               : static_cast<uint32_t>(interpreter->arena_used_bytes());
}

void model_run(const float* out_f32, bool present,
               const float* raw_pc, uint32_t n_raw)
{
    static uint32_t invoke_n = 0u;
    static bool have_smooth = false;
    static float smooth_x[kNumJoints];
    static float smooth_y[kNumJoints];
    static float smooth_z[kNumJoints];
    constexpr float kEma = 0.70f;

    if (n_raw > RADAR_MAX_POINTS) {
        n_raw = RADAR_MAX_POINTS;
    }

    if (!present) {
        have_smooth = false;
        ++invoke_n;
        LCD_ClearPose(invoke_n);
        return;
    }

    if ((out_f32 == nullptr) || (model_input == nullptr) ||
        (model_output == nullptr) || (interpreter == nullptr)) {
        MicroPrintf("model_run: not ready");
        return;
    }

    const int input_elements = static_cast<int>(model_input->bytes);
    const float input_scale = model_input->params.scale;
    const int input_zero_point = model_input->params.zero_point;

    for (int i = 0; i < input_elements; ++i) {
        int quantized = static_cast<int>(
                            out_f32[i] / input_scale +
                            ((out_f32[i] >= 0.0f) ? 0.5f : -0.5f)) +
                        input_zero_point;
        if (quantized < -128) quantized = -128;
        if (quantized > 127) quantized = 127;
        model_input->data.int8[i] = static_cast<int8_t>(quantized);
    }

    (void)data_uart_drain();

    if (interpreter->Invoke() != kTfLiteOk) {
        MicroPrintf("Invoke Model Failed.");
        while (1) {
        }
    }
    ++invoke_n;

    if ((invoke_n % 5u) == 0u) {
        MicroPrintf("invoke=%u", static_cast<unsigned>(invoke_n));
    }
    (void)data_uart_drain();

    if ((model_output->data.raw == nullptr) || (model_output->bytes == 0u)) {
        MicroPrintf("Output tensor/data is invalid.");
        while (1) {
        }
    }

    const int coordinates_per_frame = kNumJoints * kCoordinatesPerJoint;
    const int output_elements = static_cast<int>(model_output->bytes);
    if (output_elements < coordinates_per_frame) {
        MicroPrintf("Output too small: bytes=%d expected >= %d", output_elements,
                    coordinates_per_frame);
        return;
    }

    /* Decode the final predicted time step when the model emits a sequence. */
    const int output_frames = output_elements / coordinates_per_frame;
    const int output_base = (output_frames - 1) * coordinates_per_frame;
    const float output_scale = model_output->params.scale;
    const int output_zero_point = model_output->params.zero_point;
    const int8_t* output = model_output->data.int8;

    float x_skeleton[kNumJoints];
    float y_skeleton[kNumJoints];
    float z_skeleton[kNumJoints];

    for (int joint = 0; joint < kNumJoints; ++joint) {
        const int coordinate = output_base + joint * kCoordinatesPerJoint;
        const float x =
            (static_cast<int32_t>(output[coordinate + 0]) - output_zero_point) *
            output_scale;
        const float y =
            (static_cast<int32_t>(output[coordinate + 1]) - output_zero_point) *
            output_scale;
        const float z =
            (static_cast<int32_t>(output[coordinate + 2]) - output_zero_point) *
            output_scale;

        if (!have_smooth) {
            smooth_x[joint] = x;
            smooth_y[joint] = y;
            smooth_z[joint] = z;
        } else {
            smooth_x[joint] = kEma * x + (1.0f - kEma) * smooth_x[joint];
            smooth_y[joint] = kEma * y + (1.0f - kEma) * smooth_y[joint];
            smooth_z[joint] = kEma * z + (1.0f - kEma) * smooth_z[joint];
        }

        x_skeleton[joint] = smooth_x[joint];
        y_skeleton[joint] = smooth_y[joint];
        z_skeleton[joint] = smooth_z[joint];
    }
    have_smooth = true;

    LCD_DrawPoseWithCloud(x_skeleton, y_skeleton, z_skeleton, kNumJoints,
                          raw_pc, n_raw, RADAR_FLOATS_PER_POINT,
                          default_config.trans_xyz, invoke_n);

    (void)data_uart_drain();
    return;
}
