#ifndef ARX_QUANT_H
#define ARX_QUANT_H

#include <stddef.h>
#include <stdint.h>

/* Per-tensor symmetric MinMax int8 quantize, returns scale (max|x|/127). */
float arx_quantize_i8(int8_t *output, const float *input, size_t size);

/* int8 quantize with a fixed precalibrated scale. */
void arx_quantize_scale_i8(int8_t *output, const float *input, size_t size, float scale);

/* int16 symmetric quantize (scale=max|x|/32767) and fixed-scale variant. */
float arx_quantize_i16(int16_t *output, const float *input, size_t size);
void arx_quantize_scale_i16(int16_t *output, const float *input, size_t size, float scale);

/* Per-tensor symmetric percentile int8 quantize (outliers above pct saturate). */
float arx_quantize_percentile_i8(int8_t *output, const float *input, size_t size, float percentile);

/* int8 dequantize: output[i] = (input[i] - zero_point) * scale. */
void arx_dequantize_i8(float *output, const int8_t *input, size_t size,
                       float scale, int8_t zero_point);

/* Per-tensor asymmetric int8 quantize, returns scale and writes zero_point. */
float arx_quantize_asym_i8(int8_t *output, const float *input, size_t size, int8_t *zero_point);

/* uint8 -> int8 rebase (lossless: out[i] = input[i] - 128; caller does zp -= 128). */
void arx_rebase_u8_i8(int8_t *output, const uint8_t *input, size_t size);

#endif
