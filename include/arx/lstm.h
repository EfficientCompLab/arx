#ifndef ARX_LSTM_H
#define ARX_LSTM_H

#include <stdint.h>

/* One int8 LSTM step (int8 gate matmuls + fp32 activations, gates IOFC, h/c in place); x_scale/h_scale <=0 = dynamic. */
void arx_lstm_step_i8(float *h, float *c, const float *x_t,
                      const int8_t *const Wg[4], const float *const Wgs[4],
                      const int8_t *const Ug[4], const float *const Ugs[4],
                      const float *const bg[4], float x_scale, float h_scale,
                      int embed_dim, int rnn_units,
                      int8_t *x_q, int8_t *h_q, int32_t *acc, float *gate);

/* int16x8 variant of arx_lstm_step_i8: int16 activations x int8 gate weights. */
void arx_lstm_step_i16(float *h, float *c, const float *x_t,
                       const int8_t *const Wg[4], const float *const Wgs[4],
                       const int8_t *const Ug[4], const float *const Ugs[4],
                       const float *const bg[4], float x_scale, float h_scale,
                       int embed_dim, int rnn_units,
                       int16_t *x_q, int16_t *h_q, int32_t *acc, float *gate);

#endif
