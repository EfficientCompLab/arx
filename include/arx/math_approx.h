#ifndef ARX_MATH_APPROX_H
#define ARX_MATH_APPROX_H

float arx_mod_exp(float x, int terms);   /* e^x, sign-correct, libm-free */
float arx_sigmoid(float x, int terms);   /* 1 / (1 + e^-x) */
float arx_tanh(float x, int terms);      /* (e^2x - 1) / (e^2x + 1) */
float arx_roundf(float x);               /* round half to even */
float arx_rsqrt(float x);                /* 1/sqrt(x), fast inverse sqrt + 3 Newton iters, libm-free */

#endif
