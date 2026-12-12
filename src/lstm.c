/* Laya - small online LSTM mixer, 100% fixed-point (Q12).
 *
 * Architecture: input -> 4 gates (i, f, g, o), H hidden cells -> output
 * probability. Each bit does a forward pass followed by a one-step
 * backward pass (truncated BPTT).
 *
 * Determinism: integer arithmetic only (int32/int64) and build-time
 * lookup tables. No float, no libm calls - identical output on
 * every machine.
 *
 * Fixed-point conventions:
 *   - Activations (h, c, gates, x): Q12, 4096 = 1.0
 *   - Weights (W, U, b, wout): Q12
 *   - Accumulator: Q24 (weights Q12 * inputs Q12)
 */
#include "lstm.h"

#include "activations.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef LSTM_DEBUG
#include <stdio.h>
#endif

#ifndef LSTM_HIDDEN
#define LSTM_HIDDEN 8
#endif

#define H LSTM_HIDDEN
#define MAXIN 16
#define ONE 4096

#ifndef LSTM_SHIFT
#define LSTM_SHIFT 18
#endif

struct LSTM {
  int nin;
  int32_t x[MAXIN];
  int32_t W[4][H][MAXIN];
  int32_t U[4][H][H];
  int32_t b[4][H];
  int32_t h[H], c[H];
  int32_t h_prev[H], c_prev[H];
  int32_t gates[4][H]; /* i, f, g, o (activated, Q12) */
  int32_t tanh_c[H];
  int32_t wout[H];
  int p; /* last 12-bit prediction */
};

static uint32_t rng_state = 0x12345678u;

/* Small deterministic random Q12 value ~ [-128, 127] (approx. +/-0.03). */
static int32_t frand(void) {
  rng_state = rng_state * 1664525u + 1013904223u;
  return (int32_t)((rng_state >> 16) & 0xff) - 128;
}

static int32_t clamp12(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

/* Keep the weight within +/-4.0 (Q12). */
static int32_t clipw(int32_t v) { return clamp12(v, -4 * ONE, 4 * ONE); }

/* Q12 value -> table index (v in [-4, 4) covered, clamped outside). */
static int act_idx(int32_t v) {
  v = clamp12(v, -16384, 16383);
  return (int)(v >> 4) + 2048;
}

LSTM *lstm_new(void) {
  LSTM *l = (LSTM *)calloc(1, sizeof(LSTM));
  if (!l) return NULL;
  for (int g = 0; g < 4; g++)
    for (int j = 0; j < H; j++) {
      for (int k = 0; k < MAXIN; k++) l->W[g][j][k] = frand();
      for (int k = 0; k < H; k++) l->U[g][j][k] = frand();
    }
  for (int j = 0; j < H; j++) l->b[1][j] = ONE; /* forget gate default open */
  for (int j = 0; j < H; j++) l->wout[j] = frand();
  return l;
}

void lstm_free(LSTM *l) { free(l); }

int lstm_predict(LSTM *l, const int *xi, int n) {
  if (n > MAXIN) n = MAXIN;
  l->nin = n;
  /* Convert stretch (-2047..2047) to Q12: x * 2 */
  for (int k = 0; k < n; k++) l->x[k] = xi[k] * 2;

  memcpy(l->h_prev, l->h, sizeof(l->h));
  memcpy(l->c_prev, l->c, sizeof(l->c));

  for (int j = 0; j < H; j++) {
    int64_t si = (int64_t)l->b[0][j] << 12;
    int64_t sf = (int64_t)l->b[1][j] << 12;
    int64_t sg = (int64_t)l->b[2][j] << 12;
    int64_t so = (int64_t)l->b[3][j] << 12;
    for (int k = 0; k < n; k++) {
      si += (int64_t)l->W[0][j][k] * l->x[k];
      sf += (int64_t)l->W[1][j][k] * l->x[k];
      sg += (int64_t)l->W[2][j][k] * l->x[k];
      so += (int64_t)l->W[3][j][k] * l->x[k];
    }
    for (int k = 0; k < H; k++) {
      si += (int64_t)l->U[0][j][k] * l->h_prev[k];
      sf += (int64_t)l->U[1][j][k] * l->h_prev[k];
      sg += (int64_t)l->U[2][j][k] * l->h_prev[k];
      so += (int64_t)l->U[3][j][k] * l->h_prev[k];
    }
    int32_t i = SIGMOID_TAB[act_idx((int32_t)(si >> 12))];
    int32_t f = SIGMOID_TAB[act_idx((int32_t)(sf >> 12))];
    int32_t g = TANH_TAB[act_idx((int32_t)(sg >> 12))];
    int32_t o = SIGMOID_TAB[act_idx((int32_t)(so >> 12))];
    l->gates[0][j] = i;
    l->gates[1][j] = f;
    l->gates[2][j] = g;
    l->gates[3][j] = o;
    int32_t cj = ((f * l->c_prev[j]) >> 12) + ((i * g) >> 12);
    l->c[j] = clamp12(cj, -2 * ONE, 2 * ONE);
    l->tanh_c[j] = TANH_TAB[act_idx(l->c[j])];
    l->h[j] = (o * l->tanh_c[j]) >> 12;
  }

  int64_t z = 0;
  for (int j = 0; j < H; j++) z += (int64_t)l->wout[j] * l->h[j];
  /* z Q24 -> stretch units: (z >> 12) Q12 logit, /2 -> stretch */
  int s = (int)((z >> 12) >> 1);
  s = clamp12(s, -2048, 2047);
  int p12 = SQUASH_TAB[s + 2048];
  if (p12 < 1) p12 = 1;
  if (p12 > 4094) p12 = 4094;
  l->p = p12;
  return p12;
}

void lstm_update(LSTM *l, int bit) {
  int target = bit ? 4095 : 0;
  int32_t dl = target - l->p;

#ifdef LSTM_DEBUG
  static long dbg_n = 0, dbg_sat = 0, dbg_n1 = 0, dbg_n0 = 0;
  static double dbg_p1 = 0, dbg_p0 = 0;
  static int dbg_cmax = 0;
  dbg_n++;
  if (bit) {
    dbg_p1 += l->p / 4096.0;
    dbg_n1++;
  } else {
    dbg_p0 += l->p / 4096.0;
    dbg_n0++;
  }
  if (l->p <= 1 || l->p >= 4094) dbg_sat++;
  for (int j = 0; j < H; j++) {
    int ac = l->c[j] < 0 ? -l->c[j] : l->c[j];
    if (ac > dbg_cmax) dbg_cmax = ac;
  }
  if (dbg_n % 100000 == 0) {
    fprintf(stderr, "bits=%ld p1=%.3f p0=%.3f sat=%ld cmax=%d\n", dbg_n,
            dbg_n1 ? dbg_p1 / dbg_n1 : 0.0, dbg_n0 ? dbg_p0 / dbg_n0 : 0.0,
            dbg_sat, dbg_cmax);
    dbg_n1 = dbg_n0 = 0;
    dbg_p1 = dbg_p0 = 0;
    dbg_sat = 0;
    dbg_cmax = 0;
  }
#endif

  int32_t dh[H];
  for (int j = 0; j < H; j++)
    dh[j] = (int32_t)(((int64_t)dl * l->wout[j]) >> 12);
  for (int j = 0; j < H; j++)
    l->wout[j] = clamp12(
        l->wout[j] + (int32_t)(((int64_t)dl * l->h[j]) >> (LSTM_SHIFT + 2)),
        -ONE, ONE);

  for (int j = 0; j < H; j++) {
    int32_t tc = l->tanh_c[j];
    int32_t o = l->gates[3][j];
    int32_t i = l->gates[0][j];
    int32_t f = l->gates[1][j];
    int32_t g = l->gates[2][j];

    int32_t dc = (int32_t)(((int64_t)dh[j] * o >> 12));
    dc = (int32_t)(((int64_t)dc * (ONE - ((tc * tc) >> 12))) >> 12);
    int32_t d_o = (int32_t)(((int64_t)dh[j] * tc) >> 12);
    int32_t d_i = (int32_t)(((int64_t)dc * g) >> 12);
    int32_t d_g = (int32_t)(((int64_t)dc * i) >> 12);
    int32_t d_f = (int32_t)(((int64_t)dc * l->c_prev[j]) >> 12);

    int32_t zi = clamp12((int32_t)(((int64_t)d_i * i >> 12) * (ONE - i) >> 12),
                        -ONE, ONE);
    int32_t zf = clamp12((int32_t)(((int64_t)d_f * f >> 12) * (ONE - f) >> 12),
                        -ONE, ONE);
    int32_t zg = clamp12(
        (int32_t)(((int64_t)d_g * (ONE - ((g * g) >> 12))) >> 12), -ONE, ONE);
    int32_t zo = clamp12((int32_t)(((int64_t)d_o * o >> 12) * (ONE - o) >> 12),
                        -ONE, ONE);

    for (int k = 0; k < l->nin; k++) {
      int32_t xk = l->x[k];
      l->W[0][j][k] += (int32_t)(((int64_t)zi * xk) >> LSTM_SHIFT);
      l->W[1][j][k] += (int32_t)(((int64_t)zf * xk) >> LSTM_SHIFT);
      l->W[2][j][k] += (int32_t)(((int64_t)zg * xk) >> LSTM_SHIFT);
      l->W[3][j][k] += (int32_t)(((int64_t)zo * xk) >> LSTM_SHIFT);
    }
    for (int k = 0; k < H; k++) {
      int32_t hk = l->h_prev[k];
      l->U[0][j][k] = clipw(l->U[0][j][k] + (int32_t)(((int64_t)zi * hk) >> LSTM_SHIFT));
      l->U[1][j][k] = clipw(l->U[1][j][k] + (int32_t)(((int64_t)zf * hk) >> LSTM_SHIFT));
      l->U[2][j][k] = clipw(l->U[2][j][k] + (int32_t)(((int64_t)zg * hk) >> LSTM_SHIFT));
      l->U[3][j][k] = clipw(l->U[3][j][k] + (int32_t)(((int64_t)zo * hk) >> LSTM_SHIFT));
    }
    /* bias update: Q12, LR ~ 1/64 */
    l->b[0][j] = clipw(l->b[0][j] + (zi >> 6));
    l->b[1][j] = clipw(l->b[1][j] + (zf >> 6));
    l->b[2][j] = clipw(l->b[2][j] + (zg >> 6));
    l->b[3][j] = clipw(l->b[3][j] + (zo >> 6));

    /* Weight clipping: keep values within +/-4.0 */
    for (int k = 0; k < l->nin; k++) {
      if (l->W[0][j][k] > 4 * ONE) l->W[0][j][k] = 4 * ONE;
      if (l->W[1][j][k] > 4 * ONE) l->W[1][j][k] = 4 * ONE;
      if (l->W[2][j][k] > 4 * ONE) l->W[2][j][k] = 4 * ONE;
      if (l->W[3][j][k] > 4 * ONE) l->W[3][j][k] = 4 * ONE;
      if (l->W[0][j][k] < -4 * ONE) l->W[0][j][k] = -4 * ONE;
      if (l->W[1][j][k] < -4 * ONE) l->W[1][j][k] = -4 * ONE;
      if (l->W[2][j][k] < -4 * ONE) l->W[2][j][k] = -4 * ONE;
      if (l->W[3][j][k] < -4 * ONE) l->W[3][j][k] = -4 * ONE;
    }
  }
}
