/* Laya - context-mixing predictor (v0.2).
 *
 * Upgrades over v0.1:
 *   - 16-bit probabilities + 8-bit count (for long-memory contexts)
 *   - 8-bit checksum in each hash slot: reduces collision damage
 *   - 10 models: order 0,1,2,3,4,6,8 + word model + 2 sparse models
 *   - match model: matches up to 255 bytes long
 *   - mixer context = partial byte + match state (1024 weight sets)
 *   - 3 APM/SSE stages (c0, c0+prev byte, c0+match state)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "predictor.h"

#include "lstm.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#if defined(EXTRA_RUN) || defined(EXTRA_WORD2) || defined(EXTRA_XML)
#define EXTRA_MODEL 1
#define NMODEL 13
#else
#define NMODEL 12
#endif
#ifdef MATCH2
#define NINPUT (NMODEL + 3) /* models + match + match length + bias */
#else
#define NINPUT (NMODEL + 2) /* models + match + bias */
#endif
#define MIXCTX 256
#define MIXCTXWL 6 /* word-length L1 bank contexts */
#ifdef MIXF_C0
#define MIXF_N 256
#else
#define MIXF_N 4
#endif
#ifndef LIMIT
#define LIMIT 7
#endif
#ifndef MIX_LR
#define MIX_LR 14
#endif
#ifndef APM_RATE
#define APM_RATE 5
#endif
#ifndef MATCH_COEF
#define MATCH_COEF 32
#endif

#ifndef MATCH_BITS
#define MATCH_BITS 25
#endif
#define MATCH_SIZE ((uint32_t)1 << MATCH_BITS)
#define MATCH_MASK (MATCH_SIZE - 1)
#ifndef MINMATCH
#define MINMATCH 6
#endif
#define MAXMATCH 255

#ifndef HBITS
#define HBITS 24
#endif
#ifndef HBITS_HI
#define HBITS_HI HBITS
#endif
#ifndef HBITS_HI2
#define HBITS_HI2 HBITS_HI
#endif

static const int MODEL_BITS[NMODEL] = {
    8,  16, 22,    HBITS,    HBITS_HI2, HBITS_HI2, HBITS_HI2, HBITS_HI2,
    HBITS_HI, HBITS_HI, HBITS_HI, HBITS_HI,
#ifdef EXTRA_MODEL
    HBITS
#endif
};

static int16_t stretch_tab[4096];
static int16_t squash_tab[4096];
static uint16_t rate_tab[LIMIT + 1];
static int tables_ready = 0;

#ifdef BH_STATE
#ifndef LIMIT_SM
#define LIMIT_SM 127
#endif
static uint16_t rate_sm[LIMIT_SM + 1];
static uint8_t nex_tab[256][2];
static int16_t state_n0[256], state_n1[256];

#ifdef BH_STATE2
/* Proper nonstationary counter: (n0,n1) pairs with bounds, as in lpaq.
 * bound(m) = max allowed count when the minimum count is m. */
static int16_t id_map[44][44];

static int sb(int m) {
  static const int b[5] = {42, 41, 13, 6, 5};
  return m < 5 ? b[m] : 0;
}

static void build_nex(void) {
  for (int i = 0; i < 44; i++)
    for (int j = 0; j < 44; j++) id_map[i][j] = -1;

  int ns = 0;
  for (int n0 = 0; n0 <= 42; n0++)
    for (int n1 = 0; n1 <= 42; n1++) {
      int m = n0 < n1 ? n0 : n1, M = n0 < n1 ? n1 : n0;
      if (m < 5 && M <= sb(m)) {
        id_map[n0][n1] = (int16_t)ns;
        state_n0[ns] = (int16_t)n0;
        state_n1[ns] = (int16_t)n1;
        ns++;
      }
    }

  for (int n0 = 0; n0 <= 42; n0++)
    for (int n1 = 0; n1 <= 42; n1++) {
      int s = id_map[n0][n1];
      if (s < 0) continue;
      for (int bit = 0; bit < 2; bit++) {
        int a0 = n0 + (bit == 0), a1 = n1 + (bit == 1);
        for (;;) {
          int m = a0 < a1 ? a0 : a1, M = a0 < a1 ? a1 : a0;
          if (m < 5 && M <= sb(m)) break;
          if (a0 > a1)
            a0 = (a0 + 1) >> 1;
          else
            a1 = (a1 + 1) >> 1;
        }
        nex_tab[s][bit] = (uint8_t)id_map[a0][a1];
      }
    }

  for (int c = 0; c <= LIMIT_SM; c++) rate_sm[c] = (uint16_t)(65536 / (c + 2));
}
#else
/* Simple bit-history state machine:
 * state = (n0 << 4) | n1, counts 0..15.
 * When a bit arrives, its own count is incremented; if the opposite
 * count is large, it is discounted.
 */
static void build_nex(void) {
  for (int s = 0; s < 256; s++) {
    int n0 = s >> 4, n1 = s & 15;
    state_n0[s] = (int16_t)n0;
    state_n1[s] = (int16_t)n1;
    int a0 = n0, a1 = n1 + 1;
    if (a1 > 15) a1 = 15;
    if (a0 > 2) a0 = (a0 + 1) >> 1;
    nex_tab[s][1] = (uint8_t)((a0 << 4) | a1);
    int b0 = n0 + 1, b1 = n1;
    if (b0 > 15) b0 = 15;
    if (b1 > 2) b1 = (b1 + 1) >> 1;
    nex_tab[s][0] = (uint8_t)((b0 << 4) | b1);
  }
  for (int c = 0; c <= LIMIT_SM; c++) rate_sm[c] = (uint16_t)(65536 / (c + 2));
}
#endif
#endif

static void oom(void) {
  fputs("laya: out of memory\n", stderr);
  exit(1);
}

static int squash(int d) {
  static const int t[33] = {
      1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,  310,
      488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975,
      4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) return 4095;
  if (d < -2047) return 1;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}

static void init_tables(void) {
  if (tables_ready) return;
  for (int p = 0; p < 4096; p++) {
    double x = ((double)p + 0.5) / (4096.0 - (double)p - 0.5);
    double v = log(x) * 256.0;
    if (v < -2047.0) v = -2047.0;
    if (v > 2047.0) v = 2047.0;
    stretch_tab[p] = (int16_t)(v < 0 ? v - 0.5 : v + 0.5);
  }
  for (int d = -2048; d < 2048; d++) squash_tab[d + 2048] = (int16_t)squash(d);
  for (int c = 0; c <= LIMIT; c++) rate_tab[c] = (uint16_t)(65536 / (c + 2));
#ifdef BH_STATE
  build_nex();
#endif
  tables_ready = 1;
}

/* Slot: p16 | count8 | checksum8 */
typedef struct {
  uint32_t *t;
  uint32_t mask;
  uint32_t base;
  uint32_t idx;
  uint8_t chk;
  uint32_t v; /* cached slot value (from pr_p to pr_update) */
#ifdef BH_STATE
  uint32_t sm[256]; /* StateMap: state -> p16|count */
  int state;
#endif
} Model;

struct Predictor {
  Model m[NMODEL];
  uint32_t ohash[9]; /* ohash[k] = hash of the last k bytes */

  uint32_t *mm_tab;
  uint8_t *hist;
  size_t hist_len, hist_cap;
  size_t match_ptr;
  int match_len;
  int match_on;
  int msb; /* match state bucket 0..3 */

  int c0, bitpos, prev_byte;

  uint32_t word_hash, prev_word, prev2_word;
  int run_len;
  int word_len_cur;
  uint32_t tag_hash;
  int in_tag;

  int32_t *w, *w2, *wwl, *wf;
  int mix_ctx, mix_ctx2, mix_ctxwl, mix_ctxf;
  int st[NINPUT];
  int p1, p2, pwl, pf;
  int stf[4];
#ifdef LSTM_MIX
  LSTM *lstm;
  int lstm_in[14];
  int lstm_p;
  int stf4[4];
#endif

  uint16_t *apm1, *apm2, *apm3;
  int a1_idx, a2_idx, a3_idx;
#ifdef APM4
  uint16_t *apm4;
  int a4_idx;
  int mlb; /* match length bucket 0..31 */
#endif
};

static void hist_push(Predictor *pr, uint8_t b) {
  if (pr->hist_len == pr->hist_cap) {
    pr->hist_cap *= 2;
    pr->hist = (uint8_t *)realloc(pr->hist, pr->hist_cap);
    if (!pr->hist) oom();
  }
  pr->hist[pr->hist_len++] = b;
}

static int is_word_char(int c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '_';
}

/* Word-length L1 bank context: bucket of the current word length
 * (consecutive word chars ending at prev_byte, tracked in pr_update). */
static int wl_ctx(int word_len_cur) {
  if (word_len_cur <= 0) return 0;
  if (word_len_cur == 1) return 1;
  if (word_len_cur == 2) return 2;
  if (word_len_cur == 3) return 3;
  if (word_len_cur <= 6) return 4;
  return 5;
}

Predictor *pr_new(void) {
  init_tables();
  Predictor *pr = (Predictor *)calloc(1, sizeof(Predictor));
  if (!pr) oom();

  for (int i = 0; i < NMODEL; i++) {
    size_t n = (size_t)1 << MODEL_BITS[i];
    pr->m[i].t = (uint32_t *)calloc(n, sizeof(uint32_t));
    if (!pr->m[i].t) oom();
    pr->m[i].mask = (uint32_t)(n - 1);
#ifdef BH_STATE
    for (int s = 0; s < 256; s++) {
      int n0 = state_n0[s], n1 = state_n1[s];
      int p16 = ((n1 * 2 + 1) << 16) / (2 * (n0 + n1) + 2);
      if (p16 < 1) p16 = 1;
      if (p16 > 65534) p16 = 65534;
      pr->m[i].sm[s] = (uint32_t)p16 << 16;
    }
#endif
  }

  pr->mm_tab = (uint32_t *)calloc(MATCH_SIZE, sizeof(uint32_t));
  if (!pr->mm_tab) oom();

  pr->hist_cap = 1u << 16;
  pr->hist = (uint8_t *)malloc(pr->hist_cap);
  if (!pr->hist) oom();

  pr->w = (int32_t *)malloc(sizeof(int32_t) * MIXCTX * NINPUT);
  pr->w2 = (int32_t *)malloc(sizeof(int32_t) * MIXCTX * NINPUT);
  pr->wwl = (int32_t *)malloc(sizeof(int32_t) * MIXCTXWL * NINPUT);
  pr->wf = (int32_t *)malloc(sizeof(int32_t) * 256 * 4);
  if (!pr->w || !pr->w2 || !pr->wwl || !pr->wf) oom();
  for (int i = 0; i < MIXCTX * NINPUT; i++) pr->w[i] = 65536 / NINPUT;
  for (int i = 0; i < MIXCTX * NINPUT; i++) pr->w2[i] = 65536 / NINPUT;
  for (int i = 0; i < MIXCTXWL * NINPUT; i++) pr->wwl[i] = 65536 / NINPUT;
#ifdef LSTM_MIX
  for (int i = 0; i < 4 * 4; i++) pr->wf[i] = 65536 / 4;
#else
  for (int i = 0; i < 256 * 4; i++) pr->wf[i] = 65536 / 4;
#endif

#ifdef LSTM_MIX
  pr->lstm = lstm_new();
  if (!pr->lstm) oom();
#endif

  pr->apm1 = (uint16_t *)malloc(256 * 33 * sizeof(uint16_t));
  pr->apm2 = (uint16_t *)malloc(65536 * 33 * sizeof(uint16_t));
  pr->apm3 = (uint16_t *)malloc(1024 * 33 * sizeof(uint16_t));
  if (!pr->apm1 || !pr->apm2 || !pr->apm3) oom();
  for (int c = 0; c < 256; c++)
    for (int j = 0; j < 33; j++)
      pr->apm1[c * 33 + j] = (uint16_t)squash((j - 16) * 128);
  for (int c = 0; c < 65536; c++)
    for (int j = 0; j < 33; j++)
      pr->apm2[c * 33 + j] = (uint16_t)squash((j - 16) * 128);
  for (int c = 0; c < 1024; c++)
    for (int j = 0; j < 33; j++)
      pr->apm3[c * 33 + j] = (uint16_t)squash((j - 16) * 128);

#ifdef APM4
  pr->apm4 = (uint16_t *)malloc(8192 * 33 * sizeof(uint16_t));
  if (!pr->apm4) oom();
  for (int c = 0; c < 8192; c++)
    for (int j = 0; j < 33; j++)
      pr->apm4[c * 33 + j] = (uint16_t)squash((j - 16) * 128);
#endif

  pr->c0 = 1;
  pr->bitpos = 0;
  return pr;
}

void pr_free(Predictor *pr) {
  if (!pr) return;
  for (int i = 0; i < NMODEL; i++) free(pr->m[i].t);
  free(pr->mm_tab);
  free(pr->hist);
  free(pr->w);
  free(pr->w2);
  free(pr->wwl);
  free(pr->wf);
#ifdef LSTM_MIX
  lstm_free(pr->lstm);
#endif
  free(pr->apm1);
  free(pr->apm2);
  free(pr->apm3);
#ifdef APM4
  free(pr->apm4);
#endif
  free(pr);
}

static uint32_t hash_bytes(Predictor *pr, int k) {
  uint32_t h = 0;
  if ((size_t)k > pr->hist_len) return 0;
  for (int j = 0; j < k; j++)
    h = h * 0x9E3779B1u + pr->hist[pr->hist_len - 1 - (size_t)j];
  return h;
}

static void update_contexts(Predictor *pr) {
  static const int orders[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  for (int i = 0; i < 9; i++) pr->m[i].base = hash_bytes(pr, orders[i]);
  pr->m[9].base =
      pr->word_hash * 0x9E3779B1u + pr->prev_word * 0x85EBCA6Bu;

  uint32_t s1 = 0, s2 = 0;
  if (pr->hist_len >= 5) {
    s1 = pr->hist[pr->hist_len - 2] * 0x9E3779B1u +
         pr->hist[pr->hist_len - 4];
    s2 = pr->hist[pr->hist_len - 3] * 0x9E3779B1u +
         pr->hist[pr->hist_len - 5] * 0x85EBCA6Bu +
         pr->hist[pr->hist_len - 1];
  }
  pr->m[10].base = s1;
  pr->m[11].base = s2;

#ifdef EXTRA_MODEL
  {
    uint32_t b = 0;
#ifdef EXTRA_RUN
    int rl = pr->run_len < 16 ? pr->run_len : 15;
    b = (uint32_t)pr->hist[pr->hist_len - 1] * 0x9E3779B1u +
        (uint32_t)rl * 0x85EBCA6Bu;
#endif
#ifdef EXTRA_WORD2
    b = pr->word_hash * 0x9E3779B1u + pr->prev_word * 0x85EBCA6Bu +
        pr->prev2_word * 0xC2B2AE35u;
#endif
#ifdef EXTRA_XML
    b = pr->in_tag ? (pr->tag_hash ^ 0xA5A5A5A5u) : pr->tag_hash;
#endif
    pr->m[12].base = b;
  }
#endif
}

int pr_p(Predictor *pr) {
  int n = 0;

  for (int i = 0; i < NMODEL; i++) {
    Model *m = &pr->m[i];
    uint32_t h = m->base ^ ((uint32_t)pr->c0 * 0x9E3779B9u);
    m->idx = h & m->mask;
    m->chk = (uint8_t)(h >> 24);
    uint32_t v = m->t[m->idx];
#ifdef BH_STATE
    int state = 0;
    if (v && (uint8_t)(v >> 8) == m->chk) state = (int)(v & 0xff);
    m->state = state;
    int p16 = (int)(m->sm[state] >> 16);
#else
    m->v = v;
    int p16 = 32768;
    if (v && (v & 0xff) == m->chk) p16 = (int)(v >> 16);
#endif
    int p = p16 >> 4;
    if (p < 1) p = 1;
    if (p > 4094) p = 4094;
    pr->st[n++] = stretch_tab[p];
  }

  int ms = 0;
  if (pr->match_on && pr->match_ptr < pr->hist_len) {
    int pb = pr->hist[pr->match_ptr];
    int prefix = pr->c0 ^ (1 << pr->bitpos);
    if ((pb >> (8 - pr->bitpos)) == prefix) {
      int expected = (pb >> (7 - pr->bitpos)) & 1;
      int strength = 128 + pr->match_len * MATCH_COEF;
      if (strength > 2047) strength = 2047;
      ms = expected ? strength : -strength;
    } else {
      pr->match_on = 0;
    }
  }
  pr->st[n++] = ms;
#ifdef MATCH2
  pr->st[n++] =
      pr->match_on ? (pr->match_len < 64 ? pr->match_len * 32 : 2047) : 0;
#endif
  pr->st[n++] = 256;

  /* Layer 1: two mixers with different contexts. */
  pr->mix_ctx = pr->c0;
  int32_t *w = pr->w + (size_t)pr->mix_ctx * NINPUT;
  int64_t acc = 0;
  for (int i = 0; i < NINPUT; i++) acc += (int64_t)w[i] * pr->st[i];
  pr->p1 = squash((int)(acc >> 16));
  if (pr->p1 < 1) pr->p1 = 1;
  if (pr->p1 > 4094) pr->p1 = 4094;

  pr->mix_ctx2 = pr->prev_byte;
  int32_t *w2 = pr->w2 + (size_t)pr->mix_ctx2 * NINPUT;
  acc = 0;
  for (int i = 0; i < NINPUT; i++) acc += (int64_t)w2[i] * pr->st[i];
  pr->p2 = squash((int)(acc >> 16));
  if (pr->p2 < 1) pr->p2 = 1;
  if (pr->p2 > 4094) pr->p2 = 4094;

  /* Word-length Layer-1 bank: context = bucket(word_len_cur). */
  pr->mix_ctxwl = wl_ctx(pr->word_len_cur);
  int32_t *wwlrow = pr->wwl + (size_t)pr->mix_ctxwl * NINPUT;
  acc = 0;
  for (int i = 0; i < NINPUT; i++) acc += (int64_t)wwlrow[i] * pr->st[i];
  pr->pwl = squash((int)(acc >> 16));
  if (pr->pwl < 1) pr->pwl = 1;
  if (pr->pwl > 4094) pr->pwl = 4094;

#ifdef LSTM_MIX
  /* Give the LSTM all model stretches - the raw signal for the final mixer. */
  for (int i = 0; i < NINPUT; i++) pr->lstm_in[i] = pr->st[i];
  pr->lstm_p = lstm_predict(pr->lstm, pr->lstm_in, NINPUT);

  pr->stf[0] = stretch_tab[pr->p1];
  pr->stf[1] = stretch_tab[pr->p2];
  pr->stf[2] = 256;
  pr->stf4[0] = pr->stf[0];
  pr->stf4[1] = pr->stf[1];
  pr->stf4[2] = pr->stf[2];
  pr->stf4[3] = stretch_tab[pr->lstm_p];
  pr->mix_ctxf = pr->msb;
  int32_t *wf = pr->wf + (size_t)pr->mix_ctxf * 4;
  acc = 0;
  for (int i = 0; i < 4; i++) acc += (int64_t)wf[i] * pr->stf4[i];
  pr->pf = squash((int)(acc >> 16));
  if (pr->pf < 1) pr->pf = 1;
  if (pr->pf > 4094) pr->pf = 4094;
#else
  /* Layer 2: final mixer, context = match state. */
  pr->stf[0] = stretch_tab[pr->p1];
  pr->stf[1] = stretch_tab[pr->p2];
  pr->stf[2] = stretch_tab[pr->pwl];
  pr->stf[3] = 256;
  pr->mix_ctxf = pr->msb;
  int32_t *wf = pr->wf + (size_t)pr->mix_ctxf * 4;
  acc = 0;
  for (int i = 0; i < 4; i++) acc += (int64_t)wf[i] * pr->stf[i];
  pr->pf = squash((int)(acc >> 16));
  if (pr->pf < 1) pr->pf = 1;
  if (pr->pf > 4094) pr->pf = 4094;
#endif

  int p = pr->pf;
  int i1 = p >> 7, w1 = p & 127;
  pr->a1_idx = pr->c0 * 33 + i1;
  int p1 = (pr->apm1[pr->a1_idx] * (128 - w1) +
            pr->apm1[pr->a1_idx + 1] * w1) >> 7;
  p = (p + 3 * p1) >> 2;

  int cx2 = (pr->c0 | (pr->prev_byte << 8)) & 0xffff;
  int i2 = p >> 7, aw2 = p & 127;
  pr->a2_idx = cx2 * 33 + i2;
  int p2 = (pr->apm2[pr->a2_idx] * (128 - aw2) +
            pr->apm2[pr->a2_idx + 1] * aw2) >> 7;
  p = (p + 3 * p2) >> 2;

  int cx3 = (pr->c0 | (pr->msb << 8)) & 0x3ff;
  int i3 = p >> 7, w3 = p & 127;
  pr->a3_idx = cx3 * 33 + i3;
  int p3 = (pr->apm3[pr->a3_idx] * (128 - w3) +
            pr->apm3[pr->a3_idx + 1] * w3) >> 7;
  p = (p + 3 * p3) >> 2;

#ifdef APM4
  int cx4 = (pr->c0 | (pr->mlb << 8)) & 0x1fff;
  int i4 = p >> 7, w4 = p & 127;
  pr->a4_idx = cx4 * 33 + i4;
  int p4 = (pr->apm4[pr->a4_idx] * (128 - w4) +
            pr->apm4[pr->a4_idx + 1] * w4) >> 7;
  p = (p + 3 * p4) >> 2;
#endif

  if (p < 1) p = 1;
  if (p > 4094) p = 4094;
  return p;
}

static void apm_update(uint16_t *t, int idx, int bit) {
  int g = bit << 12;
  int v = t[idx];
  v += (g - v) >> APM_RATE;
  if (v < 0) v = 0;
  if (v > 4095) v = 4095;
  t[idx] = (uint16_t)v;
  v = t[idx + 1];
  v += (g - v) >> APM_RATE;
  if (v < 0) v = 0;
  if (v > 4095) v = 4095;
  t[idx + 1] = (uint16_t)v;
}

void pr_update(Predictor *pr, int bit) {
  int32_t *w = pr->w + (size_t)pr->mix_ctx * NINPUT;
  int err = ((bit << 12) - pr->p1) * MIX_LR;
  for (int i = 0; i < NINPUT; i++)
    w[i] += (int32_t)(((int64_t)pr->st[i] * err) >> 16);

  int32_t *w2 = pr->w2 + (size_t)pr->mix_ctx2 * NINPUT;
  err = ((bit << 12) - pr->p2) * MIX_LR;
  for (int i = 0; i < NINPUT; i++)
    w2[i] += (int32_t)(((int64_t)pr->st[i] * err) >> 16);

  int32_t *wwl = pr->wwl + (size_t)pr->mix_ctxwl * NINPUT;
  err = ((bit << 12) - pr->pwl) * MIX_LR;
  for (int i = 0; i < NINPUT; i++)
    wwl[i] += (int32_t)(((int64_t)pr->st[i] * err) >> 16);

#ifdef LSTM_MIX
  lstm_update(pr->lstm, bit);
  int32_t *wf = pr->wf + (size_t)pr->mix_ctxf * 4;
  err = ((bit << 12) - pr->pf) * MIX_LR;
  for (int i = 0; i < 4; i++)
    wf[i] += (int32_t)(((int64_t)pr->stf4[i] * err) >> 16);
#else
  int32_t *wf = pr->wf + (size_t)pr->mix_ctxf * 4;
  err = ((bit << 12) - pr->pf) * MIX_LR;
  for (int i = 0; i < 4; i++)
    wf[i] += (int32_t)(((int64_t)pr->stf[i] * err) >> 16);
#endif

  for (int i = 0; i < NMODEL; i++) {
    Model *m = &pr->m[i];
#ifdef BH_STATE
    uint32_t sv = m->sm[m->state];
    int p16 = (int)(sv >> 16);
    int cnt = (int)(sv & 0xffff);
    int target = bit ? 65535 : 0;
    p16 += ((target - p16) * rate_sm[cnt]) >> 16;
    if (p16 < 1) p16 = 1;
    if (p16 > 65534) p16 = 65534;
    if (cnt < LIMIT_SM) cnt++;
    m->sm[m->state] = ((uint32_t)p16 << 16) | (uint32_t)cnt;
    int ns = nex_tab[m->state][bit];
    m->t[m->idx] = (uint32_t)ns | ((uint32_t)m->chk << 8);
#else
    uint32_t v = m->v;
    int p16, cnt;
    if (v && (v & 0xff) == m->chk) {
      p16 = (int)(v >> 16);
      cnt = (int)((v >> 8) & 0xff);
    } else {
      p16 = 32768;
      cnt = 0;
    }
    int target = bit ? 65535 : 0;
    p16 += ((target - p16) * rate_tab[cnt]) >> 16;
    if (p16 < 1) p16 = 1;
    if (p16 > 65534) p16 = 65534;
    if (cnt < LIMIT) cnt++;
    m->t[m->idx] =
        ((uint32_t)p16 << 16) | ((uint32_t)cnt << 8) | (uint32_t)m->chk;
#endif
  }

  apm_update(pr->apm1, pr->a1_idx, bit);
  apm_update(pr->apm2, pr->a2_idx, bit);
  apm_update(pr->apm3, pr->a3_idx, bit);
#ifdef APM4
  apm_update(pr->apm4, pr->a4_idx, bit);
#endif

  pr->c0 = (pr->c0 << 1) | bit;
  pr->bitpos++;
  if (pr->bitpos == 8) {
    int byte = pr->c0 - 256;

    if (pr->match_on) {
      if (pr->match_ptr < pr->hist_len &&
          pr->hist[pr->match_ptr] == (uint8_t)byte) {
        pr->match_ptr++;
        if (pr->match_len < MAXMATCH) pr->match_len++;
      } else {
        pr->match_on = 0;
      }
    }

    hist_push(pr, (uint8_t)byte);
    pr->prev_byte = byte;

    if (pr->hist_len >= 2 && pr->hist[pr->hist_len - 1] == pr->hist[pr->hist_len - 2])
      pr->run_len++;
    else
      pr->run_len = 1;

    if (is_word_char(byte)) {
      pr->word_hash = pr->word_hash * 0x9E3779B1u + (uint32_t)(byte | 32);
      pr->word_len_cur++;
    } else {
      if (pr->word_hash) {
        pr->prev2_word = pr->prev_word;
        pr->prev_word = pr->word_hash;
        pr->word_hash = 0;
      }
      pr->word_len_cur = 0;
    }

    if (byte == '<') {
      pr->in_tag = 1;
      pr->tag_hash = 0;
    } else if (pr->in_tag) {
      if (byte == '>')
        pr->in_tag = 0;
      else if (byte != ' ' && byte != '\n' && byte != '/' && byte != '=')
        pr->tag_hash = pr->tag_hash * 0x9E3779B1u + (uint32_t)(byte | 32);
    }

    update_contexts(pr);

    pr->msb = 0;
    if (pr->match_on)
      pr->msb = pr->match_len < 8 ? 1 : (pr->match_len < 16 ? 2 : 3);

    if (pr->hist_len >= MINMATCH) {
      uint32_t h = hash_bytes(pr, MINMATCH) & MATCH_MASK;
      uint32_t cand = pr->mm_tab[h];
      pr->mm_tab[h] = (uint32_t)pr->hist_len;
      if (!pr->match_on && cand > 0 && (size_t)cand < pr->hist_len) {
        int len = 0;
        while (len < MAXMATCH && (size_t)len < cand &&
               pr->hist[cand - 1 - (size_t)len] ==
                   pr->hist[pr->hist_len - 1 - (size_t)len])
          len++;
        if (len >= MINMATCH / 2) {
          pr->match_ptr = cand;
          pr->match_len = len;
          pr->match_on = 1;
          pr->msb = len < 8 ? 1 : (len < 16 ? 2 : 3);
        }
      }
    }

    pr->c0 = 1;
    pr->bitpos = 0;
#ifdef APM4
    pr->mlb = pr->match_on ? (pr->match_len < 31 ? pr->match_len : 31) : 0;
#endif
  }
}
