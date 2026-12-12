/* Laya - binary arithmetic coder.
 *
 * Classic carry-less range coder (lpaq/paq style):
 *   - x1..x2: current interval
 *   - p = P(bit = 1) in 12 bits
 *   - bit 1 => lower part, bit 0 => upper part
 * When the top byte of the interval is the same on both sides,
 * it is emitted as output.
 */
#include "coder.h"

void enc_init(Encoder *e, FILE *f) {
  e->f = f;
  e->x1 = 0;
  e->x2 = 0xFFFFFFFFu;
}

void enc_encode(Encoder *e, int bit, int p) {
  if (p < 1) p = 1;
  if (p > 4094) p = 4094;
  uint32_t xmid =
      e->x1 + (uint32_t)(((uint64_t)(e->x2 - e->x1) * (uint32_t)p) >> 12);
  if (bit)
    e->x2 = xmid;
  else
    e->x1 = xmid + 1;
  while (((e->x1 ^ e->x2) & 0xFF000000u) == 0) {
    fputc((int)(e->x2 >> 24), e->f);
    e->x1 <<= 8;
    e->x2 = (e->x2 << 8) | 255u;
  }
}

void enc_flush(Encoder *e) {
  /* x1 lies inside the interval, so write out its 4 bytes. */
  for (int i = 0; i < 4; i++) {
    fputc((int)(e->x1 >> 24), e->f);
    e->x1 <<= 8;
  }
}

void dec_init(Decoder *d, FILE *f) {
  d->f = f;
  d->x1 = 0;
  d->x2 = 0xFFFFFFFFu;
  d->x = 0;
  for (int i = 0; i < 4; i++) {
    int c = fgetc(f);
    d->x = (d->x << 8) | (uint32_t)(c == EOF ? 255 : c);
  }
}

int dec_decode(Decoder *d, int p) {
  if (p < 1) p = 1;
  if (p > 4094) p = 4094;
  uint32_t xmid =
      d->x1 + (uint32_t)(((uint64_t)(d->x2 - d->x1) * (uint32_t)p) >> 12);
  int bit = (d->x <= xmid);
  if (bit)
    d->x2 = xmid;
  else
    d->x1 = xmid + 1;
  while (((d->x1 ^ d->x2) & 0xFF000000u) == 0) {
    d->x1 <<= 8;
    d->x2 = (d->x2 << 8) | 255u;
    int c = fgetc(d->f);
    d->x = (d->x << 8) | (uint32_t)(c == EOF ? 255 : c);
  }
  return bit;
}
