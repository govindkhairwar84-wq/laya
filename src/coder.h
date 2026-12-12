/* Laya - binary arithmetic coder interface.
 * A bit-level range coder: encodes/decodes each bit using the given
 * probability. No external library - everything written from scratch.
 */
#ifndef LAYA_CODER_H
#define LAYA_CODER_H

#include <stdint.h>
#include <stdio.h>

typedef struct {
  FILE *f;
  uint32_t x1, x2;
} Encoder;

typedef struct {
  FILE *f;
  uint32_t x1, x2, x;
} Decoder;

void enc_init(Encoder *e, FILE *f);
void enc_encode(Encoder *e, int bit, int p);
void enc_flush(Encoder *e);

void dec_init(Decoder *d, FILE *f);
int dec_decode(Decoder *d, int p);

#endif /* LAYA_CODER_H */
