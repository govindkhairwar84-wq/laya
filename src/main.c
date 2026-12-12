/* Laya - context-mixing compressor.
 *
 * Usage:
 *   laya c <input> <output>
 *   laya d <input> <output>
 *
 * File format:
 *   v1: "LAYA" + 1 + size(8B LE)                    + coded stream
 *   v2: "LAYA" + 2 + transformed(8B LE) + orig(8B)  + coded stream
 *       (v2 = with text filter; the decompressor can also read v1)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "coder.h"
#include "filter.h"
#include "predictor.h"

static void die(const char *msg) {
  fprintf(stderr, "laya: %s\n", msg);
  exit(1);
}

static void write_u64(FILE *out, uint64_t v) {
  for (int i = 0; i < 8; i++) fputc((int)((v >> (8 * i)) & 255), out);
}

static uint64_t read_u64(FILE *in) {
  uint64_t v = 0;
  for (int i = 0; i < 8; i++) {
    int c = fgetc(in);
    if (c == EOF) die("truncated header");
    v |= (uint64_t)c << (8 * i);
  }
  return v;
}

static void compress_stream(FILE *in, FILE *out, uint64_t size) {
  Encoder enc;
  enc_init(&enc, out);
  Predictor *pr = pr_new();
  for (uint64_t i = 0; i < size; i++) {
    int ch = fgetc(in);
    if (ch == EOF) die("unexpected end of input");
    for (int b = 7; b >= 0; b--) {
      int bit = (ch >> b) & 1;
      int p = pr_p(pr);
      enc_encode(&enc, bit, p);
      pr_update(pr, bit);
    }
  }
  enc_flush(&enc);
  pr_free(pr);
}

static void decompress_stream(FILE *in, FILE *out, uint64_t size) {
  Decoder dec;
  dec_init(&dec, in);
  Predictor *pr = pr_new();
  for (uint64_t i = 0; i < size; i++) {
    int byte = 0;
    for (int b = 0; b < 8; b++) {
      int p = pr_p(pr);
      int bit = dec_decode(&dec, p);
      pr_update(pr, bit);
      byte = (byte << 1) | bit;
    }
    fputc(byte, out);
  }
  pr_free(pr);
}

static void compress_file(const char *inpath, const char *outpath) {
  FILE *in = fopen(inpath, "rb");
  if (!in) die("cannot open input");
  if (fseek(in, 0, SEEK_END) != 0) die("input not seekable");
  long sz = ftell(in);
  if (sz < 0) die("input error");
  rewind(in);

  FILE *out = fopen(outpath, "wb");
  if (!out) die("cannot open output");

#ifdef TEXT_FILTER
  FILE *tmp = tmpfile();
  if (!tmp) die("cannot create temp file");
  filter_encode(in, tmp);
  fseek(tmp, 0, SEEK_END);
  uint64_t tsz = (uint64_t)ftell(tmp);
  rewind(tmp);

  fwrite("LAYA", 1, 4, out);
  fputc(2, out);
  write_u64(out, tsz);
  write_u64(out, (uint64_t)sz);
  compress_stream(tmp, out, tsz);
  fclose(tmp);
#else
  fwrite("LAYA", 1, 4, out);
  fputc(1, out);
  write_u64(out, (uint64_t)sz);
  compress_stream(in, out, (uint64_t)sz);
#endif

  fclose(in);
  fclose(out);
}

static void decompress_file(const char *inpath, const char *outpath) {
  FILE *in = fopen(inpath, "rb");
  if (!in) die("cannot open input");
  char magic[4];
  if (fread(magic, 1, 4, in) != 4 || memcmp(magic, "LAYA", 4) != 0)
    die("not a laya file");
  int ver = fgetc(in);
  uint64_t tsz, osz;
  if (ver == 1) {
    tsz = read_u64(in);
    osz = tsz;
  } else if (ver == 2) {
    tsz = read_u64(in);
    osz = read_u64(in);
  } else {
    die("unsupported version");
    return;
  }

  FILE *out = fopen(outpath, "wb");
  if (!out) die("cannot open output");

  if (ver == 2) {
    FILE *tmp = tmpfile();
    if (!tmp) die("cannot create temp file");
    decompress_stream(in, tmp, tsz);
    rewind(tmp);
    filter_decode(tmp, out);
    fclose(tmp);
  } else {
    decompress_stream(in, out, tsz);
  }
  (void)osz;

  fclose(in);
  fclose(out);
}

int main(int argc, char **argv) {
  if (argc != 4 ||
      (strcmp(argv[1], "c") != 0 && strcmp(argv[1], "d") != 0)) {
    fprintf(stderr, "usage: laya c|d <input> <output>\n");
    return 1;
  }
  if (argv[1][0] == 'c')
    compress_file(argv[2], argv[3]);
  else
    decompress_file(argv[2], argv[3]);
  return 0;
}
