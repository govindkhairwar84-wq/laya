/* Laya - reversible word-dictionary text filter. */
#include "filter.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MARK 0x01
#define MAXWORD 64
#define HT_BITS 22
#define HT_SIZE ((uint32_t)1 << HT_BITS)

typedef struct {
  char *buf;         /* all words concatenated */
  size_t buf_len, buf_cap;
  uint32_t *offsets; /* start offset of each word */
  uint16_t *lengths;
  uint32_t nwords, cap;
  uint32_t *ht; /* hash table: index+1, 0 = empty */
} WordDict;

static void oom(void) {
  fputs("laya: out of memory\n", stderr);
  exit(1);
}

static void dict_init(WordDict *d) {
  d->buf_cap = 1 << 16;
  d->buf = (char *)malloc(d->buf_cap);
  d->cap = 1 << 12;
  d->offsets = (uint32_t *)malloc(sizeof(uint32_t) * d->cap);
  d->lengths = (uint16_t *)malloc(sizeof(uint16_t) * d->cap);
  d->ht = (uint32_t *)calloc(HT_SIZE, sizeof(uint32_t));
  if (!d->buf || !d->offsets || !d->lengths || !d->ht) oom();
  d->buf_len = 0;
  d->nwords = 0;
}

static void dict_free(WordDict *d) {
  free(d->buf);
  free(d->offsets);
  free(d->lengths);
  free(d->ht);
}

static uint32_t word_hash(const char *s, int len) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < len; i++) h = (h ^ (uint8_t)s[i]) * 16777619u;
  return h;
}

/* Returns index+1, or 0 if not found. */
static uint32_t dict_find(WordDict *d, const char *s, int len) {
  uint32_t h = word_hash(s, len) & (HT_SIZE - 1);
  while (d->ht[h]) {
    uint32_t idx = d->ht[h] - 1;
    if (d->lengths[idx] == len &&
        memcmp(d->buf + d->offsets[idx], s, (size_t)len) == 0)
      return idx + 1;
    h = (h + 1) & (HT_SIZE - 1);
  }
  return 0;
}

static void dict_add(WordDict *d, const char *s, int len) {
  if (d->nwords == d->cap) {
    d->cap *= 2;
    d->offsets = (uint32_t *)realloc(d->offsets, sizeof(uint32_t) * d->cap);
    d->lengths = (uint16_t *)realloc(d->lengths, sizeof(uint16_t) * d->cap);
    if (!d->offsets || !d->lengths) oom();
  }
  if (d->buf_len + (size_t)len > d->buf_cap) {
    while (d->buf_len + (size_t)len > d->buf_cap) d->buf_cap *= 2;
    d->buf = (char *)realloc(d->buf, d->buf_cap);
    if (!d->buf) oom();
  }
  memcpy(d->buf + d->buf_len, s, (size_t)len);
  d->offsets[d->nwords] = (uint32_t)d->buf_len;
  d->lengths[d->nwords] = (uint16_t)len;
  d->buf_len += (size_t)len;

  uint32_t h = word_hash(s, len) & (HT_SIZE - 1);
  while (d->ht[h]) h = (h + 1) & (HT_SIZE - 1);
  d->ht[h] = d->nwords + 1;
  d->nwords++;
}

static int is_letter(int c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static void put_varint(FILE *out, uint32_t v) {
  while (v >= 128) {
    fputc((int)((v & 127) | 128), out);
    v >>= 7;
  }
  fputc((int)v, out);
}

static uint32_t get_varint(FILE *in) {
  uint32_t v = 0;
  int shift = 0;
  int c;
  do {
    c = fgetc(in);
    if (c == EOF) return v;
    v |= (uint32_t)(c & 127) << shift;
    shift += 7;
  } while (c & 128);
  return v;
}

void filter_encode(FILE *in, FILE *out) {
  WordDict d;
  dict_init(&d);
  char w[MAXWORD];
  int wlen = 0, overflow = 0;
  int c;
  while ((c = fgetc(in)) != EOF) {
    if (is_letter(c)) {
      if (overflow) {
        fputc(c, out);
      } else if (wlen < MAXWORD) {
        w[wlen++] = (char)c;
      } else {
        fwrite(w, 1, (size_t)wlen, out);
        wlen = 0;
        overflow = 1;
        fputc(c, out);
      }
    } else {
      if (wlen && !overflow) {
        uint32_t idx = dict_find(&d, w, wlen);
        if (idx) {
          fputc(MARK, out);
          put_varint(out, idx);
        } else {
          fwrite(w, 1, (size_t)wlen, out);
          dict_add(&d, w, wlen);
        }
      }
      wlen = 0;
      overflow = 0;
      if (c == MARK) {
        fputc(MARK, out);
        fputc(0, out);
      } else {
        fputc(c, out);
      }
    }
  }
  if (wlen && !overflow) {
    uint32_t idx = dict_find(&d, w, wlen);
    if (idx) {
      fputc(MARK, out);
      put_varint(out, idx);
    } else {
      fwrite(w, 1, (size_t)wlen, out);
    }
  }
  dict_free(&d);
}

void filter_decode(FILE *in, FILE *out) {
  WordDict d;
  dict_init(&d);
  char w[MAXWORD];
  int wlen = 0, overflow = 0;
  int c;
  while ((c = fgetc(in)) != EOF) {
    if (c == MARK) {
      uint32_t v = get_varint(in);
      if (wlen && !overflow) dict_add(&d, w, wlen);
      wlen = 0;
      overflow = 0;
      if (v == 0) {
        fputc(MARK, out);
      } else {
        uint32_t idx = v - 1;
        fwrite(d.buf + d.offsets[idx], 1, d.lengths[idx], out);
      }
    } else if (is_letter(c)) {
      if (!overflow) {
        if (wlen < MAXWORD) {
          w[wlen++] = (char)c;
        } else {
          overflow = 1;
          wlen = 0;
        }
      }
      fputc(c, out);
    } else {
      if (wlen && !overflow) dict_add(&d, w, wlen);
      wlen = 0;
      overflow = 0;
      fputc(c, out);
    }
  }
  dict_free(&d);
}
