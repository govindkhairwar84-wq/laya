/* Laya filter roundtrip test.
 *
 * Usage: filter_test <input> <encoded> <decoded>
 * Encodes, then decodes; the caller can then compare with cmp.
 */
#include <stdio.h>

#include "filter.h"

int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: filter_test <input> <encoded> <decoded>\n");
    return 1;
  }
  FILE *in = fopen(argv[1], "rb");
  FILE *enc = fopen(argv[2], "wb");
  if (!in || !enc) return 1;
  filter_encode(in, enc);
  fclose(in);
  fclose(enc);

  FILE *e = fopen(argv[2], "rb");
  FILE *out = fopen(argv[3], "wb");
  if (!e || !out) return 1;
  filter_decode(e, out);
  fclose(e);
  fclose(out);
  return 0;
}
