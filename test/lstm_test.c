/* Laya LSTM unit test.
 *
 * Teaches a simple periodic pattern: the input depends on the phase,
 * target bit = (phase < 3). If the loss falls, the LSTM is learning
 * correctly; if it stays stuck at 1.0 bit, there is a bug.
 *
 * Build: gcc -O2 -Isrc test/lstm_test.c src/lstm.c -lm -o lstm_test
 */
#include <math.h>
#include <stdio.h>

#include "lstm.h"

int main(void) {
  LSTM *l = lstm_new();
  if (!l) return 1;
  double loss = 0;
  int n = 0;
  for (int t = 0; t < 200000; t++) {
    int phase = t % 7;
    int x[8] = {(phase - 3) * 600, 0, 0, 256, 0, 0, 0, 0};
    int bit = phase < 3;
    int p = lstm_predict(l, x, 8);
    double pf = p / 4096.0;
    if (pf < 1e-6) pf = 1e-6;
    if (pf > 1 - 1e-6) pf = 1 - 1e-6;
    loss += bit ? -log2(pf) : -log2(1 - pf);
    lstm_update(l, bit);
    n++;
    if (n == 20000) {
      printf("t=%6d  avg loss %.4f bits\n", t, loss / n);
      loss = 0;
      n = 0;
    }
  }
  lstm_free(l);
  return 0;
}
