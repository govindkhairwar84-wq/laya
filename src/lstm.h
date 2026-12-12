/* Laya - small online LSTM mixer.
 *
 * A single-layer LSTM that mixes bit predictions non-linearly. After
 * every bit it learns with one-step gradient descent (truncated BPTT).
 * The implementation in lstm.c is 100% fixed-point (Q12), so the
 * output is bit-exact on every machine.
 */
#ifndef LAYA_LSTM_H
#define LAYA_LSTM_H

typedef struct LSTM LSTM;

LSTM *lstm_new(void);
void lstm_free(LSTM *l);

/* Stretch values in x[] (approx. -2047..2047). Returns a 12-bit probability. */
int lstm_predict(LSTM *l, const int *x, int n);

/* Online update with the actual bit. */
void lstm_update(LSTM *l, int bit);

#endif /* LAYA_LSTM_H */
