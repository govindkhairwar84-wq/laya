/* Laya - context-mixing predictor interface. */
#ifndef LAYA_PREDICTOR_H
#define LAYA_PREDICTOR_H

typedef struct Predictor Predictor;

Predictor *pr_new(void);
void pr_free(Predictor *pr);

/* P(bit = 1) for the next bit, on a 12-bit scale (1..4094). */
int pr_p(Predictor *pr);

/* Update all models with the actual bit (called after coding). */
void pr_update(Predictor *pr, int bit);

#endif /* LAYA_PREDICTOR_H */
