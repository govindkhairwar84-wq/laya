/* Laya - reversible word-dictionary text filter.
 *
 * Idea: replace repeated words with short codes. The dictionary is built
 * dynamically on both sides (encoder and decoder), so no extra data
 * needs to be stored.
 *
 * Format:
 *   - Normal bytes are passed through unchanged.
 *   - The 0x01 marker byte is reserved:
 *       0x01 0x00        = literal 0x01 byte
 *       0x01 <leb128 n>  = dictionary word (index n-1), n >= 1
 *   - A word is a maximal run of [A-Za-z]. The first time a word appears
 *     it is emitted literally and added to the dictionary; from the
 *     second occurrence on, it is emitted as a code.
 */
#ifndef LAYA_FILTER_H
#define LAYA_FILTER_H

#include <stdio.h>

void filter_encode(FILE *in, FILE *out);
void filter_decode(FILE *in, FILE *out);

#endif /* LAYA_FILTER_H */
