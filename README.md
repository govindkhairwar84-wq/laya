# Laya

A **context-mixing compressor**, written entirely from scratch with zero
dependencies (only the C standard library + libm). No zlib, no lzma, no
external code.

## How it works

Compression = prediction. Laya encodes every byte bit by bit:

1. **12 context models** (orders 0-8, word model, 2 sparse models) give a
   probability for each bit. Each hashed slot holds a 16-bit probability,
   an 8-bit count and an 8-bit checksum (which reduces collision damage).
2. **Match model** finds the longest match in the history (up to 255
   bytes) and predicts the next byte.
3. **Neural mixer** combines all predictions in the logistic domain using
   weights (contexts: partial byte, previous byte, match state, word
   length). The weights learn by
   gradient descent on every bit.
4. **3 APM/SSE stages** calibrate the final probability.
5. **Binary arithmetic coder** turns the probability into bits.

The decoder runs exactly the same predictor - integer/fixed-point math
only, so the output is bit-exact on every machine.

## Build

```sh
make
```

## Usage

```sh
./laya c input.txt output.laya
./laya d output.laya restored.txt
```

## Results

### enwik8 (10 MB slice: first 10,000,000 bytes)

| Compressor | Size (bytes) | vs xz |
|---|---|---|
| xz -9 | 2,721,288 | - |
| Laya v0.1 (7 models, 12-bit counters) | 2,414,592 | 11.3% better |
| **Laya v0.2 (12 models, 16-bit counters, HBITS=24)** | **2,307,784** | **15.2% better** |

### enwik8 (full 100,000,000 bytes)

| Compressor | Size (bytes) | vs xz |
|---|---|---|
| xz -9 | 24,865,252 | - |
| Laya v0.2 (12 models, 3 APM) | 21,858,959 | 12.1% better |
| Laya v0.2 + 2-layer mixer + MATCH_BITS 24 | 21,669,372 | 12.85% better |
| **Laya + bit-history states + StateMap** | **21,526,727** | **13.43% better** |
| **Laya + selective memory (HBITS 24/25, 8 models)** | **21,222,959** | **14.65% better** |
| **Laya + HBITS_HI2=26 (order-4..7 models) + MIX_LR=10** | **21,092,591** | **15.17% better** |
| **Laya + word-length mixer bank** | **20,979,668** | **15.63% better** |

Level 1 target reached on the full file: 20,979,668 bytes beats the
21,135,464-byte target (15% better than xz) by 155,796 bytes. Roundtrip
verified.

### Project source corpus (bench/bench.sh)

490,747 bytes -> 78,426 bytes (gzip -9: 97,000).

## Benchmark

```sh
./bench/bench.sh     # project corpus, gzip comparison
./bench/enwik8.sh    # enwik8 10 MB slice, xz comparison
```

## Tests

```sh
make test
```

Compressor roundtrip, empty file, LSTM unit test, and filter roundtrip.

## Design notes

- Memory (enwik8, full): ~1.8 GB of tables (HBITS_HI2=26 on the order-4..7
  models adds 512 MiB over HBITS 24/25; still within the Hutter machine's
  10 GB limit).
- Time: ~2 min per 10 MB (compress or decompress), single core.
- File format: `LAYA` magic + version + original size (8-byte LE) + stream.
- All tunables are compile-time defines: `HBITS`, `LIMIT`, `MIX_LR`,
  `APM_RATE`, `MATCH_COEF`.

## Boss Level roadmap

- [x] Level 1: beat xz -9 by 15% (on the 10 MB slice)
- [x] Level 1: 15% on full enwik8 - achieved 15.63% (20,979,668 vs target
  21,135,464) with HBITS_HI2=26 on the order-4..7 models + MIX_LR=10 +
  word-length mixer bank.
  (Full HBITS_HI=26 on all 8 models would need more RAM than this
  device has; the subset got there first.)
- [x] Level 2: bit-history state machine + StateMap (lpaq-style) - 0.99% on mid slice
- [x] Level 2: selective memory (HBITS_HI) - 8 models with an extra bit: +1.17% / +2 bits: 1.96% / +3 bits: 2.39% (mid slice)
- [ ] Level 2: more contexts, mixers, SSE chains - only if they help
  - [x] 2-layer mixer (-0.46%)
  - [x] MATCH_BITS 24 (-0.06%)
  - [x] Word-length mixer bank (-0.54% on full enwik8; control variant confirmed the feature, not the extra bank)
  - [x] Rejected: run model, word order-2, XML tag, dual-rate counters, APM4,
    word-dictionary text filter (25% smaller raw but 0.34% larger compressed)
- [x] Level 3 prototype: own online LSTM mixer in C, from scratch
  - float version: H=12, 8 inputs, LR=0.02 -> mid-slice 2,348,377 (0.53% better, on the old counter)
  - fixed-point (Q12) version: deterministic, roundtrip OK. Best 2,338,197 vs
    BH_STATE baseline 2,337,445 (0.03% behind); 14-input variant 2,340,077.
    Not a win yet; parked.
- [~] Level 4: speed
  - [x] -O3 (~17%) + cached slot values
  - [x] Rejected: huge pages, loop split (no measurable benefit)
  - [x] Tried -mtune=native / -flto builds: byte-identical output, but no
    clear gain above the test device's timing noise (parked)
  - [ ] SIMD (NEON) - still TODO
- [ ] Level 5: bit-exact determinism on every machine
- [ ] Final Boss: Hutter Prize (enwik9, record 100,424,672 bytes)

## License

Licensed under the Apache License, Version 2.0. See the [LICENSE](LICENSE)
file for the full text.

Copyright 2026 Laya
