#!/usr/bin/env bash
# Laya test suite: compressor roundtrips + LSTM unit test + filter roundtrip.
set -euo pipefail
cd "$(dirname "$0")/.."

make -s

BASE="${TMPDIR:-/data/local/tmp/opencode}"
[ -d "$BASE" ] || BASE=/tmp
TMP=$(mktemp -d "$BASE/laya_test.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# Sample input: project sources + docs
cat src/*.c src/*.h README.md > "$TMP/in.txt"

echo "== compressor roundtrip =="
./laya c "$TMP/in.txt" "$TMP/in.laya"
./laya d "$TMP/in.laya" "$TMP/in.out"
cmp "$TMP/in.txt" "$TMP/in.out"
echo "OK ($(wc -c < "$TMP/in.txt") -> $(wc -c < "$TMP/in.laya") bytes)"

echo "== empty file =="
: > "$TMP/empty"
./laya c "$TMP/empty" "$TMP/empty.laya"
./laya d "$TMP/empty.laya" "$TMP/empty.out"
cmp "$TMP/empty" "$TMP/empty.out"
echo "OK"

echo "== LSTM unit test =="
gcc -O2 -Isrc test/lstm_test.c src/lstm.c -lm -o "$TMP/lstm_test"
"$TMP/lstm_test" | tail -1

echo "== filter roundtrip =="
gcc -O2 -Isrc test/filter_test.c src/filter.c -o "$TMP/filter_test"
"$TMP/filter_test" "$TMP/in.txt" "$TMP/f.enc" "$TMP/f.dec"
cmp "$TMP/in.txt" "$TMP/f.dec"
echo "OK"

echo "ALL TESTS PASSED"
