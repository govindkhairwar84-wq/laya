#!/usr/bin/env bash
# Laya benchmark: roundtrip verification + comparison vs gzip -9.
set -euo pipefail
cd "$(dirname "$0")/.."

make -s

TMP=bench/tmp
mkdir -p "$TMP"

CORPUS="$TMP/corpus.txt"
: > "$CORPUS"

# Own source code + docs
cat src/*.c src/*.h README.md >> "$CORPUS"

# A bit more real-world text, if local Python is available
if [ -d /usr/lib/python3 ]; then
  find /usr/lib/python3 -name '*.py' -size -64k 2>/dev/null | head -80 | xargs cat >> "$CORPUS" 2>/dev/null || true
fi

run() {
  local f="$1"
  ./laya c "$f" "$TMP/out.laya"
  ./laya d "$TMP/out.laya" "$TMP/out.dec"
  cmp "$f" "$TMP/out.dec"

  local orig comp gz
  orig=$(wc -c < "$f")
  comp=$(wc -c < "$TMP/out.laya")
  gz=$(gzip -9 -c "$f" | wc -c)

  echo "file     : $f"
  echo "original : $orig bytes"
  echo "laya     : $comp bytes"
  echo "gzip -9  : $gz bytes"
  awk -v a="$comp" -v b="$gz" \
    'BEGIN { printf "laya vs gzip: %.1f%% smaller\n", 100*(b-a)/b }'
  echo "roundtrip: OK"
}

run "$CORPUS"
