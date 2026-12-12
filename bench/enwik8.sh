#!/usr/bin/env bash
# enwik8 benchmark: Laya vs xz -9.
# First time only: download enwik8.zip and create data/enwik8 (see README).
set -euo pipefail
cd "$(dirname "$0")/.."

make -s
DATA=data/enwik8
[ -f "$DATA" ] || { echo "missing $DATA - download enwik8.zip first"; exit 1; }

TMP=bench/tmp
mkdir -p "$TMP"
SLICE="$TMP/enwik8_10m"
head -c 10000000 "$DATA" > "$SLICE"

echo "== 10 MB slice =="
/usr/bin/time -f "laya compress: %e s, max RSS %M KB" ./laya c "$SLICE" "$TMP/slice.laya" 2>&1 || ./laya c "$SLICE" "$TMP/slice.laya"
./laya d "$TMP/slice.laya" "$TMP/slice.out"
cmp "$SLICE" "$TMP/slice.out"
xz -9 -k -c "$SLICE" > "$TMP/slice.xz"

a=$(wc -c < "$TMP/slice.laya")
b=$(wc -c < "$TMP/slice.xz")
echo "laya : $a bytes"
echo "xz -9: $b bytes"
awk -v a="$a" -v b="$b" 'BEGIN { printf "improvement over xz: %.2f%%\n", 100*(b-a)/b }'
