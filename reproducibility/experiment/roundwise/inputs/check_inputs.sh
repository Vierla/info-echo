#!/usr/bin/env bash
# Report which required inputs are present in this folder, with checksums.
cd "$(dirname "$0")"
echo "== checksummed inputs (EXPECTED.sha256)"
while read -r sum rel; do
  if [ ! -f "$rel" ]; then echo "MISSING   $rel"
  elif [ "$(sha256sum "$rel" | cut -d' ' -f1)" = "$sum" ]; then echo "OK        $rel"
  else echo "MISMATCH  $rel"; fi
done < EXPECTED.sha256
echo "== inputs without a recorded checksum"
for rel in $(cat EXPECTED-NO-CHECKSUM.txt); do [ -f "$rel" ] && echo "PRESENT   $rel" || echo "MISSING   $rel"; done
