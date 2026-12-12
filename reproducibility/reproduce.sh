#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
sha256sum --check --quiet MANIFEST.sha256
for name in replay routes imprint summary table records; do
    python -B "checks/$name.py"
done
cmp reference/table-lookback.tex recomputed/table-lookback.tex
echo "Table 6 reproduced from the saved checkpoints and cache summary."
cmp reference/delay.tex recomputed/delay.tex
if test -f ../paper/tables/table-lookback.tex; then
    python -B checks/manuscript.py
fi
