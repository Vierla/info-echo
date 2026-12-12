# How individual writes contribute to state distances

[additive.csv](additive.csv) contains eight successive readings for each of four models, six seeds and eleven conditions (the prepared model and ten adaptations at update 1,000). The public order is fixed at 0, 1, 2, 3. The fit uses all pairs of distinct received tables.

For each reading, the fit divides squared state distances by their mean and regresses them on eight indicators of differing bits plus an intercept. The two coefficients for each write sum to its reported weight. The weights describe distance, in units of the mean squared distance. They are not information in bits.

The [historical script](../../experiment/lookback/compose.py) defines this calculation in `work_additive`. Its command line runs a separate kernel analysis. To check the 2,112 archived rows in the replay environment, run the following from the reproducibility directory.

```sh
OPENBLAS_NUM_THREADS=1 python -B - <<'PY'
from experiment.lookback.compose import MODELS, work_additive
import pandas as pd
rows = [row for model in MODELS for seed in range(6)
        for row in work_additive((model, seed))]
actual = pd.DataFrame(rows)
saved = pd.read_csv('results/compose/additive.csv')
keys = ['model', 'seed', 'arm', 'clock']
pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(),
                              saved.set_index(keys).sort_index(),
                              atol=1e-6, rtol=1e-6)
print('Matched', len(actual), 'additive fits.')
PY
```
