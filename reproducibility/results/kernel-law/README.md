# Information in answers relative to the last recorded state

[contraction.csv](contraction.csv) contains 800 ratios, one for each model, training arm and saved update. Each ratio divides the mean information in the greedy answers by the mean information in the state at the last blank. Both means pool individual bits and seeds. Small denominators can make the ratio unstable. An attention model can also read its cache.

[The record checks](../../checks/records.py) reconstruct the JS_bits column from [the archived channels](../../data/4.4-controls/all-bit-channels.csv.gz) and compare ranks with the stored estimates from the calibrated tests. The replay uses the archived calibration and does not refit the maps.
