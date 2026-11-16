# LEARNING RATE & OPTIMIZATION ANALYSIS — TASK 9.11

- Fixed initial learning rate of `1e-3` without warmup or gradient clipping tuning is suitable for Base (647K params), but too large for Large (3.6M params), causing probability flattening.
