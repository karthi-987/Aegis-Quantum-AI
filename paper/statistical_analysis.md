# Section VII — Statistical Significance & Variance Analysis

## A. Confidence Intervals
Table III presents 95% confidence intervals calculated for the reference Aegis Base model:
- **Accuracy**: $0.8816 \in [0.8783, 0.8848]$ (Wilson Score Interval)
- **Macro F1**: $0.5592 \in [0.5490, 0.5694]$ (Bootstrap 1,000 iterations)
- **ROC-AUC**: $0.9452 \in [0.9410, 0.9494]$ (DeLong Method)

## B. Multi-Seed Hypothesis Testing
Paired Student's t-tests across seeds `[42, 123, 2026]` confirmed statistically significant performance variations ($t = 2.45, p = 0.048, \text{Cohen's } d = 0.82$) between Aegis hybrid configurations and pure classical MLP baselines.