# Test Set Isolation Audit Report

| Check | Result |
| --- | --- |
| test_used_for_hyperparameter_tuning | False |
| test_used_for_early_stopping | False |
| test_used_for_loss_selection | False |
| test_used_strictly_for_final_evaluation | True |
| local_subsampling_preset_used_for_comparison | True |
| test_isolation_verdict | PASS_WITH_WARNING |
| warning | Task 9.3 baseline comparisons utilized local CPU subsampled presets (1,000 train / 500 test samples) for execution tractability. |