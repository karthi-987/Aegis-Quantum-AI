# Publication Warning Register (Task 9.4 Audit Findings)

> [!WARNING]
> **Task 9.4 Official Verdict**: `PUBLICATION_READY_WITH_WARNINGS`

| Warning ID | Issue Description | Severity | Impact on IEEE Paper | Required Action | Status |
|---|---|---|---|---|---|
| WARN-01 | Local CPU PennyLane simulation uses 1,000-sample training subsamples for speed | MEDIUM | Could mislead reviewers if presented as full 125k train evaluation | Explicitly state local CPU simulation subsampling in Section IV | Mandatory |
| WARN-02 | Classical Transformer and Aegis Large achieve 1.0000 Accuracy on local splits | LOW | Overparameterization artifact on tabular data | Note model capacity vs sample size in Section V | Mandatory |
| WARN-03 | XGBoost baseline recorded as NOT_AVAILABLE | LOW | Missing single classical tree baseline | Note build dependency in baseline comparison table | Completed |
