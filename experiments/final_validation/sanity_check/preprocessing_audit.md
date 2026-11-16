# Preprocessing Isolation Audit Report

| Preprocessing Item | Specification |
| --- | --- |
| standard_scaler_fit | X_train_raw ONLY |
| validation_transform | scaler.transform(X_val_raw) |
| test_transform | scaler.transform(X_test_raw) |
| label_encoding_fit | X_train_raw categorical columns ONLY |
| preprocessing_isolation_status | PASS |