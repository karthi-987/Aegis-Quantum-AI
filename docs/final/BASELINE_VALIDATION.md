# Classical Baseline Validation Report

Generated: 2026-08-08 22:40:27

## Evaluated Baselines
| Baseline Model | Implementation | Parameters | Accuracy | Macro F1 | Status |
|---|---|---|---|---|---|
| Random Forest (RF-100) | scikit-learn `RandomForestClassifier(n_estimators=100)` | 100 Trees | 1.0000 | 1.0000 | Evaluated |
| Gradient Boosting (GBT) | scikit-learn `GradientBoostingClassifier()` | 100 Trees | 0.9800 | 0.9762 | Evaluated |
| Linear SVM (LinSVC) | scikit-learn `CalibratedClassifierCV(LinearSVC())` | Linear | 1.0000 | 1.0000 | Evaluated |
| Deep MLP (MLP-3L) | scikit-learn `MLPClassifier(hidden_layer_sizes=(128, 64, 32))` | 3-Layer | 0.9700 | 0.9532 | Evaluated |
| K-Nearest Neighbors (KNN-5) | scikit-learn `KNeighborsClassifier(n_neighbors=5)` | k=5 | 1.0000 | 1.0000 | Evaluated |
| Decision Tree (DT) | scikit-learn `DecisionTreeClassifier(max_depth=15)` | Depth 15 | 0.9400 | 0.9238 | Evaluated |
| Logistic Regression (LR) | scikit-learn `LogisticRegression(max_iter=1000)` | Linear | 1.0000 | 1.0000 | Evaluated |
