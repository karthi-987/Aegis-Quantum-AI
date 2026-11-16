# Aegis Quantum AI — API Reference

## 1. Hybrid Model (`app.ai.model.hybrid_model`)
- `HybridQuantumClassifier(num_features: int, num_classes: int, num_qubits: int = 4)`

## 2. Training Engine (`app.training.trainer`)
- `HybridTrainer(model, optimizer, criterion, device)`

## 3. Explainability (`app.explainability`)
- `SHAPExplainer(model, background_data)`
- `LIMEExplainer(model, feature_names)`

## 4. Release Manager (`app.release.release_manager`)
- `ReleaseManager(project_root: str).build_full_release()`
