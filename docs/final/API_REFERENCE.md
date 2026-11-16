# Aegis Quantum AI — API Reference

## Primary Classes & Interfaces

### 1. `AegisQuantumAI`
*Module:* `app.ai.model.aegis_quantum_ai`

**Description:** Master PyTorch hybrid quantum-classical neural network module.

```python
from app.ai.model.aegis_quantum_ai import AegisQuantumAI
from app.ai.model.model_config import AegisModelConfig

config = AegisModelConfig.from_preset("base")
model = AegisQuantumAI(config)
output_dict = model(x_tensor)
```

**Parameters:**
- `config` (`AegisModelConfig`): Configuration dataclass specifying layer dimensions and quantum parameters.

**Returns (`Dict[str, torch.Tensor]`):**
- `logits`: Classification logits (`B, num_classes`).
- `probabilities`: Softmax probabilities (`B, num_classes`).
- `confidence`: SOC confidence score (`B, 1`).

---

### 2. `AegisTrainer`
*Module:* `app.training.engine.trainer`

**Description:** Master training engine handling optimizer step execution, learning rate scheduling, mixed precision (AMP), gradient clipping, and checkpoint management.

```python
from app.training.engine.trainer import AegisTrainer

trainer = AegisTrainer(model=model, config=training_config, train_loader=train_loader, val_loader=val_loader)
history = trainer.train()
```

---

### 3. `AegisEvaluator`
*Module:* `app.evaluation.evaluator`

**Description:** Automated evaluation framework calculating Accuracy, Macro F1, ROC-AUC, PR-AUC, MCC, Brier Score, and Confusion Matrix.

```python
from app.evaluation.evaluator import AegisEvaluator

evaluator = AegisEvaluator(model=model)
results = evaluator.evaluate(test_loader)
```

---

### 4. `BenchmarkRunner`
*Module:* `app.benchmark.benchmark_runner`

**Description:** IEEE-grade performance profiler measuring forward/backward latency, throughput, and memory consumption.

```python
from app.benchmark.benchmark_runner import BenchmarkRunner

runner = BenchmarkRunner(warmup_iterations=3, timed_iterations=10)
res = runner.run("ForwardPass", lambda: model(x))
```
