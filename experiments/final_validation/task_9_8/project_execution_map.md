# Project Execution & Architecture Mapping

| Module / Role | Implementation File Path |
| --- | --- |
| dataset_loader | app.experiments.dataset_loader.CybersecurityDatasetLoader |
| task92_runner | scripts/run_task9_2_experiment.py |
| task93_runner | scripts/run_task9_3_experiments.py |
| aegis_model_definition | app.ai.model.aegis_quantum_ai.AegisQuantumAI |
| quantum_encoder | app.ai.quantum.quantum_feature_encoder.QuantumFeatureEncoder |
| transformer_encoder | app.ai.transformer.transformer_encoder.TransformerEncoder |
| threat_attention | app.ai.attention.threat_attention_refinement.ThreatFeatureEnhancement |
| hybrid_fusion | app.ai.fusion.residual_hybrid_fusion.ResidualHybridFusion |
| intelligent_classifier | app.ai.classifier.intelligent_classifier.IntelligentClassifier |
| loss_function | app.ai.losses.focal_loss.FocalLoss |
| evaluation_pipeline | app.experiments.evaluator.evaluate_pytorch_model |