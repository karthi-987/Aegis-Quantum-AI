"""
Plotly Chart Utilities Module for Aegis Quantum AI (Task 5.5).

Provides Plotly interactive chart builders for training loss, ROC/PR curves, confusion matrices,
attention heatmaps, and quantum contribution charts.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from app.dashboard.theme import COLOR_PALETTE


def create_loss_chart(train_loss: List[float], val_loss: List[float]) -> go.Figure:
    """Creates training & validation loss line chart."""
    epochs = list(range(1, len(train_loss) + 1))
    fig = go.Figure()

    fig.add_trace(go.Scatter(x=epochs, y=train_loss, mode="lines+markers", name="Train Loss", line=dict(color=COLOR_PALETTE["primary"], width=2.5)))
    fig.add_trace(go.Scatter(x=epochs, y=val_loss, mode="lines+markers", name="Val Loss", line=dict(color=COLOR_PALETTE["danger"], width=2.5, dash="dash")))

    fig.update_layout(
        title="Training & Validation Loss Convergence",
        xaxis_title="Epoch",
        yaxis_title="Loss Value",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def create_metrics_chart(epochs: List[int], train_acc: List[float], val_acc: List[float]) -> go.Figure:
    """Creates training & validation accuracy line chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_acc, mode="lines+markers", name="Train Accuracy", line=dict(color=COLOR_PALETTE["success"], width=2.5)))
    fig.add_trace(go.Scatter(x=epochs, y=val_acc, mode="lines+markers", name="Val Accuracy", line=dict(color=COLOR_PALETTE["warning"], width=2.5, dash="dash")))

    fig.update_layout(
        title="Accuracy Performance Progression",
        xaxis_title="Epoch",
        yaxis_title="Accuracy Score",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_confusion_matrix_chart(cm_matrix: np.ndarray, class_names: Optional[List[str]] = None) -> go.Figure:
    """Creates interactive confusion matrix heatmap."""
    num_classes = cm_matrix.shape[0]
    if class_names is None or len(class_names) != num_classes:
        class_names = [f"Class {i}" for i in range(num_classes)]

    fig = px.imshow(
        cm_matrix,
        x=class_names,
        y=class_names,
        color_continuous_scale="Blues",
        text_auto=True,
        labels=dict(x="Predicted Class", y="True Target Class", color="Sample Count"),
        title="Threat Confusion Matrix Heatmap",
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=40, r=40, t=50, b=40))
    return fig


def create_roc_curve_chart(
    fpr_dict: Dict[str, List[float]],
    tpr_dict: Dict[str, List[float]],
    auc_dict: Dict[str, float],
    class_names: Optional[List[str]] = None,
) -> go.Figure:
    """Creates multi-class Receiver Operating Characteristic (ROC) curves."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random Chance"))

    for c_key, fpr in fpr_dict.items():
        tpr = tpr_dict.get(c_key, [])
        auc = auc_dict.get(c_key, 0.0)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{c_key} (AUC = {auc:.3f})"))

    fig.update_layout(
        title="Multi-Class One-vs-Rest ROC Curves",
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_feature_importance_chart(imp_tuples: List[Tuple[str, float]]) -> go.Figure:
    """Creates top-K feature importance horizontal bar chart."""
    features = [t[0] for t in imp_tuples[::-1]]
    scores = [t[1] for t in imp_tuples[::-1]]

    fig = go.Figure(go.Bar(
        x=scores,
        y=features,
        orientation="h",
        marker=dict(color=scores, colorscale="Viridis"),
    ))

    fig.update_layout(
        title="Top Cyber Threat Feature Indicators",
        xaxis_title="Normalized Importance Score",
        yaxis_title="Feature Identifier",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig


def create_attention_heatmap_chart(attn_matrix: np.ndarray) -> go.Figure:
    """Creates threat attention refinement weight matrix heatmap."""
    fig = px.imshow(
        attn_matrix,
        color_continuous_scale="Viridis",
        labels=dict(x="Key / Context Index", y="Query / Head Index", color="Weight"),
        title="Threat Attention Refinement Weight Heatmap",
    )
    fig.update_layout(template="plotly_dark", margin=dict(l=40, r=40, t=50, b=40))
    return fig


def create_quantum_contribution_chart(contrib_pct: Dict[str, float]) -> go.Figure:
    """Creates Quantum vs Classical hybrid contribution pie chart."""
    labels = list(contrib_pct.keys())
    values = list(contrib_pct.values())

    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4)])
    fig.update_layout(
        title="Hybrid Quantum-Classical Component Attribution (%)",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
    )
    return fig
