"""
Visualization Utilities & Styling Tokens Module for Aegis Quantum AI (Task 6.2 + 7.6).

Defines VisualizationUtils static methods for color palettes, high DPI rendering, figure dimensions, and theme context.
Maintains 100% backward compatibility with Task 6.2 visualization components.
"""

import json
import os
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
import matplotlib
import matplotlib.pyplot as plt
import numpy as np


# Task 6.2 Palette Map Alias
AEGIS_PALETTES = {
    "catppuccin": {
        "primary": "#89b4fa",
        "secondary": "#cba6f7",
        "accent": "#f5e0dc",
        "success": "#a6e3a1",
        "warning": "#f9e2af",
        "danger": "#f38ba8",
        "info": "#74c7ec",
        "bg": "#181825",
        "surface": "#1e1e2e",
        "card": "#313244",
        "text": "#cdd6f4",
        "grid": "#313244",
    },
    "ieee": {
        "primary": "#003366",
        "secondary": "#800000",
        "accent": "#008080",
        "success": "#008000",
        "warning": "#CC6600",
        "danger": "#CC0000",
        "info": "#336699",
        "bg": "#ffffff",
        "surface": "#f5f5f5",
        "card": "#e0e0e0",
        "text": "#000000",
        "grid": "#d0d0d0",
    },
    "vibrant": {
        "primary": "#00e5ff",
        "secondary": "#76ff03",
        "accent": "#ff007f",
        "success": "#00e676",
        "warning": "#ffea00",
        "danger": "#ff1744",
        "info": "#2979ff",
        "bg": "#0a0e17",
        "surface": "#121824",
        "card": "#1e2638",
        "text": "#ffffff",
        "grid": "#2a344a",
    },
}


@dataclass
class VisualizationConfig:
    """Dataclass holding configuration for visualization export and theme options."""
    theme: str = "catppuccin"
    dpi: int = 300
    export_dir: str = "results/vis_results"
    output_formats: List[str] = field(default_factory=lambda: ["png", "pdf", "svg"])
    use_plotly: bool = False
    figure_size: Tuple[float, float] = (5.0, 3.5)

    def get_palette(self) -> Dict[str, str]:
        return AEGIS_PALETTES.get(self.theme, AEGIS_PALETTES["catppuccin"])


def apply_theme(target=None, palette_name: str = "catppuccin", title: str = "", xlabel: str = "", ylabel: str = ""):
    """Task 6.2 + 7.6 Backward-compatible function wrapper for applying theme styling."""
    if target is None or isinstance(target, VisualizationConfig):
        cfg = target or VisualizationConfig()
        palette = AEGIS_PALETTES.get(cfg.theme, AEGIS_PALETTES["catppuccin"])
        plt.rcParams["figure.facecolor"] = palette["bg"]
        plt.rcParams["axes.facecolor"] = palette["surface"]
        plt.rcParams["text.color"] = palette["text"]
        plt.rcParams["axes.labelcolor"] = palette["text"]
        plt.rcParams["xtick.color"] = palette["text"]
        plt.rcParams["ytick.color"] = palette["text"]
        plt.rcParams["grid.color"] = palette["grid"]
        plt.rcParams["figure.dpi"] = cfg.dpi
        return cfg

    # Otherwise target is Axes
    VisualizationUtils.apply_theme(target, palette_name=palette_name, title=title, xlabel=xlabel, ylabel=ylabel)


def export_visualization(fig: plt.Figure, base_name: str, export_dir: str = "results/vis_results", formats: Optional[List[str]] = None, dpi: int = 300) -> Dict[str, str]:
    """Task 6.2 Backward-compatible export function."""
    out_dir = export_dir or "results/vis_results"
    os.makedirs(out_dir, exist_ok=True)
    fmt_list = formats or ["png", "pdf", "svg"]
    res = {}
    for fmt in fmt_list:
        f_clean = fmt.lower().lstrip(".")
        target_path = os.path.join(out_dir, f"{base_name}.{f_clean}")
        try:
            fig.savefig(target_path, dpi=dpi, bbox_inches="tight")
            res[f_clean] = target_path
        except Exception:
            pass
    return res


def safe_json_serialize(data: Any) -> Any:
    """Task 6.2 Backward-compatible JSON serializer function."""
    return VisualizationUtils.safe_json_serialize(data)


class VisualizationUtils:
    """
    Utility Static Methods & Styling Token Registry for Visualization Studio.
    """

    PALETTES = AEGIS_PALETTES

    FIGURE_SIZES = {
        "ieee_single": (3.5, 2.62),
        "ieee_double": (7.16, 4.5),
        "square": (4.5, 4.5),
        "wide": (8.0, 3.5),
        "fullscreen": (12.0, 7.0),
    }

    @staticmethod
    def apply_theme(ax: matplotlib.axes.Axes, palette_name: str = "catppuccin", title: str = "", xlabel: str = "", ylabel: str = "") -> None:
        """Applies Catppuccin or IEEE styling context to Matplotlib Axes."""
        colors = VisualizationUtils.PALETTES.get(palette_name.lower(), VisualizationUtils.PALETTES["catppuccin"])
        ax.set_facecolor(colors["surface"])
        ax.tick_params(colors=colors["text"], labelsize=9)

        for spine in ax.spines.values():
            spine.set_color(colors["grid"])

        if title:
            ax.set_title(title, color=colors["secondary"], fontsize=11, fontweight="bold", pad=10)
        if xlabel:
            ax.set_xlabel(xlabel, color=colors["text"], fontsize=9)
        if ylabel:
            ax.set_ylabel(ylabel, color=colors["text"], fontsize=9)

        ax.grid(True, color=colors["grid"], linestyle="--", alpha=0.5)

    @staticmethod
    def get_figure(palette_name: str = "catppuccin", size_preset: str = "ieee_single", dpi: int = 300) -> Tuple[plt.Figure, matplotlib.axes.Axes]:
        """Creates plt.Figure and Axes configured with high-DPI rendering."""
        figsize = VisualizationUtils.FIGURE_SIZES.get(size_preset.lower(), VisualizationUtils.FIGURE_SIZES["ieee_single"])
        colors = VisualizationUtils.PALETTES.get(palette_name.lower(), VisualizationUtils.PALETTES["catppuccin"])

        fig = plt.figure(figsize=figsize, dpi=dpi, facecolor=colors["bg"])
        ax = fig.add_subplot(111)
        VisualizationUtils.apply_theme(ax, palette_name=palette_name)
        return fig, ax

    @staticmethod
    def safe_json_serialize(data: Any) -> Any:
        """Recursively converts NumPy arrays, Tensors, and scalars to JSON-serializable primitives."""
        if isinstance(data, (np.ndarray, np.generic)):
            return data.tolist()
        elif hasattr(data, "detach"):
            return data.detach().cpu().numpy().tolist()
        elif isinstance(data, dict):
            return {str(k): VisualizationUtils.safe_json_serialize(v) for k, v in data.items()}
        elif isinstance(data, (list, tuple)):
            return [VisualizationUtils.safe_json_serialize(v) for v in data]
        return data
