"""
Visualization Metadata Module for Aegis Quantum AI XAI Framework (Task 7.1).

Defines VisualizationMetadata class for specifying matplotlib/IEEE publication styling,
colormaps, figure sizing, DPI, legend controls, annotations, and theme styling.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple


@dataclass
class VisualizationMetadata:
    """
    Metadata and layout controller for XAI publication-grade visualizations.

    Supports IEEE transaction figure specs (300 DPI, Times/Helvetica fonts, HSL/Curated colormaps).
    """

    title: str = "Feature Importance Explanation"
    xlabel: str = "Feature Name"
    ylabel: str = "Importance Score"
    colormap: str = "viridis"
    theme: str = "publication"  # Options: 'publication', 'dark', 'light', 'ieee'
    dpi: int = 300
    figsize: Tuple[float, float] = (8.0, 6.0)
    export_format: str = "png"  # Options: 'png', 'pdf', 'svg'
    show_legend: bool = True
    legend_loc: str = "best"
    annotations: List[Dict[str, Any]] = field(default_factory=list)
    font_family: str = "sans-serif"
    fontsize: int = 12
    title_fontsize: int = 14
    grid_enabled: bool = True

    def apply_to_axes(self, ax: Any) -> Any:
        """
        Applies title, labels, grid, and font formatting to matplotlib Axes object.

        Parameters
        ----------
        ax : matplotlib.axes.Axes

        Returns
        -------
        matplotlib.axes.Axes
        """
        ax.set_title(self.title, fontsize=self.title_fontsize, fontweight="bold")
        ax.set_xlabel(self.xlabel, fontsize=self.fontsize)
        ax.set_ylabel(self.ylabel, fontsize=self.fontsize)
        if self.grid_enabled:
            ax.grid(True, linestyle="--", alpha=0.5)
        if self.show_legend and ax.get_legend_handles_labels()[0]:
            ax.legend(loc=self.legend_loc, fontsize=self.fontsize - 2)

        for ann in self.annotations:
            text = ann.get("text", "")
            xy = ann.get("xy", (0, 0))
            ax.annotate(text, xy=xy, fontsize=self.fontsize - 2)

        return ax

    def apply_to_figure(self, fig: Any) -> Any:
        """Applies DPI and size settings to matplotlib Figure object."""
        fig.set_dpi(self.dpi)
        fig.set_size_inches(self.figsize[0], self.figsize[1])
        return fig

    def to_dict(self) -> Dict[str, Any]:
        """Converts VisualizationMetadata to dictionary."""
        d = asdict(self)
        d["figsize"] = list(self.figsize)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VisualizationMetadata":
        """Constructs VisualizationMetadata from dictionary."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "figsize" in filtered and isinstance(filtered["figsize"], (list, tuple)):
            filtered["figsize"] = tuple(filtered["figsize"])
        return cls(**filtered)

    @classmethod
    def ieee_preset(cls, title: str = "IEEE Threat Feature Attributions") -> "VisualizationMetadata":
        """Factory method returning IEEE Transactions standard publication styling preset."""
        return cls(
            title=title,
            xlabel="Input Feature",
            ylabel="Normalized Attribution",
            colormap="coolwarm",
            theme="ieee",
            dpi=300,
            figsize=(3.5, 2.5),  # Single column width in inches for IEEE
            export_format="pdf",
            font_family="serif",
            fontsize=10,
            title_fontsize=11,
            grid_enabled=True,
        )
