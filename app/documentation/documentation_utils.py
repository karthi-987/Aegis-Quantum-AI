"""
Documentation Utilities Module for Aegis Quantum AI (Task 6.2 - Module 9).

RESEARCH MOTIVATION & DOCUMENTATION:
-------------------------------------
IEEE & Software Engineering UML Standards:
This module provides metadata tracking, caption building, index persistence,
and formatting utilities for publication-grade UML diagrams conforming to
OMG UML 2.5 and IEEE Software Engineering documentation standards.
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.logging import logger


@dataclass
class UMLMetadata:
    """
    Metadata record for a generated UML diagram.

    Attributes
    ----------
    diagram_id : str
        Unique diagram identifier (e.g. ``'Class_Diagram'``).
    diagram_type : str
        UML diagram type: ``'class'``, ``'sequence'``, ``'activity'``,
        ``'component'``, ``'deployment'``, ``'package'``, ``'state'``.
    title : str
        Human-readable diagram title.
    caption : str
        IEEE-compliant caption text.
    file_paths : Dict[str, str]
        Mapping from format (``'puml'``, ``'mmd'``, ``'svg'``, ``'png'``, ``'pdf'``) → absolute path.
    created_at : str
        UTC ISO timestamp.
    tags : List[str]
        Free-form category tags.
    """

    diagram_id: str
    diagram_type: str
    title: str = ""
    caption: str = ""
    file_paths: Dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diagram_id": self.diagram_id,
            "diagram_type": self.diagram_type,
            "title": self.title,
            "caption": self.caption,
            "file_paths": self.file_paths,
            "created_at": self.created_at,
            "tags": self.tags,
        }


def build_uml_caption(diagram_id: str, title: str, description: str) -> str:
    """
    Builds an IEEE/Software Engineering publication caption for UML diagrams.
    """
    return f"UML Diagram: {title}. {description}"


def ensure_doc_dir(path: str) -> str:
    """Ensures directory exists and returns absolute path."""
    abs_path = os.path.abspath(path)
    os.makedirs(abs_path, exist_ok=True)
    return abs_path


def save_uml_index(
    metadata_list: List[UMLMetadata],
    output_dir: str,
    filename: str = "uml_index.json",
) -> str:
    """
    Persists index of generated UML diagrams to JSON.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.abspath(os.path.join(output_dir, filename))
    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_diagrams": len(metadata_list),
        "diagrams": [m.to_dict() for m in metadata_list],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"[DocumentationUtils] Saved UML index -> '{path}'")
    return path
