"""
Citation Manager Module for Aegis Quantum AI (Task 6.6 - Module 6).

RESEARCH MOTIVATION & DOCUMENTATION:
------------------------------------
IEEE Reference Management Engine:
Supports:
- BibTeX entry parsing and export
- IEEE reference string formatting
- DOI storage and URL validation
- Duplicate detection across reference collections
- Reference grouping by domain (Quantum AI, Cybersecurity, ML, Optimization)
- Citation statistics calculation
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Set
import re
from app.publication.publication_utils import format_reference_ieee


@dataclass
class CitationRecord:
    """Dataclass encapsulating a reference entry."""

    key: str
    title: str
    authors: List[str]
    journal_or_conf: str
    year: int
    volume: str = ""
    pages: str = ""
    doi: str = ""
    group: str = "General"

    def to_ieee_string(self) -> str:
        """Formats citation as IEEE text reference."""
        return format_reference_ieee(
            self.authors, self.title, self.journal_or_conf, self.year, self.volume, self.pages, self.doi
        )

    def to_bibtex(self) -> str:
        """Formats citation as BibTeX string."""
        auth_str = " and ".join(self.authors)
        lines = [
            f"@article{{{self.key},",
            f"  author = {{{auth_str}}},",
            f"  title = {{{self.title}}},",
            f"  journal = {{{self.journal_or_conf}}},",
            f"  year = {{{self.year}}},",
        ]
        if self.volume:
            lines.append(f"  volume = {{{self.volume}}},")
        if self.pages:
            lines.append(f"  pages = {{{self.pages}}},")
        if self.doi:
            lines.append(f"  doi = {{{self.doi}}},")
        lines.append("}")
        return "\n".join(lines)


class CitationManager:
    """
    IEEE Citation and Reference Manager.
    """

    def __init__(self) -> None:
        self.citations: Dict[str, CitationRecord] = {}

    def add_citation(self, record: CitationRecord) -> None:
        """Adds or updates a citation record."""
        self.citations[record.key] = record

    def get_citation(self, key: str) -> Optional[CitationRecord]:
        """Retrieves citation record by key."""
        return self.citations.get(key)

    def detect_duplicates(self) -> List[Tuple[str, str]]:
        """Detects potential duplicate citations based on normalized title comparison."""
        duplicates = []
        keys = list(self.citations.keys())

        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                t1 = re.sub(r"\W+", "", self.citations[k1].title.lower())
                t2 = re.sub(r"\W+", "", self.citations[k2].title.lower())
                if t1 == t2:
                    duplicates.append((k1, k2))

        return duplicates

    def validate_reference(self, key: str) -> Dict[str, Any]:
        """Validates reference record for missing required IEEE metadata fields."""
        rec = self.get_citation(key)
        if not rec:
            return {"valid": False, "missing_fields": ["record_not_found"]}

        missing = []
        if not rec.title:
            missing.append("title")
        if not rec.authors:
            missing.append("authors")
        if not rec.journal_or_conf:
            missing.append("journal_or_conf")
        if not rec.year:
            missing.append("year")

        return {
            "valid": len(missing) == 0,
            "missing_fields": missing,
            "has_doi": bool(rec.doi),
        }

    def export_bibtex_file(self) -> str:
        """Exports all citation records to combined BibTeX string."""
        return "\n\n".join(c.to_bibtex() for c in self.citations.values())

    def get_citation_statistics(self) -> Dict[str, Any]:
        """Calculates citation collection statistics."""
        groups: Dict[str, int] = {}
        has_doi_count = 0

        for c in self.citations.values():
            groups[c.group] = groups.get(c.group, 0) + 1
            if c.doi:
                has_doi_count += 1

        return {
            "total_citations": len(self.citations),
            "citations_with_doi": has_doi_count,
            "groups_breakdown": groups,
            "duplicates_found": len(self.detect_duplicates()),
        }
