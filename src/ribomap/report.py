"""Structured JSON and CSV interaction report exporters for RiboMap."""

from __future__ import annotations

import csv
import json
import pathlib

from ribomap.models import AnalysisResult


def export_json(result: AnalysisResult, output_path: str | pathlib.Path) -> pathlib.Path:
    """Export the full structured analysis result as formatted JSON."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return out


def export_csv(result: AnalysisResult, output_path: str | pathlib.Path) -> pathlib.Path:
    """Export all detected nucleic acid–ligand interactions as a clean CSV table."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pdb_id",
        "ligand",
        "interaction_type",
        "ligand_atom",
        "nucleotide_uid",
        "nucleotide_label",
        "nucleotide_atom",
        "distance_A",
        "lw_edge",
        "moiety",
        "stacking_face",
        "stacking_height_A",
        "stacking_angle_deg",
        "mediator",
        "notes",
    ]
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for ix in result.interactions:
            nt = result.nucleotides.get(ix.nt_uid)
            writer.writerow(
                {
                    "pdb_id": result.pdb_id,
                    "ligand": result.ligand.uid,
                    "interaction_type": ix.interaction_type.value,
                    "ligand_atom": ix.ligand_atom,
                    "nucleotide_uid": ix.nt_uid,
                    "nucleotide_label": nt.short_label if nt else ix.nt_uid,
                    "nucleotide_atom": ix.nt_atom,
                    "distance_A": f"{ix.distance:.2f}",
                    "lw_edge": ix.lw_edge.value,
                    "moiety": ix.moiety.value,
                    "stacking_face": ix.stacking_face.value,
                    "stacking_height_A": (
                        f"{ix.stacking_height:+.2f}" if ix.stacking_height is not None else ""
                    ),
                    "stacking_angle_deg": (
                        f"{ix.stacking_angle:.1f}" if ix.stacking_angle is not None else ""
                    ),
                    "mediator": ix.mediator_uid or "",
                    "notes": ix.notes,
                }
            )
    return out
