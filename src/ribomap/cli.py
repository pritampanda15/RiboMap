"""Command-line interface for RiboMap."""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt

from ribomap.analyzer import RiboMapAnalyzer
from ribomap.atlas import export_atlas_html
from ribomap.html_export import export_interactive_html
from ribomap.renderer import RiboMapRenderer
from ribomap.report import export_csv, export_json
from ribomap.themes import THEMES
from ribomap.viewer3d import export_viewer3d_html


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ribomap",
        description=(
            "RiboMap: Publication-quality 2D interaction and fold-context mapping "
            "for RNA, dsDNA, G-Quadruplex, and hybrid nucleic acid–ligand complexes."
        ),
    )
    parser.add_argument("structure", help="Input PDB or mmCIF structure file (.pdb, .cif, .gz)")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output file path (e.g. 2gdi_map.png, 2gdi_map.svg, 2gdi_map.pdf, or 2gdi_map.html)",
    )
    parser.add_argument(
        "-l",
        "--ligand",
        default=None,
        help="Target ligand residue name or ID (e.g. TPP, BRA, DM2, HT, X:TPP100). Auto-detected if omitted.",
    )
    parser.add_argument(
        "-c",
        "--chain",
        default=None,
        help="Restrict ligand search to a specific chain ID (e.g. X, A, B).",
    )
    parser.add_argument(
        "--smiles",
        default=None,
        help="Optional SMILES string for exact ligand Kekulé bond orders.",
    )
    parser.add_argument(
        "--theme",
        "--color-scheme",
        dest="theme",
        default="default",
        help=(
            f"PandaMap-compatible color scheme ({', '.join(THEMES.keys())}) "
            "or path to a custom PandaMap JSON palette (default: default)."
        ),
    )
    parser.add_argument(
        "--diagrams",
        default="both",
        choices=[
            "modern",
            "pocket",
            "pharmacophore",
            "contour",
            "chord",
            "energy",
            "fold",
            "both",
            "plate",
            "atlas",
            "section",
            "lattice",
            "selectivity",
        ],
        help=(
            "Diagram style to render: modern/pocket, pharmacophore, contour, chord, "
            "energy, fold, both (modern + fold), plate (2x3 all 6 diagrams), "
            "atlas (3-view orthographic pocket atlas), section (tomographic 3D cross-section), "
            "lattice (1A PSP pocket lattice & force-field energy attribution), or "
            "selectivity (full 3D fold + 6-axis selectivity fingerprint + 5'->3' sequence track). Default: both."
        ),
    )
    parser.add_argument(
        "--section-color",
        default="mineral",
        choices=["mineral", "monochrome"],
        help="Surface coloring mode for atlas and tomographic section diagrams (default: mineral).",
    )
    parser.add_argument(
        "--atlas-html",
        dest="atlas_html",
        default=None,
        help="Optional path to export the interactive 3-axis synchronized crosshair Pocket Atlas HTML.",
    )
    parser.add_argument(
        "--viewer-3d",
        dest="viewer_3d",
        default=None,
        help="Optional path to export the offline interactive linked 3D full-structure + 2D selectivity HTML viewer.",
    )
    parser.add_argument(
        "--assembly",
        default="auto",
        choices=["auto", "asu", "bio1"],
        help="Biological assembly expansion mode (default: auto).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output raster DPI for PNG figures (default: 300).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Custom figure title.",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to export structured JSON report.",
    )
    parser.add_argument(
        "--csv",
        dest="csv_out",
        default=None,
        help="Optional path to export interaction table as CSV.",
    )
    parser.add_argument(
        "--html",
        dest="html_out",
        default=None,
        help="Optional path to export standalone interactive HTML viewer.",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        help="Hide bottom legend bar.",
    )
    parser.add_argument(
        "--no-distances",
        action="store_true",
        help="Hide distance labels along interaction vectors.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    analyzer = RiboMapAnalyzer(assembly=args.assembly)
    result = analyzer.analyze(
        path=args.structure,
        ligand_id=args.ligand,
        chain_id=args.chain,
        smiles=args.smiles,
    )

    out_path = pathlib.Path(args.output) if args.output else pathlib.Path(f"{result.pdb_id.lower()}_ribomap.png")

    if out_path.suffix.lower() == ".html":
        if args.diagrams == "atlas":
            export_atlas_html(result=result, output_path=out_path, theme=args.theme)
        else:
            export_interactive_html(
                result=result,
                output_path=out_path,
                theme=args.theme,
                diagrams=args.diagrams,
                title=args.title,
            )
    else:
        renderer = RiboMapRenderer(theme=args.theme)
        fig = renderer.render(
            result=result,
            output_path=out_path,
            diagrams=args.diagrams,
            dpi=args.dpi,
            title=args.title,
            show_legend=not args.no_legend,
            show_distances=not args.no_distances,
            section_color=args.section_color,
        )
        plt.close(fig)

    if args.json_out:
        export_json(result, args.json_out)
    if args.csv_out:
        export_csv(result, args.csv_out)
    if args.atlas_html:
        export_atlas_html(result=result, output_path=args.atlas_html, theme=args.theme)
    if args.viewer_3d:
        export_viewer3d_html(results=result, output_path=args.viewer_3d, theme=args.theme)
    if args.html_out:
        if args.diagrams == "atlas":
            export_atlas_html(result=result, output_path=args.html_out, theme=args.theme)
        else:
            export_interactive_html(
                result=result,
                output_path=args.html_out,
                theme=args.theme,
                diagrams=args.diagrams,
                title=args.title,
            )

    counts = result.summary_counts()
    print(
        f"[RiboMap] {result.pdb_id} ({result.ligand.uid}) | {result.na_type.value} | "
        f"{result.binding_mode.value} | {len(result.pocket_nt_uids)} pocket nt | "
        f"{len(result.interactions)} interactions ({counts}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
