<div align="center">
  <img src="assets/ribomap_logo.png" alt="RiboMap — Nucleic Acid Interaction Mapper" width="540" />

  <p>
    <strong>Publication-quality 2D interaction and fold-context mapping for RNA, dsDNA, G-Quadruplex, and chemically modified nucleic acid–ligand complexes.</strong>
  </p>

  <p>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-3C5488?style=flat-square" alt="Python 3.10+" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-00A087?style=flat-square" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/engine-Pure%20Python%20(Zero%20DSSR)-E64B35?style=flat-square" alt="Pure Python Zero DSSR" />
    <img src="https://img.shields.io/badge/export-PNG%20%7C%20SVG%20%7C%20PDF%20%7C%20HTML%20%7C%20JSON-424242?style=flat-square" alt="Exports" />
  </p>
</div>

---

**RiboMap** is a pure-Python (`NumPy + Matplotlib`, plus optional `RDKit` for Schrödinger `CoordGen` 2D layouts) nucleic acid–ligand mapping suite with **zero external DSSR license required**. From any `.pdb` or `.cif` structure, RiboMap automatically detects the nucleic acid architecture (**RNA riboswitch/stem-loop**, **G-Quadruplex**, **B-DNA minor/major groove**, or **B-DNA intercalation**), solves Leontis–Westhof base edges, above/below $\pi$-stacking sandwiches, metal hydration shells, 3D Shrake–Rupley SASA buriedness, and per-atom $\Delta E$ attribution—exporting borderless *Nature* / *Nucleic Acids Research*-grade vector figures.

<div align="center">
  <img src="assets/ribomap_showcase.gif" alt="RiboMap Diagram Showcase" width="96%" />
</div>

---

## Complete 6-Diagram Publication Plate (`2GDI` TPP Riboswitch)

One command generates all six borderless diagrams (`a–f`) in a single *Nature*-styled 2×3 plate — vector [PDF](examples/outputs/2gdi_plate.pdf) · [SVG](examples/outputs/2gdi_plate.svg) · [6-Tab Interactive HTML](examples/outputs/2gdi_interactive.html):

<div align="center">
  <img src="examples/outputs/2gdi_plate.png" alt="RiboMap 2x3 Publication Plate — PDB 2GDI TPP Riboswitch" width="100%" />
</div>

---

## All 6 Individual Diagram Views (`PDB 2GDI`)

Every panel in the plate can also be exported as a standalone high-resolution figure (`--diagrams modern|pharmacophore|contour|chord|energy|fold|both|plate`):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>1. Modern 2D Pocket Map</strong> (<code>--diagrams modern</code>)<br/>
      <sub>3-part tiles (Base · 2'-OH pentagon · PO<sub>4</sub><sup>−</sup> dot), Leontis–Westhof glyphs, above/below π-sandwich, octahedral Mg<sup>2+</sup> shells</sub><br/><br/>
      <img src="examples/outputs/2gdi_modern.png" alt="2GDI Modern 2D Pocket Map" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>2. RNA Pharmacophore Feature Map</strong> (<code>--diagrams pharmacophore</code>)<br/>
      <sub>LigandScout-style π-intercalation spheres, directional HBD/HBA vectors, cationic/anionic &amp; metal feature centers</sub><br/><br/>
      <img src="examples/outputs/2gdi_pharmacophore.png" alt="2GDI Pharmacophore Feature Map" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>3. Groove Wall &amp; 3D SASA Contour</strong> (<code>--diagrams contour</code>)<br/>
      <sub>MOE-style buried pocket wall contours paired with 3D Shrake–Rupley solvent-exposure halos per ligand moiety</sub><br/><br/>
      <img src="examples/outputs/2gdi_contour.png" alt="2GDI Groove Wall and Solvent Contour" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>4. Circos 5'→3' RNA–Ligand Chord</strong> (<code>--diagrams chord</code>)<br/>
      <sub>Sequence-ordered 5'→3' nucleotides &amp; ions linked via weighted Bézier ribbons to ligand chemical moieties</sub><br/><br/>
      <img src="examples/outputs/2gdi_chord.png" alt="2GDI Circos Chord Diagram" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>5. Atomic Energy Attribution (ΔE)</strong> (<code>--diagrams energy</code>)<br/>
      <sub>Per-atom stabilizing (−ΔE) vs desolvation (+ΔE) halos alongside ranked residue &amp; metal decomposition bars</sub><br/><br/>
      <img src="examples/outputs/2gdi_energy.png" alt="2GDI Atomic Energy Attribution" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>6. Whole-RNA Fold Context</strong> (<code>--diagrams fold</code>)<br/>
      <sub>Pure-Python stem-loop secondary structure (P1–P6) mapping pocket H-bond, 2'-OH, π-stack, and Mg<sup>2+</sup> sites</sub><br/><br/>
      <img src="examples/outputs/2gdi_fold.png" alt="2GDI Whole-RNA Fold Context" width="100%" />
    </td>
  </tr>
</table>

<details>
  <summary><strong>View 183 mm Double-Column Pocket + Fold Pair (<code>--diagrams both</code>)</strong></summary>
  <br/>
  <div align="center">
    <img src="examples/outputs/2gdi_both.png" alt="2GDI Pocket and Whole-RNA Fold Context" width="95%" />
  </div>
</details>

---

## Universal Nucleic Acid Modes: G-Quadruplex, B-DNA Minor Groove & Intercalation

RiboMap automatically classifies the nucleic acid architecture and adapts both the 2D pocket geometry and companion fold diagram — exportable together in a single 183 mm *Nature* double-column comparison sheet via `render_dna_g4_sheet()` ([PDF](examples/outputs/dna_g4_showcase.pdf) · [SVG](examples/outputs/dna_g4_showcase.svg)):

<div align="center">
  <img src="examples/outputs/dna_g4_showcase.png" alt="3-Mode DNA and G-Quadruplex Comparison Showcase" width="92%" />
</div>

### Individual DNA & G-Quadruplex Complexes (Pocket + Fold & 6-Panel Plates)

<table>
  <tr>
    <th width="50%">Pocket Contact Map + Fold Context (<code>--diagrams both</code>)</th>
    <th width="50%">Full 6-Diagram Publication Plate (<code>--diagrams plate</code>)</th>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>G-Quadruplex — PDB <code>3CE5</code></strong> (Human telomeric G4 + BRACO-19 + 2× K<sup>+</sup> square-antiprism channel · <a href="examples/outputs/3ce5_g4.pdf">PDF</a> · <a href="examples/outputs/3ce5_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="examples/outputs/3ce5_g4.png" alt="3CE5 G-Quadruplex Pocket and Elevation" width="100%" /></td>
    <td align="center"><img src="examples/outputs/3ce5_g4_plate.png" alt="3CE5 G-Quadruplex 2x3 Plate" width="100%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>B-DNA Minor Groove — PDB <code>264D</code></strong> (d(CGCAAATTTGCG)<sub>2</sub> + Hoechst 33258 + displaced hydration spine · <a href="examples/outputs/264d_minor_groove.pdf">PDF</a> · <a href="examples/outputs/264d_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="examples/outputs/264d_minor_groove.png" alt="264D B-DNA Minor Groove Pocket and Duplex Ladder" width="100%" /></td>
    <td align="center"><img src="examples/outputs/264d_minor_groove_plate.png" alt="264D B-DNA Minor Groove 2x3 Plate" width="100%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>B-DNA Intercalation — PDB <code>1D12</code></strong> (d(CGATCG)<sub>2</sub> + Doxorubicin <code>DM2</code>, auto <code>BIOMOLECULE 1</code>, 6.41 Å unwound cavity · <a href="examples/outputs/1d12_intercalation.pdf">PDF</a> · <a href="examples/outputs/1d12_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="examples/outputs/1d12_intercalation.png" alt="1D12 B-DNA Intercalation Pocket and Rise Ladder" width="100%" /></td>
    <td align="center"><img src="examples/outputs/1d12_intercalation_plate.png" alt="1D12 B-DNA Intercalation 2x3 Plate" width="100%" /></td>
  </tr>
</table>

---

## All 5 PandaMap-Compatible Color Schemes (+ Custom JSON)

Pass `--color-scheme <name>` (or `--theme <name>`), or supply any PandaMap-format `.json` palette (`colours`, `atom_colours`, `residue_fills`, `ink`, `paper`):

<table>
  <tr>
    <td width="50%" align="center">
      <strong><code>publication</code> / <code>nature</code></strong> (Strict NPG Palette)<br/>
      <img src="examples/outputs/2gdi_publication.png" alt="Publication / Nature Theme" width="100%" />
    </td>
    <td width="50%" align="center">
      <strong><code>default</code></strong> (PandaMap Classic ColorBrewer)<br/>
      <img src="examples/outputs/2gdi_default.png" alt="Default ColorBrewer Theme" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong><code>colorblind</code></strong> (Okabe–Ito CVD-Safe)<br/>
      <img src="examples/outputs/2gdi_colorblind.png" alt="Colorblind Okabe-Ito Theme" width="100%" />
    </td>
    <td width="50%" align="center">
      <strong><code>monochrome</code></strong> (Grayscale Journal Print)<br/>
      <img src="examples/outputs/2gdi_monochrome.png" alt="Monochrome Print Theme" width="100%" />
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <strong><code>dark</code></strong> (Restrained Mineral-Ink Keynote Theme)<br/>
      <img src="examples/outputs/2gdi_dark.png" alt="Dark Keynote Theme" width="58%" />
    </td>
  </tr>
</table>

---

## Native Nucleic Acid Structural Features

| Feature | RNA (`A, U, G, C`) | dsDNA (`DA, DT, DG, DC`) | G-Quadruplex (G4) |
| :--- | :--- | :--- | :--- |
| **3-Part Nucleotide Tile** | Base + active **`2'` ribose pentagon** + **`P` phosphate dot** | Base + muted **`dR` / `O4'`** + `P` + **`CH₃`** thymine C5-methyl badges | Cyclic **G-quartet** ring + `P` loop tiles |
| **Leontis–Westhof Edge Glyphs** | `●` Watson–Crick · `■` Hoogsteen · `▲` Sugar/`2'-OH` · `◆` Phosphate | Geometric 3D edge detection (`O2/N3/O4'` minor vs `N7/O6/C7` major) | Cyclic `cHW` Hoogsteen–WC tetrad edges |
| **$\pi$-Stacking Plane Classifier** | Above-plane (`▲`) vs below-plane (`▼`) sandwiches (`A43 \|\| HMP \|\| G42`) | Base-pair intercalator sandwiches (`dG2/dC5 \|\| DM2 \|\| dG6`) | End-stacking on top G-tetrad (`BRA`) |
| **Metal & Water Networks** | Octahedral $\text{Mg}^{2+}$ / $\text{K}^{+}$ inner-sphere (~2.1 Å) & outer-sphere shells | $\text{Na}^{+}$ / $\text{Mg}^{2+}$ + $\text{Pt}^{2+}$ covalent cross-links + water spine | Central **$\text{K}^+$ / $\text{Na}^+$ square-antiprism** channel ions |
| **Companion Fold Context** | Pure-Python stem-loop secondary structure (`P1–P6`) | Proportional-rise intercalation ladder or unrolled groove duplex | 3D-perspective **3-Tetrad Elevation** + `TTA` loop arc |
| **Modified Oligos** | Automatic `MODRES` / `_pdbx_struct_mod_residue` badges (`2'-OMe`, `2'-F`, `LNA`, `PS`, `5'-PPP`) | Automatic detection for modified DNA bases (`5mC`, `8-oxoG`, `LNA`) | Supported natively |

---

## Quick Start

### Install

```bash
git clone https://github.com/pritampanda15/RiboMap.git
cd RiboMap
pip install -e .

# With RDKit for Schrödinger CoordGen 2D ligand layouts (recommended):
pip install -e ".[all]"
```

### Command-Line Usage

```bash
# 2×3 Borderless Publication Plate (all 6 diagrams in one Nature-styled figure)
ribomap examples/structures/2GDI.pdb -o 2gdi_plate.pdf --color-scheme nature --diagrams plate

# Individual diagrams (PNG, SVG, or PDF):
ribomap examples/structures/2GDI.pdb -o 2gdi_modern.png        --diagrams modern        # 1. Modern 2D Pocket Map
ribomap examples/structures/2GDI.pdb -o 2gdi_pharmacophore.png --diagrams pharmacophore # 2. Pharmacophore Feature Map
ribomap examples/structures/2GDI.pdb -o 2gdi_contour.png       --diagrams contour       # 3. Groove Wall & 3D SASA Contour
ribomap examples/structures/2GDI.pdb -o 2gdi_chord.png         --diagrams chord         # 4. Circos 5'->3' Chord Diagram
ribomap examples/structures/2GDI.pdb -o 2gdi_energy.png        --diagrams energy        # 5. Atomic Energy Attribution (ΔE)
ribomap examples/structures/2GDI.pdb -o 2gdi_fold.png          --diagrams fold          # 6. Whole-Fold Context

# Vector SVG + 6-tab Offline Interactive HTML + JSON/CSV reports
ribomap examples/structures/2GDI.pdb -o 2gdi_plate.svg --color-scheme publication --diagrams plate \
    --html 2gdi_interactive.html --json 2gdi.json --csv 2gdi.csv

# G-Quadruplex (3CE5), B-DNA Minor Groove (264D), B-DNA Intercalation (1D12)
ribomap examples/structures/3CE5.pdb -o 3ce5_g4.png --color-scheme nature --diagrams both
ribomap examples/structures/264D.pdb -o 264d_minor_groove.png --color-scheme nature --diagrams both
ribomap examples/structures/1D12.pdb -o 1d12_intercalation.png --color-scheme nature --diagrams both
```

### Python API

```python
from ribomap import analyze_complex, render_complex, render_dna_g4_sheet

result = analyze_complex("examples/structures/2GDI.pdb")
print(result.binding_mode, result.summary_counts())

# Borderless Nature-style 2×3 plate (vector PDF/SVG or 300 DPI PNG)
fig = render_complex(
    result,
    output_path="2gdi_plate.pdf",
    theme="nature",
    diagrams="plate",  # "modern" | "pharmacophore" | "contour" | "chord" | "energy" | "fold" | "both" | "plate"
    dpi=300,
)

# 3-Mode DNA & G-Quadruplex Nature Double-Column (183 mm) comparison sheet
dna_results = [
    analyze_complex("examples/structures/3CE5.pdb"),
    analyze_complex("examples/structures/264D.pdb"),
    analyze_complex("examples/structures/1D12.pdb"),
]
fig_dna = render_dna_g4_sheet(dna_results, output_path="dna_g4_showcase.pdf", theme="nature")
```

---

## Included Real PDB Benchmarks

Benchmark structures in [`examples/structures/`](examples/structures/) (obtained from the [RCSB Protein Data Bank](https://www.rcsb.org/), CC0 1.0 Public Domain — see [`.licenses/pdb_database_LICENSE.txt`](.licenses/pdb_database_LICENSE.txt)):

1. **`2GDI`** — *E. coli thiM* TPP riboswitch + Thiamine Pyrophosphate + $2\times\text{Mg}^{2+}$ (**RNA Pocket / Riboswitch**)
2. **`3CE5`** — Human telomeric G-quadruplex + BRACO-19 + $2\times\text{K}^{+}$ (**G-Quadruplex**)
3. **`264D`** — d(CGCAAATTTGCG)₂ + Hoechst 33258 (**B-DNA Minor Groove**)
4. **`1D12`** — d(CGATCG)₂ + Doxorubicin / Adriamycin `DM2` (**B-DNA Intercalation**, auto `BIOMOLECULE 1`)

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

Released under the [MIT License](LICENSE).
