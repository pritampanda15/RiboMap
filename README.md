<div align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/assets/ribomap_logo.png" alt="RiboMap — Nucleic Acid Interaction Mapper" width="540" />

  <p>
    <strong>Publication-quality 2D interaction maps, 3-view orthographic pocket atlases, tomographic 3D cross-sections, 1 Å PSP cavity lattices, and full-3D binding selectivity analysis for RNA, dsDNA, and G-Quadruplex–ligand complexes.</strong>
  </p>

  <p>
    <a href="https://colab.research.google.com/github/pritampanda15/RiboMap/blob/main/notebooks/RiboMap_Colab_Showcase.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
    <a href="https://pypi.org/project/ribomap/"><img src="https://img.shields.io/pypi/v/ribomap?color=00A087&style=flat-square" alt="PyPI" /></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-3C5488?style=flat-square" alt="Python 3.10+" /></a>
    <a href="https://github.com/pritampanda15/RiboMap/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-00A087?style=flat-square" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/engine-Pure%20Python%20(Zero%20DSSR)-E64B35?style=flat-square" alt="Pure Python Zero DSSR" />
    <img src="https://img.shields.io/badge/export-PNG%20%7C%20SVG%20%7C%20PDF%20%7C%20HTML%20%7C%20JSON-424242?style=flat-square" alt="Exports" />
  </p>
</div>

---

**RiboMap** is a pure-Python (`NumPy + Matplotlib`, plus optional `RDKit` for Schrödinger `CoordGen` 2D layouts) nucleic acid–ligand mapping suite with **zero external DSSR, PyMOL, or Blender required**. From any `.pdb` or `.cif` structure, RiboMap automatically detects the nucleic acid architecture (**RNA riboswitch/stem-loop**, **G-Quadruplex**, **B-DNA minor/major groove**, or **B-DNA intercalation**) and generates borderless *Nature* / *Nucleic Acids Research*-grade figures across **11 diagram modes** — including 3-part nucleotide 2D maps, 3-view orthographic pocket atlases, tomographic 3D cross-sections, 1 Å PSP pocket lattices with pairwise force-field $\Delta E$, and full-3D fold binding selectivity profiles.

<div align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/assets/ribomap_showcase.gif" alt="RiboMap — All 37 Publication Diagrams Showcase" width="100%" />
  <br/>
  <sub><em>Live showcase cycling through all 37 borderless RiboMap diagrams across RNA riboswitch (<code>2GDI</code>), telomeric G-quadruplex (<code>3CE5</code>), B-DNA minor groove (<code>264D</code>), and B-DNA intercalation (<code>1D12</code>).</em></sub>
</div>

---

## Complete 6-Diagram Publication Plate (`2GDI` TPP Riboswitch)

One command generates all six borderless diagrams (`a–f`) in a single *Nature*-styled 2×3 plate — vector [PDF](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_plate.pdf) · [SVG](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_plate.svg) · [6-Tab Interactive HTML](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_interactive.html):

<div align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_plate.png" alt="RiboMap 2x3 Publication Plate — PDB 2GDI TPP Riboswitch" width="100%" />
</div>

---

## All 6 Individual Diagram Views (`PDB 2GDI`)

Every panel in the plate can also be exported as a standalone high-resolution figure (`--diagrams modern|pharmacophore|contour|chord|energy|fold|both|plate`):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>1. Modern 2D Pocket Map</strong> (<code>--diagrams modern</code>)<br/>
      <sub>3-part tiles (Base · 2'-OH pentagon · PO<sub>4</sub><sup>−</sup> dot), Leontis–Westhof glyphs, above/below π-sandwich, octahedral Mg<sup>2+</sup> shells</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_modern.png" alt="2GDI Modern 2D Pocket Map" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>2. RNA Pharmacophore Feature Map</strong> (<code>--diagrams pharmacophore</code>)<br/>
      <sub>LigandScout-style π-intercalation spheres, directional HBD/HBA vectors, cationic/anionic &amp; metal feature centers</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_pharmacophore.png" alt="2GDI Pharmacophore Feature Map" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>3. Groove Wall &amp; 3D SASA Contour</strong> (<code>--diagrams contour</code>)<br/>
      <sub>MOE-style buried pocket wall contours paired with 3D Shrake–Rupley solvent-exposure halos per ligand moiety</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_contour.png" alt="2GDI Groove Wall and Solvent Contour" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>4. Circos 5'→3' RNA–Ligand Chord</strong> (<code>--diagrams chord</code>)<br/>
      <sub>Sequence-ordered 5'→3' nucleotides &amp; ions linked via weighted Bézier ribbons to ligand chemical moieties</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_chord.png" alt="2GDI Circos Chord Diagram" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>5. Atomic Energy Attribution (ΔE)</strong> (<code>--diagrams energy</code>)<br/>
      <sub>Per-atom stabilizing (−ΔE) vs desolvation (+ΔE) halos alongside ranked residue &amp; metal decomposition bars</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_energy.png" alt="2GDI Atomic Energy Attribution" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>6. Whole-RNA Fold Context</strong> (<code>--diagrams fold</code>)<br/>
      <sub>Pure-Python stem-loop secondary structure (P1–P6) mapping pocket H-bond, 2'-OH, π-stack, and Mg<sup>2+</sup> sites</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_fold.png" alt="2GDI Whole-RNA Fold Context" width="100%" />
    </td>
  </tr>
</table>

<details>
  <summary><strong>View 183 mm Double-Column Pocket + Fold Pair (<code>--diagrams both</code>)</strong></summary>
  <br/>
  <div align="center">
    <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_both.png" alt="2GDI Pocket and Whole-RNA Fold Context" width="95%" />
  </div>
</details>

---

## Universal Nucleic Acid Modes: G-Quadruplex, B-DNA Minor Groove & Intercalation

RiboMap automatically classifies the nucleic acid architecture and adapts both the 2D pocket geometry and companion fold diagram — exportable together in a single 183 mm *Nature* double-column comparison sheet via `render_dna_g4_sheet()` ([PDF](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/dna_g4_showcase.pdf) · [SVG](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/dna_g4_showcase.svg)):

<div align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/dna_g4_showcase.png" alt="3-Mode DNA and G-Quadruplex Comparison Showcase" width="92%" />
</div>

### Individual DNA & G-Quadruplex Complexes (Pocket + Fold & 6-Panel Plates)

<table>
  <tr>
    <th width="50%">Pocket Contact Map + Fold Context (<code>--diagrams both</code>)</th>
    <th width="50%">Full 6-Diagram Publication Plate (<code>--diagrams plate</code>)</th>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>G-Quadruplex — PDB <code>3CE5</code></strong> (Human telomeric G4 dimer + BRACO-19 + 4× K<sup>+</sup> square-antiprism channel, auto <code>BIOMOLECULE 1</code> · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/3ce5_g4.pdf">PDF</a> · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/3ce5_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_g4.png" alt="3CE5 G-Quadruplex Pocket and Elevation" width="100%" /></td>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_g4_plate.png" alt="3CE5 G-Quadruplex 2x3 Plate" width="100%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>B-DNA Minor Groove — PDB <code>264D</code></strong> (d(CGCAAATTTGCG)<sub>2</sub> + Hoechst 33258 + displaced hydration spine · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/264d_minor_groove.pdf">PDF</a> · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/264d_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_minor_groove.png" alt="264D B-DNA Minor Groove Pocket and Duplex Ladder" width="100%" /></td>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_minor_groove_plate.png" alt="264D B-DNA Minor Groove 2x3 Plate" width="100%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="left">
      <strong>B-DNA Intercalation — PDB <code>1D12</code></strong> (d(CGATCG)<sub>2</sub> + Doxorubicin <code>DM2</code>, auto <code>BIOMOLECULE 1</code>, 6.41 Å unwound cavity · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/1d12_intercalation.pdf">PDF</a> · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/1d12_interactive.html">HTML</a>)
    </td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_intercalation.png" alt="1D12 B-DNA Intercalation Pocket and Rise Ladder" width="100%" /></td>
    <td align="center"><img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_intercalation_plate.png" alt="1D12 B-DNA Intercalation 2x3 Plate" width="100%" /></td>
  </tr>
</table>

---

## 3-View Orthographic Pocket Atlas (`--diagrams atlas`)

CAD-style pure-NumPy/Matplotlib engineering blueprints (zero PyMOL or Blender) pairing a **Bathymetric XY Plan View** (1.5 Å depth terraces on a limestone or obsidian slab with **Base / `2'-OH` / PO<sub>4</sub><sup>−</sup>** mineral tinting) with **1:1 Å-locked YZ Transverse** and **XZ Longitudinal** elevations, quantitative **3D solid-angle pocket telemetry**, and an offline **synchronized 3-axis crosshair HTML companion** (`--atlas-html`):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>RNA Riboswitch — <code>2GDI</code> (Limestone Slab)</strong><br/>
      <sub>81.7% enclosed · 54/46 floor/roof · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_atlas.pdf">PDF</a> · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_atlas.html">3-Axis Crosshair HTML</a></sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_atlas.png" alt="2GDI 3-View Orthographic Pocket Atlas Limestone" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>RNA Riboswitch — <code>2GDI</code> (Obsidian Dark Slab)</strong><br/>
      <sub><code>--diagrams atlas --theme dark</code></sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_atlas_obsidian.png" alt="2GDI 3-View Orthographic Pocket Atlas Obsidian" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>G-Quadruplex — <code>3CE5</code> (BRACO-19 Dimeric Sandwich · 4× K<sup>+</sup> Channel)</strong><br/>
      <sub>79.5% enclosed · 50/50 floor/roof · Stacked G4 dimer &amp; K<sup>+</sup> channels in YZ/XZ · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/3ce5_atlas.html">HTML</a></sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_atlas.png" alt="3CE5 G-Quadruplex 3-View Pocket Atlas" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>B-DNA Minor Groove — <code>264D</code> (Hoechst 33258)</strong><br/>
      <sub>75.3% enclosed · U-shaped minor-groove canyon in YZ · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/264d_atlas.html">HTML</a></sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_atlas.png" alt="264D Minor Groove 3-View Pocket Atlas" width="100%" />
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <strong>B-DNA Intercalation — <code>1D12</code> (Doxorubicin <code>DM2</code> · 6.35 Å Unwound Cavity)</strong><br/>
      <sub>65.3% enclosed · Base-pair ceiling/floor sandwich + daunosamine groove tail · <a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/1d12_atlas.html">HTML</a></sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_atlas.png" alt="1D12 Intercalation 3-View Pocket Atlas" width="60%" />
    </td>
  </tr>
</table>

---

## Tomographic 3D Pocket Cross-Sections (`--diagrams section`)

Slices directly through the PCA pocket plane in under 1 second, combining whole-nucleic-acid orientation (**`a`**), lifted front-lid ceiling contacts (**`b`**), multi-scale ambient-occlusion architectural cross-section with 2 Å contours (**`c`**), and a 1:1 Å-locked longitudinal canyon depth profile (**`d`**) — vector [PDF](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_section.pdf):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>RNA Riboswitch — <code>2GDI</code></strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_section.png" alt="2GDI Tomographic 3D Cross-Section" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>G-Quadruplex — <code>3CE5</code></strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_section.png" alt="3CE5 Tomographic 3D Cross-Section" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>B-DNA Minor Groove — <code>264D</code></strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_section.png" alt="264D Tomographic 3D Cross-Section" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>B-DNA Intercalation — <code>1D12</code></strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_section.png" alt="1D12 Tomographic 3D Cross-Section" width="100%" />
    </td>
  </tr>
</table>

---

## 1 Å Cartesian PSP Pocket Lattice & Force-Field ΔE Attribution (`--diagrams lattice`)

Computes a true **1.0 Å 3D LIGSITE/PSP (7-axis ray-bracketed) cavity lattice** alongside **pairwise 3D force-field ΔE attribution** (`H-bond`, `π/vdW`, `Hydro./Sugar`, `Elec./Ion`, `Steric +`) — exposing exact expandable sub-pocket voids for structure-based drug design ([PDF](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_lattice.pdf)):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>RNA Riboswitch — <code>2GDI</code> (64 occupied / 24 void nodes)</strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_lattice.png" alt="2GDI PSP Pocket Lattice and Force-Field Energy" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>G-Quadruplex — <code>3CE5</code> (130 occupied / 78 void nodes)</strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_lattice.png" alt="3CE5 PSP Pocket Lattice and Force-Field Energy" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>B-DNA Minor Groove — <code>264D</code> (50 occupied / 8 void nodes)</strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_lattice.png" alt="264D PSP Pocket Lattice and Force-Field Energy" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>B-DNA Intercalation — <code>1D12</code> (84 occupied / 3 void nodes)</strong><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_lattice.png" alt="1D12 PSP Pocket Lattice and Force-Field Energy" width="100%" />
    </td>
  </tr>
</table>

---

## Full 3D Nucleic Acid Architecture & Binding Selectivity (`--diagrams selectivity`)

Visualizes the **entire 3D folded RNA riboswitch, G-quadruplex, or DNA duplex** alongside a quantitative **6-axis binding selectivity fingerprint** (`RNA 2'-OH Exclusivity`, `Planar π / G-Tetrad`, `3D Cavity Enclosure`, `Ion & Water Coupling`, `Base-Edge Specificity`, `Helical Unwinding`), a **full-length `5' → 3'` sequence selectivity track**, and an offline **Linked 3D + 2D Interactive HTML Explorer** ([`ribomap_3d_selectivity.html`](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/ribomap_3d_selectivity.html) · [`docs/3d_selectivity_explorer.html`](https://github.com/pritampanda15/RiboMap/blob/main/docs/3d_selectivity_explorer.html)).

### Cross-Architecture Binding Selectivity Matrix (`render_selectivity_matrix`)

All 4 full 3D nucleic acid folds side-by-side above their quantitative selectivity determinant matrix and overlaid orthogonal fold fingerprints — vector [PDF](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/selectivity_matrix.pdf) · [SVG](https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/selectivity_matrix.svg):

<div align="center">
  <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/selectivity_matrix.png" alt="Cross-Architecture Nucleic Acid Binding Selectivity Matrix" width="96%" />
</div>

### Individual Full 3D Fold & Selectivity Profiles (`--diagrams selectivity`)

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Full 80-nt RNA Riboswitch — <code>2GDI</code></strong> (<a href="https://github.com/pritampanda15/RiboMap/blob/main/examples/outputs/2gdi_selectivity.pdf">PDF</a>)<br/>
      <sub>RNA 2'-OH + Dual-Mg<sup>2+</sup> Pyrophosphate Sensor + A43‖HMP‖G42 Sandwich</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_selectivity.png" alt="2GDI Full 3D RNA Architecture and Selectivity" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Full 6-Tetrad G-Quadruplex Dimer — <code>3CE5</code></strong><br/>
      <sub>Dimeric G-Tetrad Sandwich (3+3) + Symmetry-Mate T-A* Cap + 4× Central K<sup>+</sup> Channel</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/3ce5_selectivity.png" alt="3CE5 Full 3D G-Quadruplex Architecture and Selectivity" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Full 12-bp B-DNA Minor Groove — <code>264D</code></strong><br/>
      <sub>Narrow A-Tract Groove Curvature + Base-Floor H-Bonds + Displaced Hydration Spine</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/264d_selectivity.png" alt="264D Full 3D B-DNA Minor Groove and Selectivity" width="100%" />
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Full B-DNA Intercalation Duplex — <code>1D12</code></strong><br/>
      <sub>6.4 Å Unwound Base-Pair Intercalation Slot + Minor-Groove dG2 N3 Anchor</sub><br/><br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/1d12_selectivity.png" alt="1D12 Full 3D B-DNA Intercalation and Selectivity" width="100%" />
    </td>
  </tr>
</table>

---

## All 5 PandaMap-Compatible Color Schemes (+ Custom JSON)

Pass `--color-scheme <name>` (or `--theme <name>`), or supply any PandaMap-format `.json` palette (`colours`, `atom_colours`, `residue_fills`, `ink`, `paper`):

<table>
  <tr>
    <td width="50%" align="center">
      <strong><code>publication</code> / <code>nature</code></strong> (Strict NPG Palette)<br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_publication.png" alt="Publication / Nature Theme" width="100%" />
    </td>
    <td width="50%" align="center">
      <strong><code>default</code></strong> (PandaMap Classic ColorBrewer)<br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_default.png" alt="Default ColorBrewer Theme" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong><code>colorblind</code></strong> (Okabe–Ito CVD-Safe)<br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_colorblind.png" alt="Colorblind Okabe-Ito Theme" width="100%" />
    </td>
    <td width="50%" align="center">
      <strong><code>monochrome</code></strong> (Grayscale Journal Print)<br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_monochrome.png" alt="Monochrome Print Theme" width="100%" />
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <strong><code>dark</code></strong> (Restrained Mineral-Ink Keynote Theme)<br/>
      <img src="https://raw.githubusercontent.com/pritampanda15/RiboMap/main/examples/outputs/2gdi_dark.png" alt="Dark Keynote Theme" width="58%" />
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

### Run Instantly in Google Colab (All 11 Modes + Your Own PDB)

<a href="https://colab.research.google.com/github/pritampanda15/RiboMap/blob/main/notebooks/RiboMap_Colab_Showcase.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a> &nbsp; Launch [`notebooks/RiboMap_Colab_Showcase.ipynb`](https://github.com/pritampanda15/RiboMap/blob/main/notebooks/RiboMap_Colab_Showcase.ipynb) in Google Colab to inspect all pre-rendered RNA, G-Quadruplex, and DNA figures or run RiboMap on any PDB ID / uploaded `.pdb` or `.cif` file with zero local setup.

### Install

```bash
pip install ribomap

# With RDKit for Schrödinger CoordGen 2D ligand layouts (recommended):
pip install "ribomap[all]"
```

Or install from source:

```bash
git clone https://github.com/pritampanda15/RiboMap.git
cd RiboMap
pip install -e ".[all]"
```

### Command-Line Usage

```bash
# 2×3 Borderless Publication Plate (all 6 diagrams in one Nature-styled figure)
ribomap examples/structures/2GDI.pdb -o 2gdi_plate.pdf --color-scheme nature --diagrams plate

# 3-View Orthographic Pocket Atlas + Synchronized 3-Axis Crosshair HTML
ribomap examples/structures/2GDI.pdb -o 2gdi_atlas.png --color-scheme nature --diagrams atlas \
    --atlas-html 2gdi_atlas.html

# Obsidian Dark Slab Pocket Atlas, Tomographic 3D Cross-Section, 1 Å PSP Lattice & Full 3D Selectivity
ribomap examples/structures/2GDI.pdb -o 2gdi_atlas_obsidian.png --theme dark --diagrams atlas
ribomap examples/structures/2GDI.pdb -o 2gdi_section.pdf --color-scheme nature --diagrams section --section-color mineral
ribomap examples/structures/2GDI.pdb -o 2gdi_lattice.pdf --color-scheme nature --diagrams lattice
ribomap examples/structures/2GDI.pdb -o 2gdi_selectivity.pdf --color-scheme nature --diagrams selectivity \
    --viewer-3d 2gdi_3d_selectivity.html

# Individual 2D & Fold diagrams (PNG, SVG, or PDF):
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
ribomap examples/structures/3CE5.pdb -o 3ce5_atlas.png --color-scheme nature --diagrams atlas
ribomap examples/structures/264D.pdb -o 264d_atlas.png --color-scheme nature --diagrams atlas
ribomap examples/structures/1D12.pdb -o 1d12_atlas.png --color-scheme nature --diagrams atlas
```

### Python API

```python
from ribomap import (
    analyze_complex,
    export_atlas_html,
    export_viewer3d_html,
    render_complex,
    render_dna_g4_sheet,
    render_pocket_atlas,
    render_pocket_lattice,
    render_selectivity_figure,
    render_selectivity_matrix,
    render_tomographic_section,
)

result = analyze_complex("examples/structures/2GDI.pdb")
print(result.binding_mode, result.summary_counts())

# Borderless Nature-style 2×3 plate (vector PDF/SVG or 300 DPI PNG)
fig = render_complex(
    result,
    output_path="2gdi_plate.pdf",
    theme="nature",
    diagrams="plate",  # modern|pharmacophore|contour|chord|energy|fold|both|plate|atlas|section|lattice|selectivity
    dpi=300,
)

# 3-View Pocket Atlas, Crosshair HTML, Tomographic Cross-Section, 1 Å PSP Lattice & Full 3D Selectivity
render_pocket_atlas(result, output_path="2gdi_atlas.png", theme="nature")
export_atlas_html(result, output_path="2gdi_atlas.html", theme="nature")
render_tomographic_section(result, output_path="2gdi_section.png", theme="nature")
render_pocket_lattice(result, output_path="2gdi_lattice.png", theme="nature")
render_selectivity_figure(result, output_path="2gdi_selectivity.png", theme="nature")

# Cross-Architecture Binding Selectivity Matrix & Linked 3D+2D Interactive HTML Explorer
all_folds = [
    result,
    analyze_complex("examples/structures/3CE5.pdb"),
    analyze_complex("examples/structures/264D.pdb"),
    analyze_complex("examples/structures/1D12.pdb"),
]
render_selectivity_matrix(all_folds, output_path="selectivity_matrix.pdf", theme="nature")
export_viewer3d_html(all_folds, output_path="ribomap_3d_selectivity.html", theme="nature")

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

Benchmark structures in [`examples/structures/`](https://github.com/pritampanda15/RiboMap/blob/main/examples/structures/) (obtained from the [RCSB Protein Data Bank](https://www.rcsb.org/), CC0 1.0 Public Domain — see [`.licenses/pdb_database_LICENSE.txt`](https://github.com/pritampanda15/RiboMap/blob/main/.licenses/pdb_database_LICENSE.txt)):

1. **`2GDI`** — *E. coli thiM* TPP riboswitch + Thiamine Pyrophosphate + $2\times\text{Mg}^{2+}$ (**RNA Pocket / Riboswitch**)
2. **`3CE5`** — Human telomeric G-quadruplex dimer + BRACO-19 + $4\times\text{K}^{+}$ (**G-Quadruplex**, auto `BIOMOLECULE 1`)
3. **`264D`** — d(CGCAAATTTGCG)₂ + Hoechst 33258 (**B-DNA Minor Groove**)
4. **`1D12`** — d(CGATCG)₂ + Doxorubicin / Adriamycin `DM2` (**B-DNA Intercalation**, auto `BIOMOLECULE 1`)

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

Released under the [MIT License](https://github.com/pritampanda15/RiboMap/blob/main/LICENSE).
