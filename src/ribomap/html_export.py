"""Standalone self-contained interactive 6-diagram HTML showcase exporter for RiboMap."""

from __future__ import annotations

import html
import io
import json
import pathlib

import matplotlib.pyplot as plt

from ribomap.models import AnalysisResult
from ribomap.renderer import RiboMapRenderer

DIAGRAM_TABS: list[tuple[str, str]] = [
    ("modern", "1. Modern 2D"),
    ("pharmacophore", "2. Pharmacophore"),
    ("contour", "3. Groove Contour"),
    ("chord", "4. Circos Chord"),
    ("energy", "5. Atomic Energy (ΔE)"),
    ("fold", "6. Whole-Fold Context"),
    ("plate", "⊞ 2×3 Plate"),
]


def _render_svg_str(
    renderer: RiboMapRenderer,
    result: AnalysisResult,
    diagram: str,
    title: str | None = None,
) -> str:
    fig = renderer.render(result=result, diagrams=diagram, title=title)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    raw = buf.getvalue()
    idx = raw.find("<svg")
    return raw[idx:] if idx != -1 else raw


def export_interactive_html(
    result: AnalysisResult,
    output_path: str | pathlib.Path,
    theme: str = "publication",
    diagrams: str = "all",
    title: str | None = None,
) -> pathlib.Path:
    """Export an offline interactive HTML viewer with all 6 diagrams + 2×3 plate + contact table."""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    renderer = RiboMapRenderer(theme=theme)
    tabs_to_build = DIAGRAM_TABS if diagrams in ("all", "both", "plate") else [(diagrams, diagrams.title())]

    svg_map: dict[str, str] = {}
    for key, _ in tabs_to_build:
        svg_map[key] = _render_svg_str(renderer, result, key, title=title)

    data_json = json.dumps(result.to_dict())
    is_dark = renderer.theme.is_dark
    bg = "#14171D" if is_dark else "#FFFFFF"
    bar_bg = "#1C212B" if is_dark else "#FAFAFB"
    border = "#2E3542" if is_dark else "#E2E6EC"
    fg = "#ECEFF4" if is_dark else "#1A1A1A"
    muted = "#8A94A6" if is_dark else "#666C75"
    accent = renderer.theme.stacking_above_color

    page_title = html.escape(title or f"RiboMap · PDB {result.pdb_id} ({result.ligand.resname})")
    default_key = tabs_to_build[0][0]

    tab_buttons = "\n".join(
        f'<button class="tab-btn{" active" if k == default_key else ""}" data-tab="{k}">{html.escape(lbl)}</button>'
        for k, lbl in tabs_to_build
    )
    svg_panels = "\n".join(
        f'<div class="svg-panel{" active" if k == default_key else ""}" id="panel-{k}">{svg_map[k]}</div>'
        for k, _ in tabs_to_build
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 28px; background: {bg}; color: {fg};
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  }}
  .wrap {{ max-width: 1460px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .topbar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
    padding-bottom: 12px; border-bottom: 1px solid {border};
  }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn {{
    padding: 6px 12px; border-radius: 6px; border: 1px solid {border};
    background: {bar_bg}; color: {muted}; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .tab-btn.active {{ background: {accent}; color: #FFFFFF; border-color: {accent}; }}
  .svg-panel {{ display: none; }}
  .svg-panel.active {{ display: block; }}
  .svg-panel svg {{ width: 100%; height: auto; display: block; }}
  .table-wrap {{ padding-top: 14px; border-top: 1px solid {border}; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 10px; }}
  input.search {{
    padding: 6px 11px; border-radius: 6px; border: 1px solid {border};
    background: {bg}; color: {fg}; font-size: 12.5px; min-width: 240px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid {border}; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: {muted}; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="tabs">{tab_buttons}</div>
    <span style="font-size:12px;color:{muted}" id="meta-line"></span>
  </div>
  <div>{svg_panels}</div>
  <div class="table-wrap">
    <div class="toolbar">
      <strong>Detected Interactions</strong>
      <input class="search" id="filter-input" type="text" placeholder="Filter residue, interaction type, LW edge, atom..." />
    </div>
    <table>
      <thead>
        <tr>
          <th>Type</th><th>Ligand Atom</th><th>Nucleotide</th><th>NA Atom</th>
          <th>Distance</th><th>LW Edge</th><th>Moiety</th><th>Notes</th>
        </tr>
      </thead>
      <tbody id="ix-body"></tbody>
    </table>
  </div>
</div>
<script>
const DATA = {data_json};
document.getElementById("meta-line").textContent =
  `PDB ${{DATA.pdb_id}} · ${{DATA.ligand.resname}} · ${{DATA.nucleic_acid_type}} · ${{DATA.binding_mode}} · ${{DATA.interactions.length}} contacts`;
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const t = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === t));
    document.querySelectorAll(".svg-panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + t));
  }});
}});
const ntMap = Object.fromEntries(DATA.pocket_nucleotides.map(n => [n.uid, n.label]));
const tbody = document.getElementById("ix-body");
function renderTable(q) {{
  const query = (q || "").trim().toLowerCase();
  tbody.innerHTML = "";
  for (const ix of DATA.interactions) {{
    const ntLabel = ntMap[ix.nucleotide] || ix.nucleotide;
    const hay = `${{ix.type}} ${{ix.ligand_atom}} ${{ntLabel}} ${{ix.nucleotide_atom}} ${{ix.lw_edge}} ${{ix.moiety}} ${{ix.notes}}`.toLowerCase();
    if (query && !hay.includes(query)) continue;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${{ix.type}}</strong></td>
      <td><code>${{ix.ligand_atom}}</code></td>
      <td><strong>${{ntLabel}}</strong> <small style="opacity:0.6">${{ix.nucleotide}}</small></td>
      <td><code>${{ix.nucleotide_atom}}</code></td>
      <td>${{ix.distance_A.toFixed(2)}} Å</td>
      <td><strong>${{ix.lw_edge}}</strong></td>
      <td>${{ix.moiety}}</td>
      <td style="opacity:0.8">${{ix.notes || ""}}</td>`;
    tbody.appendChild(tr);
  }}
}}
document.getElementById("filter-input").addEventListener("input", e => renderTable(e.target.value));
renderTable("");
</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
