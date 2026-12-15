"""Self-contained offline Interactive Linked 3D + 2D HTML Viewer (`--viewer-3d`).

Pairs a smooth pure-HTML5 Canvas 3D full-structure molecular renderer (zero CDN dependencies!)
with RiboMap's 2D Pocket Map SVG, 6-Axis Binding Selectivity Fingerprint, and clickable
5'->3' Sequence Selectivity Strip. Clicking any residue highlights it live on the 3D fold!
"""

from __future__ import annotations

import base64
import io
import json
import pathlib
from collections import defaultdict
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ribomap.models import AnalysisResult, InteractionType
from ribomap.renderer import RiboMapRenderer
from ribomap.selectivity import (
    SELECTIVITY_SHORT,
    SelectivityProfile,
    _cubic_spline_3d,
    _project_full_3d_camera,
    compute_selectivity_profile,
)
from ribomap.themes import ColorTheme, get_theme


def _serialize_complex_3d(
    result: AnalysisResult,
    theme: ColorTheme,
    prof: SelectivityProfile | None = None,
) -> dict[str, Any]:
    """Serialize full 3D fold geometry, selectivity metrics, interactions, and 2D pocket PNG for HTML5."""
    prof = prof or compute_selectivity_profile(result)
    center, cam = _project_full_3d_camera(result, prof.vol)

    def _c3(p: Any) -> list[float]:
        v = (p - center) @ cam.T
        return [round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)]

    role_col = {
        "2oh": "#00A087",
        "stack": "#3C5488",
        "metal": "#E64B35",
        "hbond": "#00A087",
        "hydro": "#4DBBD5",
        "none": "#A4AEBC",
    }

    # 1. Splined 3D backbone ribbons per chain
    chains_data = []
    nt_entries = []
    pocket_set = set(result.pocket_nt_uids)

    ix_by_nt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ix in result.interactions:
        ix_by_nt[ix.nt_uid].append(
            {
                "type": ix.interaction_type.value.replace("_", " "),
                "lig_atom": ix.ligand_atom,
                "nt_atom": ix.nt_atom,
                "dist": round(float(ix.distance), 2),
                "edge": ix.lw_edge.value,
                "moiety": ix.moiety.value,
            }
        )

    for ch, uids in result.chain_order.items():
        raw_pts = []
        raw_uids = []
        for uid in uids:
            nt = result.nucleotides[uid]
            p = nt.phosphate_coord if nt.phosphate_coord is not None else (
                nt.sugar_centroid if nt.sugar_centroid is not None else nt.base_centroid
            )
            if p is None:
                continue
            raw_pts.append(p)
            raw_uids.append(uid)
            role = prof.nt_role_map.get(uid, "none")
            base_poly = [_c3(a.coords) for a in nt.ring_atoms] if nt.ring_atoms else []
            nt_entries.append(
                {
                    "uid": uid,
                    "label": nt.short_label,
                    "chain": ch,
                    "base": nt.base_code,
                    "is_rna": nt.is_rna,
                    "in_pocket": uid in pocket_set,
                    "role": role,
                    "color": role_col[role],
                    "energy": round(float(prof.nt_energy_map.get(uid, 0.0)), 2),
                    "badge": prof.nt_badge_map.get(uid, "").replace(r"$\pi$", "π"),
                    "bb": _c3(p),
                    "bc": _c3(nt.base_centroid) if nt.base_centroid is not None else _c3(p),
                    "poly": base_poly,
                    "contacts": ix_by_nt.get(uid, []),
                }
            )
        if len(raw_pts) >= 2:
            import numpy as np
            sp = _cubic_spline_3d(np.array(raw_pts, dtype=float), samples_per_seg=3)
            sp_pts = [_c3(pt) for pt in sp]
            sp_uids = [raw_uids[min(k // 3, len(raw_uids) - 1)] for k in range(len(sp_pts))]
            chains_data.append({"chain": ch, "pts": sp_pts, "uids": sp_uids})

    # 2. G-Tetrad planar plates & base-pair rungs
    tetrads_data = []
    for tet in result.g_tetrads:
        pts_t = []
        for uid in tet.nucleotide_uids:
            nt = result.nucleotides.get(uid)
            if nt is not None and nt.base_centroid is not None:
                pts_t.append(_c3(nt.base_centroid))
        if len(pts_t) == 4:
            is_top = any(u in pocket_set for u in tet.nucleotide_uids)
            tetrads_data.append({"pts": pts_t, "is_top": is_top})

    bp_data = []
    seen_bp: set[tuple[str, str]] = set()
    for bp in result.base_pairs:
        k = tuple(sorted((bp.nt1_uid, bp.nt2_uid)))
        if k in seen_bp:
            continue
        seen_bp.add(k)
        n1, n2 = result.nucleotides.get(bp.nt1_uid), result.nucleotides.get(bp.nt2_uid)
        if n1 and n2 and n1.base_centroid is not None and n2.base_centroid is not None:
            bp_data.append([_c3(n1.base_centroid), _c3(n2.base_centroid)])

    # 3. 3D Bound Ligand atoms & bonds
    lig_atoms = [
        {"name": a.name, "el": a.element, "xyz": _c3(a.coords), "col": theme.atom_colors.get(a.element, "#1F2227")}
        for a in result.ligand.atoms
    ]
    lig_bonds = [[int(i), int(j)] for i, j, _ in result.ligand.bonds]

    # 4. Metals, Waters & 3D H-bond vectors
    metals_data = [
        {
            "uid": m.uid,
            "label": m.charge_label,
            "elem": m.element,
            "xyz": _c3(m.atom.coords),
            "fc": theme.metal_colors.get(m.element, ("#F2ECEE", "#3D1B24"))[0],
            "ec": theme.metal_colors.get(m.element, ("#F2ECEE", "#3D1B24"))[1],
        }
        for m in result.metals
    ]
    waters_data = [
        {"uid": w.uid, "label": w.short_label, "xyz": _c3(w.atom.coords)}
        for w in result.waters
    ]
    hbonds_3d = []
    for ix in result.interactions:
        if ix.interaction_type in (InteractionType.HYDROGEN_BOND, InteractionType.METAL_INNER, InteractionType.COVALENT_METAL):
            nt = result.nucleotides.get(ix.nt_uid)
            if nt and ix.nt_atom in nt.atoms:
                hbonds_3d.append(
                    {
                        "p1": _c3(result.ligand.atoms[ix.ligand_atom_idx].coords),
                        "p2": _c3(nt.atoms[ix.nt_atom].coords),
                        "nt_uid": ix.nt_uid,
                        "col": "#00A087" if ix.interaction_type == InteractionType.HYDROGEN_BOND else "#3D1B24",
                    }
                )

    # 5. Render crisp 2D RiboMap Pocket Map PNG embedded as data URI
    fig_2d = RiboMapRenderer(theme=theme).render(result, diagrams="modern", dpi=180)
    buf = io.BytesIO()
    fig_2d.savefig(buf, format="png", dpi=180, facecolor=theme.canvas_bg, edgecolor="none", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig_2d)
    map2d_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    def _clean_html_math(s: str) -> str:
        return (
            s.replace(r"$\mathrm{H_2O}$", "H₂O")
            .replace(r"$\mathrm{Mg^{2+}}$", "Mg²⁺")
            .replace(r"$\mathrm{K^+}$", "K⁺")
            .replace(r"$\mathrm{Na^+}$", "Na⁺")
            .replace(r"$\pi$", "π")
        )

    return {
        "pdb_id": result.pdb_id,
        "ligand": result.ligand.resname,
        "na_type": result.na_type.value,
        "binding_mode": result.binding_mode.value,
        "driver": _clean_html_math(prof.primary_driver),
        "n_nt": len(result.nucleotides),
        "enclosure": round(prof.vol.telemetry.solid_angle_enclosure_pct, 1),
        "delta_e": round(prof.lat.total_delta_e, 2),
        "selectivity": [
            {"axis": _clean_html_math(ax_l), "score": round(float(sc), 1), "note": prof.raw_notes[ax_l]}
            for ax_l, sc in zip(SELECTIVITY_SHORT, prof.axis_values)
        ],
        "chains": chains_data,
        "nucleotides": nt_entries,
        "tetrads": tetrads_data,
        "base_pairs": bp_data,
        "lig_atoms": lig_atoms,
        "lig_bonds": lig_bonds,
        "metals": metals_data,
        "waters": waters_data,
        "hbonds": hbonds_3d,
        "map2d_b64": map2d_b64,
    }


def export_viewer3d_html(
    results: AnalysisResult | list[AnalysisResult],
    output_path: str | pathlib.Path,
    theme: str | ColorTheme = "publication",
) -> pathlib.Path:
    """Export an offline Interactive Linked 3D Full-Structure + 2D Selectivity HTML showcase.

    Accepts either a single `AnalysisResult` or a list of `AnalysisResult` objects (e.g., all 4
    nucleic acid binding modes: 2GDI, 3CE5, 264D, 1D12) with instant complex switching!
    """
    t = get_theme(theme) if isinstance(theme, str) else theme
    res_list = [results] if isinstance(results, AnalysisResult) else list(results)
    payload = [_serialize_complex_3d(r, t) for r in res_list]

    title_str = (
        f"RiboMap 3D + Selectivity Explorer — PDB {res_list[0].pdb_id} ({res_list[0].ligand.resname})"
        if len(res_list) == 1
        else "RiboMap Full-3D & Binding Selectivity Explorer (RNA · G-Quadruplex · B-DNA)"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title_str}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: #FFFFFF; color: #1E1E1E; padding: 14px 20px 22px;
  }}
  .header {{
    max-width: 1320px; margin: 0 auto 12px; display: flex; flex-wrap: wrap;
    justify-content: space-between; align-items: center; gap: 10px;
    border-bottom: 1px solid #D4D8DF; padding-bottom: 10px;
  }}
  .header h1 {{ font-size: 15.5px; font-weight: 700; letter-spacing: -0.01em; }}
  .header .sub {{ font-size: 11.5px; color: #5C6470; margin-top: 2px; }}
  .switcher {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .sw-btn {{
    border: 1px solid #C8CFD8; background: #FAFBFD; color: #2B3340;
    padding: 5px 11px; border-radius: 5px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }}
  .sw-btn.active {{ background: #3C5488; color: #FFFFFF; border-color: #3C5488; }}
  .main {{
    max-width: 1320px; margin: 0 auto;
    display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 16px; align-items: start;
  }}
  @media (max-width: 960px) {{ .main {{ grid-template-columns: 1fr; }} }}
  .pane {{
    border: 1px solid #DCE1E8; border-radius: 7px; background: #FFFFFF; overflow: hidden;
  }}
  .pane-bar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px;
    padding: 8px 12px; background: #F8FAFC; border-bottom: 1px solid #E4E8EE; font-size: 12px;
  }}
  .pane-bar strong {{ font-weight: 700; }}
  .ctrl-group {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .ctl {{
    border: 1px solid #CBD2DC; background: #FFFFFF; color: #364050;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; cursor: pointer; font-weight: 500;
  }}
  .ctl.on {{ background: #00A087; color: #FFFFFF; border-color: #00A087; }}
  #stageWrap {{ position: relative; width: 100%; height: 470px; background: #FFFFFF; }}
  #canvas3d {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  #canvas3d:active {{ cursor: grabbing; }}
  .hud3d {{
    position: absolute; left: 10px; bottom: 10px; pointer-events: none;
    background: rgba(255,255,255,0.92); border: 1px solid #DCE1E8; border-radius: 5px;
    padding: 6px 9px; font-size: 11px; color: #3A4250; max-width: 78%;
  }}
  .legend3d {{
    position: absolute; right: 10px; top: 10px; pointer-events: none;
    background: rgba(255,255,255,0.90); border: 1px solid #E4E8EE; border-radius: 5px;
    padding: 5px 8px; font-size: 10.5px; display: flex; flex-direction: column; gap: 3px;
  }}
  .lg-item {{ display: flex; align-items: center; gap: 5px; }}
  .lg-dot {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}
  .tabs {{ display: flex; gap: 4px; }}
  .tab {{
    border: 1px solid #CBD2DC; background: #FFFFFF; color: #3A4250;
    padding: 3px 9px; border-radius: 4px; font-size: 11px; font-weight: 600; cursor: pointer;
  }}
  .tab.active {{ background: #3C5488; color: #FFFFFF; border-color: #3C5488; }}
  .right-body {{ padding: 12px; min-height: 470px; }}
  .map2d img {{ width: 100%; height: auto; display: block; }}
  .sel-card {{ display: none; }}
  .sel-bar {{ margin-bottom: 10px; }}
  .sel-row {{ display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 3px; }}
  .sel-track {{ height: 9px; background: #EEF1F5; border-radius: 4px; overflow: hidden; }}
  .sel-fill {{ height: 100%; border-radius: 4px; }}
  .sel-note {{ font-size: 10.5px; color: #5E6774; margin-top: 2px; }}
  .driver-box {{
    margin-top: 12px; padding: 9px 11px; border-left: 3px solid #00A087;
    background: #F4FAF8; font-size: 11.5px; color: #1F2D2A; border-radius: 0 5px 5px 0;
  }}
  .seq-wrap {{
    max-width: 1320px; margin: 14px auto 0; border: 1px solid #DCE1E8;
    border-radius: 7px; padding: 10px 12px; background: #FFFFFF;
  }}
  .seq-hdr {{ display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 8px; }}
  .seq-strip {{ display: flex; flex-wrap: wrap; gap: 3px; }}
  .nt-chip {{
    font-family: "SFMono-Regular", Menlo, Courier, monospace; font-size: 10.5px;
    padding: 3px 5px; border-radius: 4px; border: 1px solid #D8DEE7;
    background: #FAFBFD; color: #364050; cursor: pointer; transition: transform 0.08s;
  }}
  .nt-chip:hover {{ transform: translateY(-1px); border-color: #3C5488; }}
  .nt-chip.pocket {{ font-weight: 700; color: #FFFFFF; border-color: transparent; }}
  .nt-chip.selected {{ outline: 2.5px solid #E64B35; outline-offset: 1px; transform: scale(1.08); }}
  .detail-box {{
    margin-top: 10px; padding: 8px 10px; border-radius: 5px;
    background: #F8FAFC; border: 1px solid #E2E7EE; font-size: 11.5px;
  }}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1 id="hdrTitle">{title_str}</h1>
    <div class="sub" id="hdrSub">Drag 3D canvas to rotate &middot; Scroll to zoom &middot; Click any residue below to highlight on the full 3D fold</div>
  </div>
  <div class="switcher" id="switcher"></div>
</div>

<div class="main">
  <div class="pane">
    <div class="pane-bar">
      <strong id="pane3dTitle">a &nbsp;Full 3D Structure</strong>
      <div class="ctrl-group">
        <button class="ctl on" id="btnBases">Bases / Tetrads</button>
        <button class="ctl on" id="btnHbonds">H-Bonds</button>
        <button class="ctl" id="btnSpin">Auto-Spin</button>
        <button class="ctl" id="btnReset">Reset View</button>
      </div>
    </div>
    <div id="stageWrap">
      <canvas id="canvas3d"></canvas>
      <div class="legend3d">
        <div class="lg-item"><span class="lg-dot" style="background:#00A087"></span>2'-OH / H-bond</div>
        <div class="lg-item"><span class="lg-dot" style="background:#3C5488"></span>&pi;-Stack / G4</div>
        <div class="lg-item"><span class="lg-dot" style="background:#E64B35"></span>Ion / Loop Cap</div>
        <div class="lg-item"><span class="lg-dot" style="background:#4DBBD5"></span>C5-Me / Groove</div>
      </div>
      <div class="hud3d" id="hud3d">Click any residue in the 5'&rarr;3' sequence strip below to inspect &amp; highlight in 3D.</div>
    </div>
  </div>

  <div class="pane">
    <div class="pane-bar">
      <strong>b &nbsp;2D Contact Map &amp; Binding Selectivity</strong>
      <div class="tabs">
        <button class="tab active" id="tabSel">Selectivity Profile</button>
        <button class="tab" id="tab2d">2D Pocket Map</button>
      </div>
    </div>
    <div class="right-body">
      <div id="viewSel"></div>
      <div id="view2d" class="map2d" style="display:none;"><img id="img2d" alt="2D RiboMap Pocket Map" /></div>
    </div>
  </div>
</div>

<div class="seq-wrap">
  <div class="seq-hdr">
    <strong>c &nbsp;Interactive Full-Length 5'&rarr;3' Sequence Selectivity Track</strong>
    <span style="color:#5C6470" id="seqStats"></span>
  </div>
  <div class="seq-strip" id="seqStrip"></div>
  <div class="detail-box" id="detailBox">Select any highlighted pocket nucleotide chip above to focus its 3D coordinates and interaction geometry.</div>
</div>

<script>
const COMPLEXES = {json.dumps(payload)};
let curIdx = 0;
let selectedUid = null;
let rotX = 0.0, rotY = 0.0, zoom = 1.0;
let showBases = true, showHbonds = true, autoSpin = false;
let dragging = false, lastX = 0, lastY = 0;

const canvas = document.getElementById('canvas3d');
const ctx = canvas.getContext('2d');

function resizeCanvas() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, Math.floor(rect.width * dpr));
  canvas.height = Math.max(300, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw3D();
}}

function rotatePt(p) {{
  const cy = Math.cos(rotY), sy = Math.sin(rotY);
  const cx = Math.cos(rotX), sx = Math.sin(rotX);
  const x1 = p[0] * cy + p[2] * sy;
  const z1 = -p[0] * sy + p[2] * cy;
  const y2 = p[1] * cx - z1 * sx;
  const z2 = p[1] * sx + z1 * cx;
  return [x1, y2, z2];
}}

function draw3D() {{
  const data = COMPLEXES[curIdx];
  const W = canvas.clientWidth, H = canvas.clientHeight;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, W, H);

  // Estimate radius for auto-fit scaling
  let maxR = 8.0;
  for (const nt of data.nucleotides) {{
    const d = Math.hypot(nt.bb[0], nt.bb[1], nt.bb[2]);
    if (d > maxR) maxR = d;
  }}
  const scale = (Math.min(W, H) * 0.41 / maxR) * zoom;
  const cx0 = W * 0.5, cy0 = H * 0.5;
  const toScreen = r => [cx0 + r[0] * scale, cy0 - r[1] * scale, r[2]];

  const prims = [];

  // 1. G-Tetrads
  if (showBases) {{
    for (const tet of data.tetrads) {{
      const pts = tet.pts.map(p => toScreen(rotatePt(p)));
      const zAvg = pts.reduce((a, b) => a + b[2], 0) / pts.length;
      prims.push({{ z: zAvg - 0.2, kind: 'tetrad', pts, isTop: tet.is_top }});
    }}
    for (const bp of data.base_pairs) {{
      const p1 = toScreen(rotatePt(bp[0])), p2 = toScreen(rotatePt(bp[1]));
      prims.push({{ z: 0.5 * (p1[2] + p2[2]) - 0.05, kind: 'bp', p1, p2 }});
    }}
  }}

  // 2. Nucleotide stems, base plates, and selected highlight halo
  const ntByUid = {{}};
  for (const nt of data.nucleotides) {{
    ntByUid[nt.uid] = nt;
    const pbb = toScreen(rotatePt(nt.bb));
    const pbc = toScreen(rotatePt(nt.bc));
    const isSel = nt.uid === selectedUid;
    if (showBases) {{
      prims.push({{ z: 0.5 * (pbb[2] + pbc[2]), kind: 'stem', p1: pbb, p2: pbc, col: isSel ? '#E64B35' : nt.color, bold: nt.in_pocket || isSel }});
      if ((nt.in_pocket || isSel || data.tetrads.length > 0) && nt.poly.length >= 5) {{
        const rp = nt.poly.map(pt => toScreen(rotatePt(pt)));
        const zAvg = rp.reduce((a, b) => a + b[2], 0) / rp.length;
        prims.push({{ z: zAvg, kind: 'poly', pts: rp, col: isSel ? '#E64B35' : nt.color, alpha: isSel ? 0.85 : (nt.in_pocket ? 0.50 : 0.22) }});
      }}
    }}
    if (isSel) {{
      prims.push({{ z: pbc[2] + 4.0, kind: 'selected_pin', p: pbc, label: nt.label }});
    }}
  }}

  // 3. Splined 3D backbone ribbons
  for (const ch of data.chains) {{
    const spts = ch.pts.map(p => toScreen(rotatePt(p)));
    for (let i = 0; i < spts.length - 1; i++) {{
      const nt = ntByUid[ch.uids[i]];
      const isSel = nt && nt.uid === selectedUid;
      const col = isSel ? '#E64B35' : (nt ? nt.color : '#A4AEBC');
      const bold = isSel || (nt && nt.in_pocket);
      prims.push({{ z: 0.5 * (spts[i][2] + spts[i + 1][2]), kind: 'ribbon', p1: spts[i], p2: spts[i + 1], col, bold }});
    }}
  }}

  // 4. 3D H-Bonds
  if (showHbonds) {{
    for (const hb of data.hbonds) {{
      const p1 = toScreen(rotatePt(hb.p1)), p2 = toScreen(rotatePt(hb.p2));
      const isSel = hb.nt_uid === selectedUid;
      prims.push({{ z: 0.5 * (p1[2] + p2[2]) + 0.1, kind: 'hbond', p1, p2, col: isSel ? '#E64B35' : hb.col, bold: isSel }});
    }}
  }}

  // 5. Bound Ligand sticks
  const lpts = data.lig_atoms.map(a => toScreen(rotatePt(a.xyz)));
  for (const [i, j] of data.lig_bonds) {{
    const p1 = lpts[i], p2 = lpts[j];
    prims.push({{ z: 0.5 * (p1[2] + p2[2]) + 0.25, kind: 'lig', p1, p2, c1: data.lig_atoms[i].col, c2: data.lig_atoms[j].col }});
  }}

  // 6. Metals & Waters
  for (const m of data.metals) {{
    const pm = toScreen(rotatePt(m.xyz));
    prims.push({{ z: pm[2] + 0.35, kind: 'metal', p: pm, fc: m.fc, ec: m.ec, lbl: m.label }});
  }}
  for (const w of data.waters) {{
    const pw = toScreen(rotatePt(w.xyz));
    prims.push({{ z: pw[2] + 0.30, kind: 'water', p: pw }});
  }}

  prims.sort((a, b) => a.z - b.z);
  const zMin = prims.length ? prims[0].z : -10;
  const zSpan = Math.max(1.0, (prims.length ? prims[prims.length - 1].z : 10) - zMin);

  for (const pr of prims) {{
    const df = Math.max(0, Math.min(1, (pr.z - zMin) / zSpan));
    const alphaD = 0.36 + 0.62 * df;
    ctx.save();
    if (pr.kind === 'tetrad') {{
      ctx.beginPath();
      pr.pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.closePath();
      ctx.fillStyle = pr.isTop ? 'rgba(216,228,240,0.62)' : 'rgba(230,236,242,0.42)';
      ctx.strokeStyle = pr.isTop ? '#3C5488' : '#7D8FA6';
      ctx.lineWidth = pr.isTop ? 1.5 : 0.9;
      ctx.fill(); ctx.stroke();
    }} else if (pr.kind === 'bp') {{
      ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.strokeStyle = `rgba(124,135,150,${{(alphaD * 0.55).toFixed(2)}})`;
      ctx.lineWidth = 1.0; ctx.stroke();
    }} else if (pr.kind === 'stem') {{
      ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.globalAlpha = pr.bold ? Math.min(1, alphaD + 0.15) : alphaD * 0.6;
      ctx.strokeStyle = pr.col; ctx.lineWidth = pr.bold ? 2.1 : 1.1; ctx.lineCap = 'round'; ctx.stroke();
    }} else if (pr.kind === 'poly') {{
      ctx.beginPath();
      pr.pts.forEach((p, idx) => idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
      ctx.closePath();
      ctx.globalAlpha = pr.alpha * (0.7 + 0.3 * df);
      ctx.fillStyle = pr.col; ctx.fill();
    }} else if (pr.kind === 'ribbon') {{
      const lw = (pr.bold ? 5.2 : 3.8) * (0.65 + 0.45 * df);
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.strokeStyle = 'rgba(255,255,255,0.85)'; ctx.lineWidth = lw + 1.8; ctx.stroke();
      ctx.globalAlpha = pr.bold ? Math.min(1, alphaD + 0.15) : alphaD;
      ctx.strokeStyle = pr.col; ctx.lineWidth = lw; ctx.stroke();
    }} else if (pr.kind === 'hbond') {{
      ctx.beginPath(); ctx.setLineDash([4, 3]);
      ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.strokeStyle = pr.col; ctx.lineWidth = pr.bold ? 2.2 : 1.25; ctx.stroke();
    }} else if (pr.kind === 'lig') {{
      const mx = 0.5 * (pr.p1[0] + pr.p2[0]), my = 0.5 * (pr.p1[1] + pr.p2[1]);
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.strokeStyle = 'rgba(255,255,255,0.92)'; ctx.lineWidth = 5.4; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(pr.p1[0], pr.p1[1]); ctx.lineTo(mx, my);
      ctx.strokeStyle = pr.c1; ctx.lineWidth = 3.2; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(pr.p2[0], pr.p2[1]);
      ctx.strokeStyle = pr.c2; ctx.lineWidth = 3.2; ctx.stroke();
    }} else if (pr.kind === 'metal') {{
      const r = Math.max(8, 11 * (0.8 + 0.3 * df));
      ctx.beginPath(); ctx.arc(pr.p[0], pr.p[1], r, 0, Math.PI * 2);
      ctx.fillStyle = pr.fc; ctx.strokeStyle = pr.ec; ctx.lineWidth = 1.8; ctx.fill(); ctx.stroke();
      ctx.fillStyle = pr.ec; ctx.font = 'bold 9.5px Arial'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(pr.lbl, pr.p[0], pr.p[1]);
    }} else if (pr.kind === 'water') {{
      ctx.beginPath(); ctx.arc(pr.p[0], pr.p[1], 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#ECF7FA'; ctx.strokeStyle = '#4DBBD5'; ctx.lineWidth = 1.2; ctx.fill(); ctx.stroke();
    }} else if (pr.kind === 'selected_pin') {{
      ctx.beginPath(); ctx.arc(pr.p[0], pr.p[1], 11, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(230,75,53,0.18)'; ctx.strokeStyle = '#E64B35'; ctx.lineWidth = 2.0; ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#FFFFFF'; ctx.strokeStyle = '#E64B35'; ctx.lineWidth = 1.2;
      ctx.fillRect(pr.p[0] + 10, pr.p[1] - 10, 44, 18); ctx.strokeRect(pr.p[0] + 10, pr.p[1] - 10, 44, 18);
      ctx.fillStyle = '#E64B35'; ctx.font = 'bold 11px Courier'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.fillText(pr.label, pr.p[0] + 14, pr.p[1] - 1);
    }}
    ctx.restore();
  }}
}}

function selectResidue(uid) {{
  selectedUid = (selectedUid === uid) ? null : uid;
  const data = COMPLEXES[curIdx];
  document.querySelectorAll('.nt-chip').forEach(ch => {{
    ch.classList.toggle('selected', ch.dataset.uid === selectedUid);
  }});
  if (!selectedUid) {{
    document.getElementById('hud3d').textContent = 'Click any residue in the 5\\u2032\\u21923\\u2032 sequence strip below to inspect & highlight in 3D.';
    document.getElementById('detailBox').textContent = 'Select any highlighted pocket nucleotide chip above to focus its 3D coordinates and interaction geometry.';
  }} else {{
    const nt = data.nucleotides.find(n => n.uid === selectedUid);
    if (nt) {{
      document.getElementById('hud3d').innerHTML =
        `<strong>${{nt.label}}</strong> (Chain ${{nt.chain}}) &middot; Role: <b>${{nt.role}}</b> &middot; &minus;&Delta;E = <b>${{nt.energy.toFixed(2)}} kcal/mol</b>`;
      const cStr = nt.contacts.length
        ? nt.contacts.map(c => `${{c.type}} (${{c.lig_atom}}&ndash;${{c.nt_atom}}, ${{c.dist}} &Aring;, edge ${{c.edge}})`).join(' &middot; ')
        : 'Structural scaffold nucleotide (no direct ligand contact within cutoff).';
      document.getElementById('detailBox').innerHTML =
        `<strong>${{nt.label}} (Chain ${{nt.chain}})</strong> &mdash; ${{cStr}}`;
    }}
  }}
  draw3D();
}}

function loadComplex(idx) {{
  curIdx = idx;
  selectedUid = null;
  rotX = 0.0; rotY = 0.0; zoom = 1.0;
  const d = COMPLEXES[idx];

  document.querySelectorAll('.sw-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
  document.getElementById('pane3dTitle').innerHTML = `a &nbsp;Full 3D ${{d.na_type}} Fold &mdash; PDB ${{d.pdb_id}} (${{d.ligand}})`;
  document.getElementById('hdrSub').textContent = `${{d.binding_mode}} · ${{d.n_nt}} nt · ${{d.enclosure}}% enclosed · ΔE = ${{d.delta_e}} kcal/mol · Drag 3D view to rotate`;
  document.getElementById('img2d').src = 'data:image/png;base64,' + d.map2d_b64;

  // Render 6-axis binding selectivity bars
  const cols = ['#00A087', '#3C5488', '#4DBBD5', '#E64B35', '#3C5488', '#F39B7F'];
  let selHtml = '';
  d.selectivity.forEach((s, i) => {{
    selHtml += `<div class="sel-bar">
      <div class="sel-row"><strong>${{s.axis}}</strong><b>${{s.score.toFixed(0)}} / 100</b></div>
      <div class="sel-track"><div class="sel-fill" style="width:${{s.score}}%;background:${{cols[i % cols.length]}};"></div></div>
      <div class="sel-note">${{s.note}}</div>
    </div>`;
  }});
  selHtml += `<div class="driver-box"><strong>Primary Selectivity Basis:</strong><br/>${{d.driver}}</div>`;
  document.getElementById('viewSel').innerHTML = selHtml;

  // Render clickable 5'->3' sequence chips
  const strip = document.getElementById('seqStrip');
  strip.innerHTML = '';
  let pocketCount = 0;
  for (const nt of d.nucleotides) {{
    if (nt.in_pocket) pocketCount++;
    const btn = document.createElement('button');
    btn.className = 'nt-chip' + (nt.in_pocket ? ' pocket' : '');
    btn.dataset.uid = nt.uid;
    if (nt.in_pocket) btn.style.background = nt.color;
    btn.textContent = nt.badge ? `${{nt.label}}·${{nt.badge}}` : nt.label;
    btn.title = `${{nt.label}} (Chain ${{nt.chain}}) — ΔE = -${{nt.energy}} kcal/mol`;
    btn.onclick = () => selectResidue(nt.uid);
    strip.appendChild(btn);
  }}
  document.getElementById('seqStats').textContent = `${{d.n_nt}} nucleotides · ${{pocketCount}} selectivity pocket contacts`;
  selectResidue(null);
}}

// Build complex switcher buttons when > 1 complex is loaded
const sw = document.getElementById('switcher');
if (COMPLEXES.length > 1) {{
  COMPLEXES.forEach((c, i) => {{
    const b = document.createElement('button');
    b.className = 'sw-btn' + (i === 0 ? ' active' : '');
    b.textContent = `${{c.pdb_id}} · ${{c.binding_mode.split(' ')[0]}}`;
    b.onclick = () => loadComplex(i);
    sw.appendChild(b);
  }});
}}

// Mouse drag orbit + wheel zoom
canvas.addEventListener('mousedown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; autoSpin = false; document.getElementById('btnSpin').classList.remove('on'); }});
window.addEventListener('mouseup', () => {{ dragging = false; }});
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  rotY += (e.clientX - lastX) * 0.011;
  rotX += (e.clientY - lastY) * 0.011;
  lastX = e.clientX; lastY = e.clientY;
  draw3D();
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(2.6, zoom * (e.deltaY < 0 ? 1.08 : 0.92)));
  draw3D();
}}, {{ passive: false }});

document.getElementById('btnBases').onclick = function() {{ showBases = !showBases; this.classList.toggle('on', showBases); draw3D(); }};
document.getElementById('btnHbonds').onclick = function() {{ showHbonds = !showHbonds; this.classList.toggle('on', showHbonds); draw3D(); }};
document.getElementById('btnSpin').onclick = function() {{ autoSpin = !autoSpin; this.classList.toggle('on', autoSpin); }};
document.getElementById('btnReset').onclick = () => {{ rotX = 0; rotY = 0; zoom = 1.0; draw3D(); }};

document.getElementById('tabSel').onclick = () => {{
  document.getElementById('tabSel').classList.add('active');
  document.getElementById('tab2d').classList.remove('active');
  document.getElementById('viewSel').style.display = 'block';
  document.getElementById('view2d').style.display = 'none';
}};
document.getElementById('tab2d').onclick = () => {{
  document.getElementById('tab2d').classList.add('active');
  document.getElementById('tabSel').classList.remove('active');
  document.getElementById('view2d').style.display = 'block';
  document.getElementById('viewSel').style.display = 'none';
}};

setInterval(() => {{ if (autoSpin) {{ rotY += 0.018; draw3D(); }} }}, 30);
window.addEventListener('resize', resizeCanvas);
loadComplex(0);
resizeCanvas();
</script>
</body>
</html>
"""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
