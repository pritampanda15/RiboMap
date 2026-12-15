"""Full 3D Nucleic Acid Architecture & Binding Selectivity Analysis (`--diagrams selectivity`).

Provides:
- `compute_selectivity_profile`: 6-axis quantitative structural selectivity fingerprint
- `render_selectivity_figure`: 183 mm Nature 3-panel figure (Full 3D Fold + 6-Axis Radar + 5'->3' Sequence Track)
- `render_selectivity_matrix`: Cross-architecture comparative matrix across RNA, G4, Minor Groove & Intercalation
"""

from __future__ import annotations

import math
import pathlib
from collections import defaultdict
from dataclasses import dataclass

import matplotlib
import matplotlib.axes
import matplotlib.figure
import matplotlib.patches as mpatches
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ribomap.lattice import PocketLatticeData, compute_pocket_lattice
from ribomap.models import (
    AnalysisResult,
    BindingMode,
    InteractionType,
    LWEdge,
    NucleicAcidType,
    NucleotideMoiety,
)
from ribomap.themes import ColorTheme, get_theme
from ribomap.volumetric import PocketVolume, compute_pocket_volume

SELECTIVITY_AXES: tuple[str, ...] = (
    "RNA 2'-OH\nExclusivity",
    r"Planar $\pi$ /" + "\nG-Tetrad",
    "3D Cavity\nEnclosure",
    "Ion & Water\nCoupling",
    "Base-Edge\nSpecificity",
    "Helical\nUnwinding",
)

SELECTIVITY_SHORT: tuple[str, ...] = (
    "2'-OH RNA",
    r"$\pi$ / Tetrad",
    "Enclosure",
    r"Ion / $\mathrm{H_2O}$",
    "Base-Edge",
    "Unwinding",
)


@dataclass
class SelectivityProfile:
    """Quantitative 6-axis binding selectivity profile derived from 3D coordinates."""

    scores: dict[str, float]             # Axis short label -> score in [0, 100]
    axis_values: list[float]             # Ordered matching SELECTIVITY_AXES
    raw_notes: dict[str, str]            # Axis short label -> raw biophysical metric string
    primary_driver: str                  # Concise structural basis of selectivity
    nt_energy_map: dict[str, float]      # nt_uid -> net stabilizing -ΔE (kcal/mol, positive magnitude)
    nt_role_map: dict[str, str]          # nt_uid -> "2oh" | "stack" | "metal" | "hbond" | "hydro" | "none"
    nt_badge_map: dict[str, str]         # nt_uid -> compact badge ("2'", "π", "Mg", "K", "Me", "H")
    vol: PocketVolume
    lat: PocketLatticeData


def _cubic_spline_3d(pts: np.ndarray, samples_per_seg: int = 5) -> np.ndarray:
    """Catmull-Rom 3D spline interpolation for silky-smooth nucleic acid backbone ribbons (pure NumPy)."""
    n = len(pts)
    if n <= 2:
        return pts
    # Pad endpoints cleanly
    p_ext = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
    for i in range(n - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        t2 = ts * ts
        t3 = t2 * ts
        seg = 0.5 * (
            (2.0 * p1)[None, :]
            + (-p0 + p2)[None, :] * ts[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
        )
        out.append(seg)
    out.append(pts[-1:])
    return np.vstack(out)


def compute_selectivity_profile(
    result: AnalysisResult,
    vol: PocketVolume | None = None,
    lat: PocketLatticeData | None = None,
) -> SelectivityProfile:
    """Quantify the 6 structural selectivity determinants directly from the 3D complex."""
    vol = vol or compute_pocket_volume(result)
    lat = lat or compute_pocket_lattice(result, vol=vol)
    tel = vol.telemetry

    # 1. RNA 2'-OH Exclusivity (0% for DNA; high when RNA O2' directly forms H-bonds & lines pocket!)
    o2_ix = [ix for ix in result.interactions if ix.moiety == NucleotideMoiety.SUGAR_2OH]
    if result.na_type == NucleicAcidType.DNA:
        s_2oh = 0.0
        note_2oh = "0% (DNA lacks 2'-OH)"
    else:
        n_o2 = len(o2_ix)
        s_2oh = float(np.clip(22.0 * n_o2 + 1.25 * tel.sugar_lining_pct, 0.0, 96.0))
        note_2oh = f"{n_o2} O2' hits · {tel.sugar_lining_pct:.0f}% ribose wall"

    # 2. Planar π-Stack / G-Tetrad Match
    n_stack = sum(1 for ix in result.interactions if ix.interaction_type == InteractionType.PI_STACKING)
    has_sandwich = len(result.sandwiches) > 0
    g4_bonus = 32.0 if (result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads) else 0.0
    vdw_frac = abs(lat.total_vdw) / max(abs(lat.total_delta_e), 1.0)
    s_pi = float(np.clip(18.0 * n_stack + (16.0 if has_sandwich else 0.0) + g4_bonus + 24.0 * vdw_frac, 0.0, 98.0))
    if result.g_tetrads:
        note_pi = f"{len(result.g_tetrads)} G-tetrads · {n_stack} π-stacks"
    elif has_sandwich:
        note_pi = f"π-sandwich · {n_stack} face stacks"
    else:
        note_pi = f"{n_stack} π-stacks · {vdw_frac*100:.0f}% vdW"

    # 3. 3D Cavity Enclosure (direct Fibonacci solid-angle enclosure scaled cleanly!)
    s_enc = float(np.clip(tel.solid_angle_enclosure_pct, 0.0, 100.0))
    note_enc = f"{tel.solid_angle_enclosure_pct:.1f}% solid-angle ({tel.floor_share_pct:.0f}/{tel.roof_share_pct:.0f})"

    # 4. Ion & Water Coupling
    n_inner_m = sum(len(m.inner_ligand_atoms) + len(m.inner_na_atoms) for m in result.metals)
    n_m = len(result.metals)
    n_w = len(result.waters)
    s_ion = float(np.clip(22.0 * n_m + 3.2 * n_inner_m + 7.5 * n_w, 0.0, 96.0))
    if n_m > 0:
        ions_lbl = ",".join(sorted({m.charge_label for m in result.metals}))
        note_ion = f"{n_m}× {ions_lbl} · {n_w} H₂O"
    else:
        note_ion = f"0 ions · {n_w} H₂O (displaced spine)"

    # 5. Base-Edge Sequence Specificity (WC/H/S nucleobase H-bonds + C5-Me vs non-specific PO4-!)
    n_base_read = sum(
        1
        for ix in result.interactions
        if (
            ix.interaction_type == InteractionType.HYDROGEN_BOND
            and ix.lw_edge in (LWEdge.WATSON_CRICK, LWEdge.HOOGSTEEN, LWEdge.SUGAR)
        )
        or ix.interaction_type == InteractionType.C5_METHYL
    )
    n_phos = sum(1 for ix in result.interactions if ix.moiety == NucleotideMoiety.PHOSPHATE)
    spec_ratio = n_base_read / max(n_base_read + n_phos, 1)
    s_base = float(np.clip(7.5 * n_base_read + 36.0 * spec_ratio, 0.0, 96.0))
    note_base = f"{n_base_read} base/Me reads · {n_phos} PO₄⁻"

    # 6. Helical Unwinding / Architectural Deformation
    if result.intercalation_sites:
        rise = result.intercalation_sites[0].step_rise
        s_def = float(np.clip((rise - 3.4) / 3.0 * 96.0, 15.0, 98.0))
        note_def = f"{rise:.2f} Å step rise (vs 3.4 Å B-DNA)"
    elif result.binding_mode == BindingMode.G_QUADRUPLEX:
        s_def = 68.0
        note_def = (
            f"Non-canonical {len(result.g_tetrads)}-tetrad G4 dimer"
            if len(result.g_tetrads) >= 6
            else f"Non-canonical {len(result.g_tetrads)}-tetrad G4"
        )
    elif result.binding_mode == BindingMode.RNA_POCKET:
        s_def = 56.0
        note_def = f"{len(result.stems)}-stem tertiary junction"
    else:
        s_def = 14.0
        note_def = "Intact canonical B-DNA helix"

    axis_vals = [s_2oh, s_pi, s_enc, s_ion, s_base, s_def]
    scores = dict(zip(SELECTIVITY_SHORT, axis_vals))
    raw_notes = dict(zip(SELECTIVITY_SHORT, [note_2oh, note_pi, note_enc, note_ion, note_base, note_def]))

    # Concise mechanistic selectivity summary (Arial-safe mathtext for zero missing-glyph warnings!)
    if result.binding_mode == BindingMode.RNA_POCKET:
        driver = (
            r"RNA 2'-OH + Dual-$\mathrm{Mg^{2+}}$ Pyrophosphate Sensor + A43||HMP||G42 Sandwich"
            if result.pdb_id == "2GDI"
            else "RNA 2'-OH + Tertiary Cavity Confinement + Base-Edge Readout"
        )
    elif result.binding_mode == BindingMode.G_QUADRUPLEX:
        driver = r"Planar G-Tetrad End-Stacking (~10×10 Å) + Loop C5-Me Caps + Central $\mathrm{K^+}$ Channel"
    elif result.binding_mode == BindingMode.DNA_INTERCALATION:
        driver = "6.4 Å Unwound Base-Pair Intercalation Slot + Minor-Groove Base Anchor"
    else:
        driver = "Narrow A-Tract Minor-Groove Curvature + Base-Floor H-Bonds + Hydration Displacement"

    # Map per-nucleotide selectivity energy, dominant role & compact badge across the FULL sequence!
    nt_energy: dict[str, float] = {}
    for b in lat.residue_bars:
        if b.uid in result.nucleotides:
            nt_energy[b.uid] = max(0.0, -b.total)
    # Also populate weaker pocket nucleotides not in top-9 bars
    for ix in result.interactions:
        if ix.nt_uid in result.nucleotides and ix.nt_uid not in nt_energy:
            nt_energy[ix.nt_uid] = nt_energy.get(ix.nt_uid, 0.0) + 0.45

    nt_role: dict[str, str] = {}
    nt_badge: dict[str, str] = {}
    ix_by_nt: dict[str, list] = defaultdict(list)
    for ix in result.interactions:
        ix_by_nt[ix.nt_uid].append(ix)

    for uid in result.nucleotides:
        ixs = ix_by_nt.get(uid, [])
        if not ixs:
            nt_role[uid] = "none"
            nt_badge[uid] = ""
            continue
        types = {ix.interaction_type for ix in ixs}
        moieties = {ix.moiety for ix in ixs}
        if NucleotideMoiety.SUGAR_2OH in moieties:
            nt_role[uid] = "2oh"
            nt_badge[uid] = "2'"
        elif InteractionType.PI_STACKING in types:
            nt_role[uid] = "stack"
            nt_badge[uid] = r"$\pi$"
        elif InteractionType.METAL_INNER in types or InteractionType.COVALENT_METAL in types:
            nt_role[uid] = "metal"
            nt_badge[uid] = "Ion"
        elif InteractionType.HYDROGEN_BOND in types:
            nt_role[uid] = "hbond"
            nt_badge[uid] = "H"
        elif InteractionType.C5_METHYL in types:
            nt_role[uid] = "hydro"
            nt_badge[uid] = "Me"
        else:
            nt_role[uid] = "hydro"
            nt_badge[uid] = ""

    return SelectivityProfile(
        scores=scores,
        axis_values=axis_vals,
        raw_notes=raw_notes,
        primary_driver=driver,
        nt_energy_map=nt_energy,
        nt_role_map=nt_role,
        nt_badge_map=nt_badge,
        vol=vol,
        lat=lat,
    )


def _project_full_3d_camera(
    result: AnalysisResult,
    vol: PocketVolume,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute an optimal 3D orthographic camera basis (u, v, depth) showing the ENTIRE folded nucleic acid!"""
    # Collect all backbone points across all chains to find the global architectural axes of the full fold
    all_pts = []
    for nt in result.nucleotides.values():
        p = nt.phosphate_coord if nt.phosphate_coord is not None else (
            nt.sugar_centroid if nt.sugar_centroid is not None else nt.base_centroid
        )
        if p is not None:
            all_pts.append(p)
    arr = np.array(all_pts, dtype=float) if all_pts else np.array([a.coords for a in result.ligand.atoms], dtype=float)
    center = arr.mean(axis=0)
    centered = arr - center

    if len(centered) >= 3:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        e0, e1, e2 = vt[0], vt[1], vt[2]
    else:
        e0, e1, e2 = np.eye(3)

    # Mode-specific architectural framing so EVERY full fold reads cleanly like a textbook cover!
    if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
        # Stand G-quadruplex UPRIGHT (closest tetrad normal -> vertical v-axis), tilted ~20° forward so
        # stacked planar G-tetrads + central K+ ions + end-stacked/sandwiched ligand read cleanly in 3D!
        lig_c = result.ligand.centroid
        closest_tet = min(result.g_tetrads, key=lambda t: float(np.linalg.norm(t.centroid - lig_c)))
        n_tet = closest_tet.normal.astype(float)
        n_tet /= float(np.linalg.norm(n_tet)) + 1e-8
        if float(np.dot(lig_c - closest_tet.centroid, n_tet)) < 0:
            n_tet = -n_tet
        v_up = n_tet
        u_raw = e0 - float(np.dot(e0, v_up)) * v_up
        if float(np.linalg.norm(u_raw)) < 1e-3:
            u_raw = e1 - float(np.dot(e1, v_up)) * v_up
        u_right = u_raw / (float(np.linalg.norm(u_raw)) + 1e-8)
        w_cam = np.cross(u_right, v_up)
        # Gentle 20° elevation tilt so planar tetrads show crisp isometric depth!
        tilt = math.radians(20.0)
        v_cam = math.cos(tilt) * v_up - math.sin(tilt) * w_cam
        w_cam2 = math.sin(tilt) * v_up + math.cos(tilt) * w_cam
        cam = np.vstack([u_right, v_cam, w_cam2])
    elif result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_MAJOR_GROOVE, BindingMode.DNA_INTERCALATION):
        # Stand dsDNA helix UPRIGHT (helical long axis e0 -> vertical v-axis), rotated so bound ligand faces viewer!
        v_up = e0 / (float(np.linalg.norm(e0)) + 1e-8)
        lig_vec = result.ligand.centroid - center
        w_raw = lig_vec - float(np.dot(lig_vec, v_up)) * v_up
        if float(np.linalg.norm(w_raw)) > 0.35:
            w_cam = w_raw / float(np.linalg.norm(w_raw))
        else:
            w_cam = e2 / (float(np.linalg.norm(e2)) + 1e-8)
        u_right = np.cross(v_up, w_cam)
        u_right /= float(np.linalg.norm(u_right)) + 1e-8
        # Slight 14° yaw + 10° tilt so both strands & base-pair rungs separate cleanly in 3D!
        yaw = math.radians(16.0)
        u_c = math.cos(yaw) * u_right + math.sin(yaw) * w_cam
        w_c = -math.sin(yaw) * u_right + math.cos(yaw) * w_cam
        tilt = math.radians(10.0)
        v_c = math.cos(tilt) * v_up - math.sin(tilt) * w_c
        w_c2 = math.sin(tilt) * v_up + math.cos(tilt) * w_c
        cam = np.vstack([u_c, v_c, w_c2])
    else:
        # Full RNA riboswitch: view broad Y-fold plane (e0, e1) tilted gently 16° in 3D, ligand on front side!
        u_right, v_up, w_cam = e0, e1, e2
        if float(np.dot(result.ligand.centroid - center, w_cam)) < 0:
            w_cam = -w_cam
            u_right = -u_right
        yaw = math.radians(14.0)
        u_c = math.cos(yaw) * u_right + math.sin(yaw) * w_cam
        w_c = -math.sin(yaw) * u_right + math.cos(yaw) * w_cam
        cam = np.vstack([u_c, v_up, w_c])

    return center, cam


def draw_full_3d_fold(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    prof: SelectivityProfile,
    theme: ColorTheme,
    compact: bool = False,
) -> None:
    """Render the ENTIRE 3D folded RNA/DNA/G-Quadruplex architecture with depth-cued selectivity coloring."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    center, cam = _project_full_3d_camera(result, prof.vol)

    def _proj(pts3: np.ndarray) -> np.ndarray:
        return (pts3 - center) @ cam.T  # returns (..., 3) as (u, v, depth_w)

    # Role colors matching NPG palette strictly!
    role_col = {
        "2oh": "#00A087",
        "stack": "#3C5488",
        "metal": "#E64B35",
        "hbond": "#00A087",
        "hydro": "#4DBBD5",
        "none": "#A4AEBC" if not theme.is_dark else "#556173",
    }

    # Gather depth-sorted 3D draw primitives: (depth_w, kind, payload)
    prims: list[tuple[float, str, object]] = []
    all_u: list[float] = []
    all_v: list[float] = []

    # 1. Translucent 3D G-Tetrad planar plates (for G-Quadruplexes — unmistakable 3-tier architecture!)
    for tet in result.g_tetrads:
        t_pts = []
        for uid in tet.nucleotide_uids:
            nt = result.nucleotides.get(uid)
            if nt is not None and nt.base_centroid is not None:
                t_pts.append(_proj(nt.base_centroid.reshape(1, 3))[0])
        if len(t_pts) == 4:
            tp = np.array(t_pts)
            all_u.extend(tp[:, 0].tolist())
            all_v.extend(tp[:, 1].tolist())
            is_top = any(u in set(result.pocket_nt_uids) for u in tet.nucleotide_uids)
            prims.append((float(tp[:, 2].mean()) - 0.15, "tetrad", (tp[:, :2], is_top)))

    # 2. 3D Base-pair rungs & individual nucleobase paddles (connecting backbone to base centroid!)
    bp_drawn: set[tuple[str, str]] = set()
    for bp in result.base_pairs:
        u1, u2 = bp.nt1_uid, bp.nt2_uid
        if u1 in result.nucleotides and u2 in result.nucleotides:
            nt1, nt2 = result.nucleotides[u1], result.nucleotides[u2]
            if nt1.base_centroid is not None and nt2.base_centroid is not None:
                p1 = _proj(nt1.base_centroid.reshape(1, 3))[0]
                p2 = _proj(nt2.base_centroid.reshape(1, 3))[0]
                key = tuple(sorted((u1, u2)))
                if key not in bp_drawn:
                    bp_drawn.add(key)
                    in_p = (u1 in set(result.pocket_nt_uids)) or (u2 in set(result.pocket_nt_uids))
                    prims.append((0.5 * float(p1[2] + p2[2]) - 0.05, "bp_rung", (p1[:2], p2[:2], in_p)))

    # Individual nucleotide base plates (purine/pyrimidine ring polygons in 3D!)
    pocket_set = set(result.pocket_nt_uids)
    nt_proj_map: dict[str, np.ndarray] = {}
    for uid, nt in result.nucleotides.items():
        anchor = nt.phosphate_coord if nt.phosphate_coord is not None else (
            nt.sugar_centroid if nt.sugar_centroid is not None else nt.base_centroid
        )
        if anchor is None:
            continue
        p_bb = _proj(anchor.reshape(1, 3))[0]
        nt_proj_map[uid] = p_bb
        all_u.append(float(p_bb[0]))
        all_v.append(float(p_bb[1]))

        role = prof.nt_role_map.get(uid, "none")
        col = role_col[role]
        in_p = uid in pocket_set
        if nt.base_centroid is not None:
            p_bc = _proj(nt.base_centroid.reshape(1, 3))[0]
            all_u.append(float(p_bc[0]))
            all_v.append(float(p_bc[1]))
            prims.append((0.5 * float(p_bb[2] + p_bc[2]), "base_stem", (p_bb[:2], p_bc[:2], col, in_p)))
            # Draw actual 3D base ring polygon for pocket nucleotides or G-tetrad guanines!
            if in_p or result.g_tetrads:
                ring_atoms = [a.coords for a in nt.ring_atoms] if nt.ring_atoms else []
                if len(ring_atoms) >= 5:
                    rp = _proj(np.array(ring_atoms, dtype=float))
                    prims.append((float(rp[:, 2].mean()), "base_plate", (rp[:, :2], col, in_p)))

    # 3. Smooth Catmull-Rom 3D phosphodiester backbone ribbon segments (depth-cued width & lightness!)
    end_labels: list[tuple[float, float, str]] = []
    for ch, uids in result.chain_order.items():
        pts_raw = []
        uid_list = []
        for uid in uids:
            nt = result.nucleotides[uid]
            p = nt.phosphate_coord if nt.phosphate_coord is not None else (
                nt.sugar_centroid if nt.sugar_centroid is not None else nt.base_centroid
            )
            if p is not None:
                pts_raw.append(p)
                uid_list.append(uid)
        if len(pts_raw) < 2:
            continue
        arr3 = np.array(pts_raw, dtype=float)
        spline3 = _cubic_spline_3d(arr3, samples_per_seg=4)
        sp_proj = _proj(spline3)
        all_u.extend(sp_proj[:, 0].tolist())
        all_v.extend(sp_proj[:, 1].tolist())
        end_labels.append((float(sp_proj[0, 0]), float(sp_proj[0, 1]), "5'"))
        end_labels.append((float(sp_proj[-1, 0]), float(sp_proj[-1, 1]), "3'"))

        for k in range(len(sp_proj) - 1):
            nt_idx = min(k // 4, len(uid_list) - 1)
            uid_k = uid_list[nt_idx]
            role = prof.nt_role_map.get(uid_k, "none")
            is_sel = role != "none"
            p0, p1 = sp_proj[k], sp_proj[k + 1]
            prims.append((0.5 * float(p0[2] + p1[2]), "ribbon", (p0[:2], p1[:2], role_col[role], is_sel)))

    # 4. 3D Bound Ligand sticks (high-contrast charcoal/CPK with white halo!)
    lig_proj = _proj(np.array([a.coords for a in result.ligand.atoms], dtype=float))
    all_u.extend(lig_proj[:, 0].tolist())
    all_v.extend(lig_proj[:, 1].tolist())
    for i, j, _ in result.ligand.bonds:
        p1, p2 = lig_proj[i], lig_proj[j]
        el1, el2 = result.ligand.atoms[i].element, result.ligand.atoms[j].element
        prims.append((0.5 * float(p1[2] + p2[2]) + 0.15, "lig_bond", (p1[:2], p2[:2], el1, el2)))

    # 5. Coordinated Metal Ions (Mg2+, K+, Na+)
    for m in result.metals:
        mp = _proj(m.atom.coords.reshape(1, 3))[0]
        all_u.append(float(mp[0]))
        all_v.append(float(mp[1]))
        prims.append((float(mp[2]) + 0.25, "metal", (mp[:2], m.element, m.charge_label)))

    # Compute depth range for smooth atmospheric depth-cueing (back=lighter/thinner, front=crisper/bolder!)
    depths = [p[0] for p in prims] if prims else [0.0]
    d_min, d_max = min(depths), max(depths)
    d_span = max(d_max - d_min, 1.0)

    prims.sort(key=lambda item: item[0])
    bg_hex = theme.canvas_bg

    for d_w, kind, payload in prims:
        # Depth factor in [0.0 (far back) .. 1.0 (near front)]
        df = float(np.clip((d_w - d_min) / d_span, 0.0, 1.0))
        alpha_d = 0.42 + 0.56 * df

        if kind == "tetrad":
            poly_xy, is_top = payload
            fc = "#D8E4F0" if is_top else "#E6ECF2"
            ec = "#3C5488" if is_top else "#7D8FA6"
            ax.add_patch(mpatches.Polygon(poly_xy, closed=True, facecolor=fc, edgecolor=ec, lw=1.0 if is_top else 0.7, alpha=0.62 if is_top else 0.40))
        elif kind == "bp_rung":
            p1, p2, in_p = payload
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#7C8796" if not in_p else "#4A5668", lw=0.75 if not in_p else 1.05, alpha=alpha_d * 0.65)
        elif kind == "base_stem":
            p1, p2, col, in_p = payload
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, lw=(1.35 if in_p else 0.75) * (0.75 + 0.35 * df), alpha=alpha_d * (0.95 if in_p else 0.58), solid_capstyle="round")
        elif kind == "base_plate":
            rp_xy, col, in_p = payload
            ax.add_patch(mpatches.Polygon(rp_xy, closed=True, facecolor=col, edgecolor=bg_hex, lw=0.35, alpha=(0.55 if in_p else 0.22) * (0.7 + 0.3 * df)))
        elif kind == "ribbon":
            p1, p2, col, is_sel = payload
            lw = (2.6 if not compact else 1.85) * (0.72 + 0.44 * df) * (1.16 if is_sel else 0.94)
            # Subtle white outline on foreground ribbon segments without segment-beading artifacts
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=bg_hex, lw=lw + 0.55, solid_capstyle="round", alpha=0.55)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=col, lw=lw, solid_capstyle="round", alpha=alpha_d if not is_sel else min(1.0, alpha_d + 0.15))
        elif kind == "lig_bond":
            p1, p2, el1, el2 = payload
            lw = 2.0 if not compact else 1.45
            c1 = "#1A1D22" if el1 == "C" else theme.atom_colors.get(el1, "#1A1D22")
            c2 = "#1A1D22" if el2 == "C" else theme.atom_colors.get(el2, "#1A1D22")
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=bg_hex, lw=lw + 1.4, solid_capstyle="round", alpha=0.92)
            mid = 0.5 * (p1 + p2)
            ax.plot([p1[0], mid[0]], [p1[1], mid[1]], color=c1, lw=lw, solid_capstyle="round")
            ax.plot([mid[0], p2[0]], [mid[1], p2[1]], color=c2, lw=lw, solid_capstyle="round")
        elif kind == "metal":
            mp, elem, _ = payload
            fc, ec = theme.metal_colors.get(elem, ("#F2ECEE", "#3D1B24"))
            rad_m = (1.35 if not compact else 1.15) * (0.85 + 0.25 * df)
            ax.add_patch(mpatches.Circle((mp[0], mp[1]), radius=rad_m, facecolor=fc, edgecolor=ec, lw=1.0))
            ion_m = {"MG": r"$\mathrm{Mg^{2+}}$", "K": r"$\mathrm{K^+}$", "NA": r"$\mathrm{Na^+}$"}.get(elem, elem)
            ax.text(mp[0], mp[1] - 0.04, ion_m, fontsize=5.0 if not compact else 4.8, fontweight="bold", color=ec, ha="center", va="center")

    # Fit symmetric equal-aspect limits cleanly around full 3D structure
    if not all_u:
        all_u, all_v = [-10.0, 10.0], [-10.0, 10.0]
    umin, umax = min(all_u), max(all_u)
    vmin, vmax = min(all_v), max(all_v)
    du = max(umax - umin, 8.0)
    dv = max(vmax - vmin, 8.0)
    pad_u = du * 0.16
    pad_v = dv * 0.14
    x0, x1 = umin - pad_u, umax + pad_u
    y0, y1 = vmin - pad_v, vmax + pad_v

    fig = ax.get_figure()
    pos = ax.get_position()
    box_aspect = (pos.width * fig.get_figwidth()) / max(pos.height * fig.get_figheight(), 1e-4)
    if (x1 - x0) / max(y1 - y0, 1e-4) < box_aspect:
        need = 0.5 * ((y1 - y0) * box_aspect - (x1 - x0))
        x0, x1 = x0 - need, x1 + need
    else:
        need = 0.5 * ((x1 - x0) / max(box_aspect, 1e-4) - (y1 - y0))
        y0, y1 = y0 - need, y1 + need
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")

    # Label top 4–5 key selectivity residues around the outer perimeter (non-overlapping!)
    if not compact:
        top_sel = sorted(
            [u for u in result.pocket_nt_uids if u in nt_proj_map],
            key=lambda u: -prof.nt_energy_map.get(u, 0.0),
        )[:5]
        uc, vc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        placed_l: list[tuple[float, float]] = []
        span_ref = max(x1 - x0, y1 - y0)
        for uid in top_sel:
            p = nt_proj_map[uid]
            nt = result.nucleotides[uid]
            role = prof.nt_role_map.get(uid, "none")
            col = role_col[role]
            dv_x, dv_y = float(p[0]) - uc, float(p[1]) - vc
            dn = math.hypot(dv_x, dv_y) + 1e-6
            # Push label cleanly outside the structure hull while keeping strictly inside Panel a!
            lo_u, hi_u = x0 + span_ref * 0.11, x1 - span_ref * 0.11
            lo_v, hi_v = y0 + span_ref * 0.08, y1 - span_ref * 0.10
            lu = float(np.clip(p[0] + (dv_x / dn) * (span_ref * 0.14), lo_u, hi_u))
            lv = float(np.clip(p[1] + (dv_y / dn) * (span_ref * 0.14), lo_v, hi_v))
            for step_k in range(18):
                if any(abs(lu - pu) < span_ref * 0.15 and abs(lv - pv) < span_ref * 0.085 for pu, pv in placed_l):
                    if step_k % 2 == 0:
                        lu = float(np.clip(lu + span_ref * 0.09 * (1.0 if lu >= uc else -1.0), lo_u, hi_u))
                    else:
                        lv = float(np.clip(lv + span_ref * 0.075 * (-1.0 if lv >= vc else 1.0), lo_v, hi_v))
                else:
                    break
            placed_l.append((lu, lv))
            badge = prof.nt_badge_map.get(uid, "")
            lbl = f"{nt.display_label} ({badge})" if badge else nt.display_label
            ax.plot([p[0], lu], [p[1], lv], color=col, lw=0.65, ls="--", alpha=0.82)
            ax.text(
                lu,
                lv,
                lbl,
                fontsize=5.2,
                fontfamily="Courier",
                fontweight="bold",
                color=col,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.14", facecolor=theme.canvas_bg, edgecolor=col, lw=0.55, alpha=0.92),
            )

        # Quiet 5' / 3' markers for the first chain
        if end_labels:
            for ex_p, ey_p, tag in end_labels[:2]:
                ax.text(
                    ex_p,
                    ey_p + span_ref * 0.035,
                    tag,
                    fontsize=5.4,
                    fontweight="bold",
                    color=theme.text_muted,
                    ha="center",
                    va="center",
                )


def _draw_selectivity_radar(
    ax: matplotlib.axes.Axes,
    series: list[tuple[str, list[float], str]],  # [(label, 6_values_0_100, color), ...]
    theme: ColorTheme,
    show_values: bool = True,
) -> None:
    """Draw a clean Nature-spec 6-axis binding selectivity radar chart on standard cartesian axes."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xlim(-1.58, 1.58)
    ax.set_ylim(-1.42, 1.48)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    n_ax = len(SELECTIVITY_AXES)
    # Start at top (+90°) and sweep clockwise
    angles = [math.radians(90.0 - k * (360.0 / n_ax)) for k in range(n_ax)]

    # Concentric crisp hexagonal reference grids (25 / 50 / 75 / 100%)
    for r_frac in (0.25, 0.50, 0.75, 1.00):
        pts = [(r_frac * math.cos(a), r_frac * math.sin(a)) for a in angles]
        poly = mpatches.Polygon(
            pts,
            closed=True,
            facecolor="none",
            edgecolor=theme.panel_border,
            linewidth=0.55 if r_frac < 1.0 else 0.80,
            linestyle=":" if r_frac < 1.0 else "-",
            zorder=1,
        )
        ax.add_patch(poly)
        if r_frac in (0.50, 1.00):
            # Place quiet grid-scale labels along open 60° bisector (never colliding with 90° vertex!)
            ang_g = math.radians(60.0)
            ax.text(
                (r_frac * 0.90) * math.cos(ang_g),
                (r_frac * 0.90) * math.sin(ang_g),
                f"{int(r_frac*100)}",
                fontsize=5.0,
                color=theme.text_muted,
                ha="center",
                va="center",
                zorder=2,
            )

    # Radial spokes + axis titles
    for a, ax_lbl in zip(angles, SELECTIVITY_AXES):
        ca, sa = math.cos(a), math.sin(a)
        ax.plot([0.0, ca], [0.0, sa], color=theme.panel_border, lw=0.50, zorder=1)
        r_lbl = 1.24 if abs(sa) > 0.7 else 1.28
        ha = "center" if abs(ca) < 0.25 else ("left" if ca > 0 else "right")
        va = "bottom" if sa > 0.65 else ("top" if sa < -0.65 else "center")
        ax.text(r_lbl * ca, r_lbl * sa, ax_lbl, fontsize=5.3, fontweight="medium", color=theme.text_primary, ha=ha, va=va, zorder=10)

    # Plot each selectivity polygon cleanly
    for lbl, vals, col in series:
        r_vals = [max(0.05, v / 100.0) for v in vals]
        pts = [(r * math.cos(a), r * math.sin(a)) for r, a in zip(r_vals, angles)]
        ax.add_patch(
            mpatches.Polygon(
                pts,
                closed=True,
                facecolor=col,
                edgecolor=col,
                linewidth=1.55 if len(series) == 1 else 1.25,
                alpha=0.18 if len(series) == 1 else 0.11,
                zorder=4,
            )
        )
        # Crisp opaque outline + vertices
        xs_p = [p[0] for p in pts] + [pts[0][0]]
        ys_p = [p[1] for p in pts] + [pts[0][1]]
        ax.plot(xs_p, ys_p, color=col, lw=1.55 if len(series) == 1 else 1.25, zorder=5)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=18 if len(series) == 1 else 12, c=col, edgecolors=theme.canvas_bg, lw=0.55, zorder=6)

        if show_values and len(series) == 1:
            for r, v, a in zip(r_vals, vals, angles):
                if v < 5.0:
                    continue
                rv = min(r + 0.14, 1.07)
                ax.text(
                    rv * math.cos(a),
                    rv * math.sin(a),
                    f"{int(round(v))}",
                    fontsize=5.0,
                    fontweight="bold",
                    color=col,
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.06", facecolor=theme.canvas_bg, edgecolor="none", alpha=0.80),
                    zorder=8,
                )


def _draw_sequence_selectivity_track(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    prof: SelectivityProfile,
    theme: ColorTheme,
) -> None:
    """Panel c: Full-length 5'->3' sequence selectivity track with domain map & per-nt ΔE spikes."""
    ax.set_facecolor(theme.canvas_bg)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.panel_border)
        ax.spines[side].set_linewidth(0.55)

    # Flatten ordered nucleotides across all chains cleanly
    ordered_uids: list[str] = []
    chain_breaks: list[tuple[int, str]] = []
    for ch, uids in result.chain_order.items():
        chain_breaks.append((len(ordered_uids), ch))
        ordered_uids.extend(uids)

    n_tot = len(ordered_uids)
    if n_tot == 0:
        ax.axis("off")
        return

    role_col = {
        "2oh": "#00A087",
        "stack": "#3C5488",
        "metal": "#E64B35",
        "hbond": "#00A087",
        "hydro": "#4DBBD5",
        "none": theme.panel_border,
    }

    xs = np.arange(n_tot)
    energies = np.array([prof.nt_energy_map.get(u, 0.0) for u in ordered_uids], dtype=float)
    max_e = max(float(energies.max()), 2.5)

    ax.set_xlim(-0.8, n_tot - 0.2)
    top_ylim = max_e * (1.60 if len(chain_breaks) > 1 else 1.48)
    ax.set_ylim(-0.18 * max_e, top_ylim)
    ax.yaxis.grid(True, color=theme.panel_border, lw=0.40, alpha=0.50, zorder=0)
    ax.set_axisbelow(True)

    # 1. Domain ribbon along top (Stems P1-P6 for RNA, G-Tetrads for G4, Groove/Intercalation for DNA)
    y_dom = max_e * 1.34
    uid_to_x = {u: idx for idx, u in enumerate(ordered_uids)}
    if result.binding_mode == BindingMode.RNA_POCKET and result.stems:
        stem_cols = ["#D8E2EC", "#D4ECE8", "#E6DFEC", "#F6E2DA", "#DCE7DF", "#E4E8EE"]
        for s_i, stem in enumerate(result.stems):
            s_xs = sorted({uid_to_x[u] for p in stem.pairs for u in p if u in uid_to_x})
            if not s_xs:
                continue
            # Split into contiguous 5' and 3' arms
            arms: list[list[int]] = [[s_xs[0]]]
            for xk in s_xs[1:]:
                if xk == arms[-1][-1] + 1:
                    arms[-1].append(xk)
                else:
                    arms.append([xk])
            sc = stem_cols[s_i % len(stem_cols)]
            for arm in arms:
                ax.add_patch(
                    mpatches.FancyBboxPatch(
                        (arm[0] - 0.4, y_dom - 0.06 * max_e),
                        len(arm) - 0.2,
                        0.12 * max_e,
                        boxstyle="round,pad=0.0,rounding_size=0.08",
                        facecolor=sc,
                        edgecolor="#6E7A8A",
                        lw=0.45,
                        zorder=2,
                    )
                )
                ax.text(
                    0.5 * (arm[0] + arm[-1]),
                    y_dom,
                    stem.name,
                    fontsize=5.0,
                    fontweight="bold",
                    color=theme.text_secondary,
                    ha="center",
                    va="center",
                    zorder=3,
                )
    elif result.g_tetrads:
        tet_uids = {u for t in result.g_tetrads for u in t.nucleotide_uids}
        # Group contiguous G-tracts and loops into crisp rounded pills (zero label crowding on 48-nt dimers!)
        runs: list[tuple[int, int, bool]] = []
        for idx, uid in enumerate(ordered_uids):
            in_t = uid in tet_uids
            ch_cur = result.nucleotides[uid].chain_id
            if runs and runs[-1][2] == in_t and result.nucleotides[ordered_uids[runs[-1][1]]].chain_id == ch_cur:
                runs[-1] = (runs[-1][0], idx, in_t)
            else:
                runs.append((idx, idx, in_t))
        for r0, r1, in_t in runs:
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (r0 - 0.40, y_dom - 0.055 * max_e),
                    (r1 - r0) + 0.80,
                    0.11 * max_e,
                    boxstyle="round,pad=0.0,rounding_size=0.08",
                    facecolor="#D8E4F0" if in_t else "#F7E2DA",
                    edgecolor="#3C5488" if in_t else "#E64B35",
                    lw=0.45,
                    zorder=2,
                )
            )
            lbl_run = "G4" if in_t else ("Loop" if (r1 - r0) >= 2 else "L")
            ax.text(
                0.5 * (r0 + r1),
                y_dom,
                lbl_run,
                fontsize=4.8 if n_tot > 30 else 5.0,
                fontweight="bold",
                color="#3C5488" if in_t else "#E64B35",
                ha="center",
                va="center",
                zorder=3,
            )
    else:
        # DNA duplex: highlight pocket footprint along each strand
        pocket_set = set(result.pocket_nt_uids)
        for idx, uid in enumerate(ordered_uids):
            in_p = uid in pocket_set
            ax.add_patch(
                mpatches.Rectangle(
                    (idx - 0.42, y_dom - 0.05 * max_e),
                    0.84,
                    0.10 * max_e,
                    facecolor="#D5EAE6" if in_p else "#ECEFF3",
                    edgecolor="#00A087" if in_p else "#C2C9D2",
                    lw=0.40,
                    zorder=2,
                )
            )

    # Chain boundary dashed vertical separator + header placed cleanly ABOVE the domain ribbon
    for b_idx, ch in chain_breaks:
        if b_idx > 0:
            ax.axvline(b_idx - 0.5, color=theme.text_muted, lw=0.65, ls=":", alpha=0.7, zorder=3)
        if len(chain_breaks) > 1:
            ax.text(b_idx + 0.15, max_e * 1.51, f"Chain {ch}", fontsize=5.0, fontweight="bold", color=theme.text_muted, ha="left", va="center")

    # 2. Per-nucleotide −ΔE selectivity bars!
    bar_w = 0.72 if n_tot <= 40 else 0.80
    for idx, (uid, e_val) in enumerate(zip(ordered_uids, energies)):
        role = prof.nt_role_map.get(uid, "none")
        col = role_col[role]
        if e_val > 0.05:
            ax.bar(idx, e_val, width=bar_w, color=col, edgecolor=theme.canvas_bg, lw=0.35, alpha=0.90, zorder=4)
        else:
            ax.plot([idx - 0.3, idx + 0.3], [0.0, 0.0], color=theme.panel_border, lw=0.8, zorder=3)

    # 3. Direct labels over top selectivity peaks (with horizontal + vertical de-collision!)
    peak_idxs = [i for i in np.argsort(-energies) if energies[i] >= 0.45][:10]
    peak_idxs.sort()
    placed_peak_lbls: list[tuple[float, float]] = []
    min_gap_x = max(3.6, n_tot * 0.088)
    min_gap_y = 0.14 * max_e
    for idx in peak_idxs:
        uid = ordered_uids[idx]
        nt = result.nucleotides[uid]
        e_val = float(energies[idx])
        role = prof.nt_role_map.get(uid, "none")
        col = role_col[role]
        badge = prof.nt_badge_map.get(uid, "")
        lx_txt = float(idx)
        y_txt = e_val + 0.055 * max_e
        for _ in range(8):
            clash = False
            for px, py in placed_peak_lbls:
                if abs(lx_txt - px) < min_gap_x and abs(y_txt - py) < min_gap_y:
                    y_txt += 0.145 * max_e
                    if y_txt > max_e * 1.18:
                        y_txt = e_val + 0.055 * max_e
                        lx_txt = min(float(n_tot - 1.5), lx_txt + min_gap_x * 0.55)
                    clash = True
                    break
            if not clash:
                break
        placed_peak_lbls.append((lx_txt, y_txt))
        tag = f"{nt.display_label}" + (f" [{badge}]" if badge else "")
        if abs(lx_txt - idx) > 0.35 or y_txt > e_val + 0.16 * max_e:
            ax.plot([idx, lx_txt], [e_val + 0.02 * max_e, y_txt - 0.01 * max_e], color=col, lw=0.45, ls=":", alpha=0.75, zorder=7)
        ax.text(
            lx_txt,
            min(y_txt, max_e * 1.21),
            tag,
            fontsize=5.0,
            fontfamily="Courier",
            fontweight="bold",
            color=col,
            ha="center",
            va="bottom",
            zorder=8,
        )

    # 4. Crisp sequence letters along bottom when length <= 36, else tick labels every 10 nt
    if n_tot <= 36:
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [result.nucleotides[u].base_code for u in ordered_uids],
            fontsize=5.0,
            fontfamily="Courier",
            color=theme.text_secondary,
        )
        ax.tick_params(axis="x", length=0, pad=1.5)
    else:
        step_t = 10
        tick_idxs = list(range(0, n_tot, step_t))
        if n_tot - 1 not in tick_idxs and (n_tot - 1 - tick_idxs[-1]) >= 4:
            tick_idxs.append(n_tot - 1)
        ax.set_xticks(tick_idxs)
        ax.set_xticklabels(
            [result.nucleotides[ordered_uids[i]].short_label for i in tick_idxs],
            fontsize=5.0,
            fontfamily="Courier",
            color=theme.text_muted,
        )
        ax.tick_params(axis="x", length=2.0, width=0.5, pad=2.0)

    ax.tick_params(axis="y", labelsize=5.0, colors=theme.text_muted, length=2.0, width=0.5, pad=2.0)
    ax.set_ylabel(r"$-\Delta E$ (kcal/mol)", fontsize=5.4, color=theme.text_secondary, labelpad=2.5)
    ax.set_xlabel(r"Full-length 5'$\rightarrow$3' nucleic acid sequence", fontsize=5.4, color=theme.text_secondary, labelpad=2.0)


def render_selectivity_figure(
    result: AnalysisResult,
    output_path: str | pathlib.Path | None = None,
    theme: str | ColorTheme = "publication",
    prof: SelectivityProfile | None = None,
    dpi: int = 300,
) -> matplotlib.figure.Figure:
    """Render the 3-panel Full 3D Fold + Binding Selectivity figure (`--diagrams selectivity`).

    - Panel a (top-left): Full 3D nucleic acid architecture with color-coded selectivity modules
    - Panel b (top-right): 6-Axis Binding Selectivity Fingerprint Radar
    - Panel c (bottom): Full-length 5'->3' Sequence Selectivity Track with domain architecture & ΔE spikes
    """
    t = get_theme(theme) if isinstance(theme, str) else theme
    prof = prof or compute_selectivity_profile(result)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.20, 5.75), facecolor=t.canvas_bg)

    # Clean Nature editorial header
    fig.text(
        0.025,
        0.975,
        f"Full {result.na_type.value} architecture & binding selectivity: PDB {result.pdb_id} · {result.ligand.resname}",
        fontsize=7.2,
        fontweight="bold",
        color=t.text_primary,
        va="top",
        ha="left",
    )
    fig.text(
        0.025,
        0.945,
        f"{result.binding_mode.value}  ·  {prof.primary_driver}",
        fontsize=5.4,
        color=t.text_muted,
        va="top",
        ha="left",
    )
    ax_rule = fig.add_axes([0.025, 0.918, 0.950, 0.004])
    ax_rule.axis("off")
    ax_rule.plot([0, 1], [0.5, 0.5], color=t.panel_border, lw=0.65)

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.48, 0.95],
        left=0.065,
        right=0.975,
        top=0.885,
        bottom=0.085,
        wspace=0.09,
        hspace=0.22,
    )

    ax_3d = fig.add_subplot(gs[0, 0])
    ax_rad = fig.add_subplot(gs[0, 1])
    ax_seq = fig.add_subplot(gs[1, :])

    # Panel a: Full 3D Fold
    draw_full_3d_fold(ax_3d, result, prof, t, compact=False)
    ax_3d.text(0.0, 1.02, "a", transform=ax_3d.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_3d.text(
        0.065,
        1.02,
        f"Full 3D {result.na_type.value} fold ({len(result.nucleotides)} nt) & selectivity pocket",
        transform=ax_3d.transAxes,
        fontsize=6.4,
        fontweight="medium",
        color=t.text_primary,
        va="bottom",
        ha="left",
    )

    # Inline color key under Panel a
    key_a = [
        (0.02, "#00A087", "2'-OH / H-bond"),
        (0.32, "#3C5488", r"$\pi$-Stack / G4"),
        (0.60, "#E64B35", "Ion / Cap"),
        (0.82, "#4DBBD5", "C5-Me / Groove"),
    ]
    for kx, kcol, klbl in key_a:
        ax_3d.add_patch(mpatches.Rectangle((kx, -0.075), 0.032, 0.030, transform=ax_3d.transAxes, facecolor=kcol, edgecolor="none", clip_on=False))
        ax_3d.text(kx + 0.042, -0.060, klbl, transform=ax_3d.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

    # Panel b: 6-Axis Binding Selectivity Radar
    mode_col = {
        BindingMode.RNA_POCKET: "#00A087",
        BindingMode.G_QUADRUPLEX: "#3C5488",
        BindingMode.DNA_MINOR_GROOVE: "#4DBBD5",
        BindingMode.DNA_INTERCALATION: "#E64B35",
    }.get(result.binding_mode, "#3C5488")
    _draw_selectivity_radar(ax_rad, [(result.pdb_id, prof.axis_values, mode_col)], t, show_values=True)
    ax_rad.text(0.0, 1.02, "b", transform=ax_rad.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_rad.text(0.08, 1.02, "Binding selectivity fingerprint (0–100)", transform=ax_rad.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Panel c: Full-length 5'->3' Sequence Selectivity Track
    _draw_sequence_selectivity_track(ax_seq, result, prof, t)
    ax_seq.text(-0.045, 1.055, "c", transform=ax_seq.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_seq.text(
        0.005,
        1.055,
        "Full-length sequence selectivity track (domains & residue-level binding contribution)",
        transform=ax_seq.transAxes,
        fontsize=6.4,
        fontweight="medium",
        color=t.text_primary,
        va="bottom",
        ha="left",
    )

    if output_path is not None:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out,
            dpi=dpi,
            facecolor=t.canvas_bg,
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.08,
        )

    return fig


def render_selectivity_matrix(
    results: list[AnalysisResult],
    output_path: str | pathlib.Path | None = None,
    theme: str | ColorTheme = "publication",
    dpi: int = 300,
) -> matplotlib.figure.Figure:
    """Render a Nature Double-Column (183 mm) Cross-Architecture Selectivity Matrix across multiple folds.

    - Top row (a–d): Full 3D folded architecture of each nucleic acid complex side-by-side
    - Bottom-left (e): Annotated Cross-Fold Selectivity Determinant Heatmap (Complexes × 6 Axes)
    - Bottom-right (f): Overlaid 6-Axis Selectivity Fingerprint comparing orthogonal fold preferences
    """
    t = get_theme(theme) if isinstance(theme, str) else theme
    profs = [compute_selectivity_profile(r) for r in results]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )

    n = len(results)
    fig = plt.figure(figsize=(7.20, 6.35), facecolor=t.canvas_bg)

    fig.text(
        0.02,
        0.978,
        "Cross-architecture nucleic acid binding selectivity: Full 3D folds & structural determinants",
        fontsize=7.2,
        fontweight="bold",
        color=t.text_primary,
        va="top",
        ha="left",
    )
    fig.text(
        0.02,
        0.950,
        "Quantitative comparison across RNA riboswitch, telomeric G-quadruplex, B-DNA minor groove & B-DNA intercalation",
        fontsize=5.4,
        color=t.text_muted,
        va="top",
        ha="left",
    )
    ax_rule = fig.add_axes([0.02, 0.925, 0.96, 0.004])
    ax_rule.axis("off")
    ax_rule.plot([0, 1], [0.5, 0.5], color=t.panel_border, lw=0.65)

    # Top row: N full 3D folds side-by-side
    gs_top = fig.add_gridspec(1, n, left=0.02, right=0.98, top=0.88, bottom=0.52, wspace=0.06)
    letters = "abcdefghijklmnopqrstuvwxyz"
    palette_4 = ["#00A087", "#3C5488", "#4DBBD5", "#E64B35"]

    short_modes = {
        BindingMode.RNA_POCKET: "RNA Riboswitch",
        BindingMode.G_QUADRUPLEX: "G-Quadruplex",
        BindingMode.DNA_MINOR_GROOVE: "B-DNA Minor Groove",
        BindingMode.DNA_INTERCALATION: "B-DNA Intercalation",
    }

    for i, (res, prof) in enumerate(zip(results, profs)):
        ax_i = fig.add_subplot(gs_top[0, i])
        draw_full_3d_fold(ax_i, res, prof, t, compact=True)
        ax_i.text(0.02, 1.03, letters[i], transform=ax_i.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
        ax_i.text(0.14, 1.03, f"{res.pdb_id} · {res.ligand.resname}", transform=ax_i.transAxes, fontsize=6.1, fontweight="bold", color=palette_4[i % len(palette_4)], va="bottom", ha="left")
        ax_i.text(0.50, -0.05, f"{short_modes.get(res.binding_mode, res.binding_mode.value)}\n({len(res.nucleotides)} nt)", transform=ax_i.transAxes, fontsize=5.2, color=t.text_secondary, ha="center", va="top")

    # Bottom row: Panel e (Heatmap) + Panel f (Overlaid 4-fold Selectivity Radar)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], left=0.135, right=0.975, top=0.41, bottom=0.075, wspace=0.18)
    ax_hm = fig.add_subplot(gs_bot[0, 0])
    ax_ov = fig.add_subplot(gs_bot[0, 1])

    # Panel e: Annotated Cross-Fold Selectivity Heatmap
    mat = np.array([p.axis_values for p in profs], dtype=float)  # (N, 6)
    # Custom crisp NPG white -> soft teal -> deep slate-navy sequential colormap
    from matplotlib.colors import LinearSegmentedColormap
    npg_seq = LinearSegmentedColormap.from_list("npg_sel", ["#F8FAFC", "#C9EAE4", "#4DBBD5", "#3C5488"])
    ax_hm.imshow(mat, cmap=npg_seq, vmin=0.0, vmax=100.0, aspect="auto")

    for r_i in range(n):
        for c_i in range(len(SELECTIVITY_SHORT)):
            val = float(mat[r_i, c_i])
            txt_col = "#FFFFFF" if val >= 62.0 else "#1E242C"
            ax_hm.text(c_i, r_i, f"{int(round(val))}", fontsize=5.6, fontweight="bold", color=txt_col, ha="center", va="center")

    # Crisp white cell separator hairlines
    ax_hm.set_xticks(np.arange(len(SELECTIVITY_SHORT)))
    ax_hm.set_xticklabels(SELECTIVITY_SHORT, fontsize=5.2, color=t.text_primary, rotation=24, ha="right")
    ax_hm.set_yticks(np.arange(n))
    ax_hm.set_yticklabels([f"{r.pdb_id} · {short_modes.get(r.binding_mode, r.binding_mode.value)}" for r in results], fontsize=5.3, fontweight="medium", color=t.text_primary)
    ax_hm.set_xticks(np.arange(-0.5, len(SELECTIVITY_SHORT), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.35)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    ax_hm.tick_params(which="major", length=0, pad=3.5)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    ax_hm.text(-0.28, 1.07, letters[n], transform=ax_hm.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_hm.text(-0.21, 1.07, "Selectivity determinant matrix (0–100 score)", transform=ax_hm.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Panel f: Overlaid 4-Fold Selectivity Radar Fingerprint
    radar_series = [
        (f"{r.pdb_id} ({short_modes.get(r.binding_mode, r.binding_mode.value)})", p.axis_values, palette_4[i % len(palette_4)])
        for i, (r, p) in enumerate(zip(results, profs))
    ]
    _draw_selectivity_radar(ax_ov, radar_series, t, show_values=False)
    ax_ov.text(-0.08, 1.07, letters[n + 1], transform=ax_ov.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_ov.text(0.00, 1.07, "Orthogonal fold fingerprints", transform=ax_ov.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Compact legend cleanly beneath Panel f
    for i, (lbl, _, col) in enumerate(radar_series):
        lx = -0.08 + (i % 2) * 0.56
        ly = -0.10 - (i // 2) * 0.085
        ax_ov.plot([lx, lx + 0.07], [ly, ly], transform=ax_ov.transAxes, color=col, lw=1.6, clip_on=False)
        ax_ov.text(lx + 0.09, ly, lbl, transform=ax_ov.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

    if output_path is not None:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out,
            dpi=dpi,
            facecolor=t.canvas_bg,
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.08,
        )

    return fig
