"""Specialized PandaMap-style nucleic acid diagram renderers (no outer panel borders).

Provides:
- `render_pharmacophore`: LigandScout / PandaMap pharmacophore feature map
- `render_contour`: MOE-style groove wall & 3D SASA solvent-exposure contour
- `render_chord`: Circos 5'->3' nucleic acid <-> ligand moiety chord diagram
- `render_energy`: Per-atom divergent ΔE halos + per-nucleotide decomposition bar chart
"""

from __future__ import annotations

import math
from collections import defaultdict

import matplotlib.axes
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import numpy as np

from ribomap.biophysics import BiophysicalProfile, compute_biophysical_profile
from ribomap.layout import _scale_ligand_2d
from ribomap.models import (
    AnalysisResult,
    InteractionType,
    NucleotideMoiety,
)
from ribomap.themes import ColorTheme


def _strip_axes(ax: matplotlib.axes.Axes, bg: str) -> None:
    """Make axes completely borderless on clean paper canvas."""
    ax.set_facecolor(bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_panel_title(
    ax: matplotlib.axes.Axes,
    panel_letter: str,
    title: str,
    subtitle: str,
    theme: ColorTheme,
    compact: bool = False,
) -> None:
    """Nature_Figure_SKILL.md compliant panel header: 8 pt bold lowercase letter + 6-7 pt title."""
    if panel_letter:
        ax.text(
            0.012,
            0.988,
            panel_letter.lower(),
            transform=ax.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color=theme.text_primary,
            va="top",
            ha="left",
            zorder=30,
        )
        x_t = 0.068 if compact else 0.052
    else:
        x_t = 0.012
    ax.text(
        x_t,
        0.985,
        title,
        transform=ax.transAxes,
        fontsize=6.8 if compact else 7.0,
        fontweight="medium",
        color=theme.text_primary,
        va="top",
        ha="left",
        zorder=30,
    )
    if subtitle:
        ax.text(
            x_t,
            0.922 if compact else 0.935,
            subtitle,
            transform=ax.transAxes,
            fontsize=5.3 if compact else 5.8,
            color=theme.text_muted,
            va="top",
            ha="left",
            zorder=30,
        )


def _draw_2d_ligand_clean(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    pts: np.ndarray,
    theme: ColorTheme,
    bond_lw: float = 1.65,
    font_size: float = 8.4,
    mask_bg: str | None = None,
) -> None:
    """Draw a crisp publication-grade 2D ligand skeleton with heteroatom labels."""
    lig = result.ligand
    bg = mask_bg or theme.canvas_bg
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for i, j, order in lig.bonds:
        adj[i].append((j, order))
        adj[j].append((i, order))

    ring_centers = [pts[r.atom_indices].mean(axis=0) for r in lig.rings]
    for r_idx, ring in enumerate(lig.rings):
        ring_orders = []
        for k in range(len(ring.atom_indices)):
            u = ring.atom_indices[k]
            v = ring.atom_indices[(k + 1) % len(ring.atom_indices)]
            for nb, o in adj[u]:
                if nb == v:
                    ring_orders.append(o)
        if ring_orders and all(abs(o - 1.5) < 0.1 for o in ring_orders):
            rc = ring_centers[r_idx]
            rad = float(np.linalg.norm(pts[ring.atom_indices] - rc, axis=1).mean()) * 0.55
            ax.add_patch(
                mpatches.Circle(
                    (rc[0], rc[1]),
                    radius=rad,
                    facecolor="none",
                    edgecolor=theme.ligand_bond,
                    linewidth=0.95,
                    linestyle="--",
                    alpha=0.65,
                    zorder=8,
                )
            )

    for i, j, order in lig.bonds:
        p1, p2 = pts[i], pts[j]
        v = p2 - p1
        length = float(np.linalg.norm(v))
        if length < 1e-4:
            continue
        perp = np.array([-v[1], v[0]]) / length
        if order >= 2.8:
            for s_val in (-0.085, 0.0, 0.085):
                s = perp * s_val
                ax.plot([p1[0] + s[0], p2[0] + s[0]], [p1[1] + s[1], p2[1] + s[1]], color=theme.ligand_bond, lw=bond_lw * 0.85, solid_capstyle="round", zorder=9)
        elif order >= 1.8:
            parent_rc = None
            for r_idx, ring in enumerate(lig.rings):
                if i in ring.atom_indices and j in ring.atom_indices:
                    parent_rc = ring_centers[r_idx]
                    break
            if parent_rc is not None:
                mid = 0.5 * (p1 + p2)
                if float(np.dot(parent_rc - mid, perp)) < 0:
                    perp = -perp
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.ligand_bond, lw=bond_lw, solid_capstyle="round", zorder=9)
                q1 = p1 + 0.14 * v + perp * 0.105
                q2 = p2 - 0.14 * v + perp * 0.105
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=theme.ligand_bond, lw=bond_lw * 0.78, solid_capstyle="round", zorder=9)
            else:
                for s_val in (-0.056, 0.056):
                    s = perp * s_val
                    ax.plot([p1[0] + s[0], p2[0] + s[0]], [p1[1] + s[1], p2[1] + s[1]], color=theme.ligand_bond, lw=bond_lw * 0.88, solid_capstyle="round", zorder=9)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.ligand_bond, lw=bond_lw, solid_capstyle="round", zorder=9)

    for idx, atom in enumerate(lig.atoms):
        el = atom.element
        if el == "C":
            continue
        p = pts[idx]
        nbs = adj[idx]
        chg = lig.formal_charges.get(idx, 0)
        val_sum = sum(1.5 if abs(o - 1.5) < 0.1 else o for _, o in nbs)
        if el == "O":
            lbl = r"$\mathrm{O^-}$" if chg < 0 else ("OH" if len(nbs) == 1 and val_sum <= 1.1 else "O")
        elif el == "N":
            if chg > 0:
                lbl = r"$\mathrm{NH_3^+}$" if len(nbs) == 1 else r"$\mathrm{N^+}$"
            elif len(nbs) == 1 and val_sum <= 1.1:
                lbl = r"$\mathrm{NH_2}$"
            elif len(nbs) == 2 and val_sum <= 2.1:
                lbl = "NH"
            else:
                lbl = "N"
        else:
            lbl = el.capitalize()
        col = theme.atom_colors.get(el, theme.ligand_bond)
        is_short = el in ("O", "N", "P", "S", "F") and chg == 0 and lbl in ("O", "N", "P", "S", "F")
        rad = 0.19 if is_short else 0.27
        ax.add_patch(mpatches.Circle((p[0], p[1]), radius=rad, facecolor=bg, edgecolor="none", alpha=0.92, zorder=10))
        eff_fs = font_size if is_short else max(5.0, font_size * 0.92)
        ax.text(p[0], p[1], lbl, fontsize=eff_fs, fontweight="bold", color=col, ha="center", va="center", zorder=11)


def _fit_equal_limits(
    ax: matplotlib.axes.Axes,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> None:
    fig = ax.get_figure()
    pos = ax.get_position()
    box_aspect = (pos.width * fig.get_figwidth()) / max(pos.height * fig.get_figheight(), 1e-4)
    dx = xmax - xmin
    dy = ymax - ymin
    if dx / max(dy, 1e-4) < box_aspect:
        pad = 0.5 * (dy * box_aspect - dx)
        xmin, xmax = xmin - pad, xmax + pad
    else:
        pad = 0.5 * (dx / max(box_aspect, 1e-4) - dy)
        ymin, ymax = ymin - pad * 0.85, ymax + pad * 1.15
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")


def _place_callouts_around_ligand(
    pts: np.ndarray,
    requests: list[tuple[np.ndarray, str, str, str]],  # (anchor_pt, text, border_col, text_col)
    radius_out: float = 2.55,
    extra_obstacles: list[np.ndarray] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, str, str, str]]:
    """Place peripheral callout labels around ligand with zero overlap using radial repulsion."""
    if not requests:
        return []
    center = pts.mean(axis=0)
    obs_pts = np.vstack([pts] + [p.reshape(1, 2) for p in extra_obstacles]) if extra_obstacles else pts
    placed: list[list] = []
    for k, (anc, txt, bcol, tcol) in enumerate(requests):
        v = anc - center
        vn = float(np.linalg.norm(v))
        if vn < 0.35:
            ang = math.radians(90 + k * 72)
            d = np.array([math.cos(ang), math.sin(ang)])
        else:
            d = v / vn
        pos = anc + d * radius_out
        lines = txt.split("\n")
        w = max(len(l) for l in lines) * 0.145 + 0.55
        h = len(lines) * 0.38 + 0.30
        placed.append([pos, anc, txt, bcol, tcol, w, h])

    # Iterative repulsion among callout boxes & ligand + feature-node atoms
    for _ in range(140):
        for i in range(len(placed)):
            pi, _, _, _, _, wi, hi = placed[i]
            # Repel from other callouts
            for j in range(i + 1, len(placed)):
                pj, _, _, _, _, wj, hj = placed[j]
                dx, dy = pi[0] - pj[0], pi[1] - pj[1]
                ox = 0.5 * (wi + wj) + 0.38 - abs(dx)
                oy = 0.5 * (hi + hj) + 0.34 - abs(dy)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        sx = 1.0 if dx >= 0 else -1.0
                        pi[0] += sx * ox * 0.38
                        pj[0] -= sx * ox * 0.38
                    else:
                        sy = 1.0 if dy >= 0 else -1.0
                        pi[1] += sy * oy * 0.38
                        pj[1] -= sy * oy * 0.38
            # Repel from all ligand atoms & metal/water feature spheres
            diffs = pi[None, :] - obs_pts
            ox = (wi * 0.5 + 0.98) - np.abs(diffs[:, 0])
            oy = (hi * 0.5 + 0.92) - np.abs(diffs[:, 1])
            hit = (ox > 0) & (oy > 0)
            if np.any(hit):
                for idx in np.where(hit)[0]:
                    dv = diffs[idx]
                    dn = float(np.linalg.norm(dv)) + 1e-4
                    pi += (dv / dn) * min(float(ox[idx]), float(oy[idx])) * 0.48

    return [(p[0], p[1], p[2], p[3], p[4]) for p in placed]


# ═════════════════════════════════════════════════════════════════════════════
# DIAGRAM 2: NUCLEIC ACID PHARMACOPHORE FEATURE MAP (LigandScout / PandaMap)
# ═════════════════════════════════════════════════════════════════════════════
def render_pharmacophore(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    bio: BiophysicalProfile | None = None,
    panel_letter: str = "",
    compact: bool = False,
) -> None:
    """Render a LigandScout/PandaMap-style nucleic acid pharmacophore feature map."""
    _strip_axes(ax, theme.canvas_bg)
    bio = bio or compute_biophysical_profile(result)
    raw_2d = result.ligand.coords_2d
    pts = _scale_ligand_2d(raw_2d if raw_2d is not None else np.array([a.coords[:2] for a in result.ligand.atoms]), target_span=6.2)
    lig = result.ligand
    center = pts.mean(axis=0)

    _draw_panel_title(
        ax,
        panel_letter,
        f"{result.na_type.value} Pharmacophore Feature Map",
        f"{result.pdb_id} · {lig.resname}  " + r"($\pi$-stack spheres, HBD/HBA vectors, metal & charge centers)",
        theme,
        compact=compact,
    )

    callout_reqs: list[tuple[np.ndarray, str, str, str]] = []
    feature_obstacles: list[np.ndarray] = []

    # 1. Aromatic / π-Stacking Feature Spheres (or hydrophobic groove spheres when no stacking)
    stack_by_ring: dict[int, list[str]] = defaultdict(list)
    for ix in result.interactions:
        if ix.interaction_type == InteractionType.PI_STACKING and ix.ligand_ring_idx is not None:
            nt = result.nucleotides[ix.nt_uid]
            tag = "top" if ix.stacking_face.value == "above" else "bot"
            stack_by_ring[ix.ligand_ring_idx].append(f"{nt.display_label} ({tag})")

    for r_idx, nts in stack_by_ring.items():
        r_pts = pts[lig.rings[r_idx].atom_indices]
        rc = r_pts.mean(axis=0)
        rad = max(float(np.linalg.norm(r_pts - rc, axis=1).max()) + 0.42, 0.92)
        ax.add_patch(
            mpatches.Circle(
                (rc[0], rc[1]),
                radius=rad,
                facecolor=theme.hydrophobic_color,
                edgecolor=theme.stacking_above_color,
                linewidth=1.35,
                linestyle="--",
                alpha=0.18,
                zorder=2,
            )
        )
        ax.add_patch(
            mpatches.Circle(
                (rc[0], rc[1]),
                radius=rad,
                facecolor="none",
                edgecolor=theme.stacking_above_color,
                linewidth=1.25,
                linestyle="--",
                alpha=0.78,
                zorder=3,
            )
        )
        callout_reqs.append((rc, r"$\pi$-Stack" + "\n" + " · ".join(nts[:3]), theme.stacking_above_color, theme.text_primary))

    # Groove-floor hydrophobic / aromatic-wall spheres for minor-groove binders (e.g. Hoechst 33258)
    if not stack_by_ring and bio.moieties:
        for m in bio.moieties[:3]:
            if m.kind in ("aromatic", "cationic") and m.mean_buriedness >= 0.70:
                mc = pts[m.atom_indices].mean(axis=0)
                mrad = min(max(float(np.linalg.norm(pts[m.atom_indices] - mc, axis=1).max()) + 0.28, 0.75), 1.25)
                col = theme.water_bridge_color if m.kind == "cationic" else theme.hydrophobic_color
                ax.add_patch(mpatches.Circle((mc[0], mc[1]), radius=mrad, facecolor=col, edgecolor="none", alpha=0.15, zorder=2))
                ax.add_patch(mpatches.Circle((mc[0], mc[1]), radius=mrad, facecolor="none", edgecolor=col, lw=1.1, ls="--", alpha=0.65, zorder=3))
                tag = f"{m.name}\nGroove wall" if m.kind == "aromatic" else f"{m.name}\nCationic (+)"
                callout_reqs.append((mc, tag, col, theme.text_primary))

    # 2. Cationic (+) Feature Spheres
    for c_idx in bio.cationic_atoms[:2]:
        cp = pts[c_idx]
        ax.add_patch(mpatches.Circle((cp[0], cp[1]), radius=0.68, facecolor=theme.water_bridge_color, edgecolor="none", alpha=0.18, zorder=2))
        ax.text(cp[0], cp[1] + 0.78, "+", fontsize=7.0 if not compact else 6.5, fontweight="bold", color=theme.water_bridge_color, ha="center", va="center", zorder=13)

    # 3. Anionic / Metal-Chelating (−) Feature Spheres (e.g. Pyrophosphate)
    if bio.anionic_atoms:
        a_pts = pts[bio.anionic_atoms]
        ac = a_pts.mean(axis=0)
        arad = min(max(float(np.linalg.norm(a_pts - ac, axis=1).max()) + 0.35, 0.85), 1.65)
        ax.add_patch(mpatches.Circle((ac[0], ac[1]), radius=arad, facecolor=theme.metal_inner_color, edgecolor="none", alpha=0.13, zorder=2))
        ax.add_patch(mpatches.Circle((ac[0], ac[1]), radius=arad, facecolor="none", edgecolor=theme.metal_inner_color, linewidth=1.2, linestyle="--", alpha=0.65, zorder=3))
        ax.text(ac[0], ac[1] + arad + 0.25, "− −" if len(bio.anionic_atoms) >= 3 else "−", fontsize=7.0 if not compact else 6.5, fontweight="bold", color=theme.atom_colors["O"], ha="center", va="center", zorder=13)

    # 4. Directional H-Bond Feature Arrows (Green outward = Donor, Carmine inward = Acceptor!)
    def _out_dir(idx: int) -> np.ndarray:
        v = pts[idx] - center
        vn = float(np.linalg.norm(v))
        return v / vn if vn > 0.3 else np.array([0.0, 1.0])

    for l_idx, nt_lbls in bio.hbd_atoms[:4]:
        p0 = pts[l_idx]
        dv = _out_dir(l_idx)
        p_start = p0 + dv * 0.36
        p_tip = p0 + dv * 1.48
        ax.annotate(
            "",
            xy=(p_tip[0], p_tip[1]),
            xytext=(p_start[0], p_start[1]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=theme.hbond_color, lw=2.3 if not compact else 1.8),
            zorder=12,
        )
        lbl_str = " · ".join(dict.fromkeys(nt_lbls[:2]))
        callout_reqs.append((p_tip, r"HBD $\rightarrow$ " + lbl_str, theme.hbond_color, theme.text_primary))

    for l_idx, nt_lbls in bio.hba_atoms[:4]:
        p0 = pts[l_idx]
        dv = _out_dir(l_idx)
        p_tail = p0 + dv * 1.52
        p_tip = p0 + dv * 0.38
        ax.annotate(
            "",
            xy=(p_tip[0], p_tip[1]),
            xytext=(p_tail[0], p_tail[1]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=theme.atom_colors["O"], lw=1.6 if not compact else 1.25),
            zorder=12,
        )
        lbl_str = " · ".join(dict.fromkeys(nt_lbls[:2]))
        callout_reqs.append((p_tail, r"HBA $\leftarrow$ " + lbl_str, theme.atom_colors["O"], theme.text_primary))

    # 5. Metal & Water Pharmacophore Feature Nodes
    if result.metals:
        m0 = result.metals[0]
        if m0.inner_ligand_atoms:
            idxs = [lig.atom_name_to_idx[a] for a, _ in m0.inner_ligand_atoms if a in lig.atom_name_to_idx]
            anc = pts[idxs].mean(axis=0) if idxs else center
        else:
            anc = center
        dv = (anc - center) / (float(np.linalg.norm(anc - center)) + 1e-4)
        if float(np.linalg.norm(anc - center)) < 0.3:
            dv = np.array([0.0, -1.0])
        mp = anc + dv * 1.95 + np.array([0.0, 0.72])
        fc, ec = theme.metal_colors.get(m0.element, ("#F4ECF7", theme.metal_inner_color))
        ion_math = {
            "MG": r"$\mathrm{Mg^{2+}}$",
            "K": r"$\mathrm{K^+}$",
            "NA": r"$\mathrm{Na^+}$",
            "PT": r"$\mathrm{Pt^{2+}}$",
            "ZN": r"$\mathrm{Zn^{2+}}$",
            "MN": r"$\mathrm{Mn^{2+}}$",
            "CA": r"$\mathrm{Ca^{2+}}$",
        }.get(m0.element, m0.charge_label)
        ax.add_patch(mpatches.Circle((mp[0], mp[1]), radius=0.46, facecolor=fc, edgecolor=ec, lw=1.2, zorder=13))
        ax.text(mp[0], mp[1], ion_math, fontsize=6.0 if not compact else 5.2, fontweight="bold", color=ec, ha="center", va="center", zorder=14)
        feature_obstacles.append(mp)
        na_names = sorted({result.nucleotides[u].display_label for m in result.metals for u, _, _, _ in m.inner_na_atoms})
        m_txt = f"{len(result.metals)}× {ion_math}" + (f"\n{' · '.join(na_names[:3])}" if na_names else "")
        callout_reqs.append((mp, m_txt, ec, theme.text_primary))

    if result.waters:
        w0 = result.waters[0]
        l_idx = lig.atom_name_to_idx.get(w0.ligand_contacts[0][0], 0) if w0.ligand_contacts else 0
        wp = pts[l_idx] + _out_dir(l_idx) * 1.55 + np.array([0.45, -0.55])
        ax.add_patch(mpatches.Circle((wp[0], wp[1]), radius=0.36, facecolor=theme.water_fill, edgecolor=theme.water_stroke, lw=1.1, zorder=13))
        ax.text(wp[0], wp[1], "W", fontsize=6.0 if not compact else 5.2, fontweight="bold", color=theme.water_stroke, ha="center", va="center", zorder=14)
        feature_obstacles.append(wp)

    # 6. Draw Clean Ligand on top of translucent feature spheres
    _draw_2d_ligand_clean(ax, result, pts, theme, bond_lw=1.15 if not compact else 0.95, font_size=6.2 if not compact else 5.2)

    # 7. Place non-overlapping thin-leader callout boxes
    placed_c = _place_callouts_around_ligand(
        pts,
        callout_reqs,
        radius_out=1.85 if compact else 2.05,
        extra_obstacles=feature_obstacles,
    )
    xs, ys = list(pts[:, 0]), list(pts[:, 1])
    for pos, anc, txt, bcol, tcol in placed_c:
        ax.plot([anc[0], pos[0]], [anc[1], pos[1]], color=theme.panel_border, lw=0.65, zorder=4)
        ax.text(
            pos[0],
            pos[1],
            txt,
            fontsize=5.2 if compact else 6.0,
            color=tcol,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.14", facecolor=theme.canvas_bg, edgecolor=bcol, lw=0.65),
            zorder=15,
        )
        xs.extend([pos[0] - 1.2, pos[0] + 1.2])
        ys.extend([pos[1] - 0.55, pos[1] + 0.55])

    _fit_equal_limits(ax, min(xs) - 0.7, max(xs) + 0.7, min(ys) - 1.35, max(ys) + 1.65)

    # Compact borderless 5.5 pt Nature inline legend at bottom
    if not compact:
        items = [
            (0.09, theme.hbond_color, r"$\rightarrow$ H-bond donor"),
            (0.29, theme.atom_colors["O"], r"$\leftarrow$ H-bond acceptor"),
            (0.51, theme.stacking_above_color, r"$\circ$ $\pi$-intercalation"),
            (0.72, theme.metal_inner_color, r"$\bullet$ Metal / $\mathrm{PO_4^-}$"),
            (0.89, theme.water_bridge_color, r"$\bullet$ Cationic / $\mathrm{H_2O}$"),
        ]
        for x_f, col, lbl in items:
            ax.text(x_f, 0.025, lbl, transform=ax.transAxes, fontsize=5.6, fontweight="medium", color=col, ha="center", va="bottom")


# ═════════════════════════════════════════════════════════════════════════════
# DIAGRAM 3: GROOVE WALL & SOLVENT-EXPOSURE CONTOUR (MOE / PandaMap Style)
# ═════════════════════════════════════════════════════════════════════════════
def render_contour(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    bio: BiophysicalProfile | None = None,
    panel_letter: str = "",
    compact: bool = False,
) -> None:
    """Render an MOE/PandaMap-style buried groove wall & 3D SASA solvent-exposure contour."""
    _strip_axes(ax, theme.canvas_bg)
    bio = bio or compute_biophysical_profile(result)
    raw_2d = result.ligand.coords_2d
    pts = _scale_ligand_2d(raw_2d if raw_2d is not None else np.array([a.coords[:2] for a in result.ligand.atoms]), target_span=6.4)
    lig = result.ligand
    buried = bio.atom_buriedness
    center = pts.mean(axis=0)

    mean_bur = float(np.mean(buried)) * 100.0 if len(buried) else 0.0
    _draw_panel_title(
        ax,
        panel_letter,
        f"{result.na_type.value} Groove Wall & Solvent Contour",
        f"{result.pdb_id} · {lig.resname}  (Mean buriedness {mean_bur:.0f}% · 3D Shrake–Rupley SASA)",
        theme,
        compact=compact,
    )

    # 1. Solvent-exposure halos on exposed atoms (SASA > 25%)
    for idx, b_val in enumerate(buried):
        exp = 1.0 - float(b_val)
        if exp > 0.22:
            rad = 0.28 + exp * 0.62
            ax.add_patch(
                mpatches.Circle(
                    (pts[idx, 0], pts[idx, 1]),
                    radius=rad,
                    facecolor=theme.water_bridge_color,
                    edgecolor="none",
                    alpha=0.14 + 0.10 * exp,
                    zorder=2,
                )
            )
            if exp > 0.42:
                ax.add_patch(
                    mpatches.Circle(
                        (pts[idx, 0], pts[idx, 1]),
                        radius=rad,
                        facecolor="none",
                        edgecolor=theme.water_bridge_color,
                        linewidth=0.9,
                        linestyle="--",
                        alpha=0.55,
                        zorder=3,
                    )
                )

    # 2. Smooth radial MOE-style groove wall contour around ligand perimeter!
    # Sample 120 angles; compute smoothed outer boundary distance + local atom buriedness & chemistry
    n_ang = 120
    angles = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    r_raw = np.zeros(n_ang)
    b_raw = np.zeros(n_ang)
    wall_cat = np.zeros(n_ang, dtype=int)  # 0=stack/base, 1=phosphate/metal, 2=groove/sugar

    rel = pts - center
    for k, ang in enumerate(angles):
        u = np.array([math.cos(ang), math.sin(ang)])
        perp = np.array([-u[1], u[0]])
        # Find ligand atoms projecting into this angular wedge
        proj = rel @ u
        lat = np.abs(rel @ perp)
        score = proj - 0.45 * lat
        best_i = int(np.argmax(score))
        r_raw[k] = max(float(proj[best_i]) + 0.88, 1.15)
        b_raw[k] = float(buried[best_i])
        el = lig.atoms[best_i].element
        if el == "P" or lig.formal_charges.get(best_i, 0) < 0:
            wall_cat[k] = 1
        elif any(best_i in r.atom_indices for r in lig.rings):
            wall_cat[k] = 0
        else:
            wall_cat[k] = 2

    # Circular Gaussian smoothing for organic MOE-style curved walls
    kern = np.exp(-0.5 * (np.arange(-6, 7) / 2.6) ** 2)
    kern /= kern.sum()
    r_smooth = np.convolve(np.pad(r_raw, 6, mode="wrap"), kern, mode="valid")
    b_smooth = np.convolve(np.pad(b_raw, 6, mode="wrap"), kern, mode="valid")

    contour_pts = np.column_stack([
        center[0] + r_smooth * np.cos(angles),
        center[1] + r_smooth * np.sin(angles),
    ])

    # Threshold: show crisp double-layer wall wherever local buriedness >= adaptive cutoff
    bur_thresh = min(0.62, max(0.38, float(np.percentile(b_smooth, 30))))
    cat_colors = {0: theme.hydrophobic_color, 1: theme.metal_inner_color, 2: theme.hbond_color}
    for k in range(n_ang):
        k_next = (k + 1) % n_ang
        if b_smooth[k] >= bur_thresh and b_smooth[k_next] >= bur_thresh:
            col = cat_colors[int(wall_cat[k])]
            x_seg = [contour_pts[k, 0], contour_pts[k_next, 0]]
            y_seg = [contour_pts[k, 1], contour_pts[k_next, 1]]
            # Wide translucent MOE pocket wall glow + crisp outer ink rim
            ax.plot(x_seg, y_seg, color=col, lw=10.5 if not compact else 7.5, alpha=0.14, solid_capstyle="round", zorder=4)
            ax.plot(x_seg, y_seg, color=col, lw=1.75 if not compact else 1.35, alpha=0.88, solid_capstyle="round", zorder=5)

    # 3. Draw Clean 2D Ligand
    _draw_2d_ligand_clean(ax, result, pts, theme, bond_lw=1.15 if not compact else 0.95, font_size=6.2 if not compact else 5.2)

    # 4. Callout boxes for each ligand moiety showing exact buriedness % + solvent exposure!
    callout_reqs: list[tuple[np.ndarray, str, str, str]] = []
    for m in bio.moieties[:5]:
        mc = pts[m.atom_indices].mean(axis=0)
        bur_pct = int(round(m.mean_buriedness * 100))
        exp_pct = 100 - bur_pct
        if bur_pct >= 75:
            tag = f"{m.name}\n{bur_pct}% buried wall"
            col = theme.metal_inner_color if m.kind == "phosphate" else theme.hydrophobic_color
        else:
            tag = f"{m.name}\n{exp_pct}% SASA exposed"
            col = theme.water_bridge_color
        callout_reqs.append((mc, tag, col, theme.text_primary))

    placed_c = _place_callouts_around_ligand(pts, callout_reqs, radius_out=2.15 if compact else 2.35)
    xs = list(contour_pts[:, 0])
    ys = list(contour_pts[:, 1])
    for pos, anc, txt, bcol, tcol in placed_c:
        ax.plot([anc[0], pos[0]], [anc[1], pos[1]], color=bcol, lw=0.65, alpha=0.7, zorder=6)
        ax.text(
            pos[0],
            pos[1],
            txt,
            fontsize=5.2 if compact else 6.0,
            color=tcol,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.14", facecolor=theme.canvas_bg, edgecolor=bcol, lw=0.65),
            zorder=15,
        )
        xs.extend([pos[0] - 1.3, pos[0] + 1.3])
        ys.extend([pos[1] - 0.55, pos[1] + 0.55])

    _fit_equal_limits(ax, min(xs) - 0.6, max(xs) + 0.6, min(ys) - 1.25, max(ys) + 1.65)

    if not compact:
        items = [
            (0.16, theme.hydrophobic_color, r"— Base / $\pi$-stacking wall"),
            (0.47, theme.metal_inner_color, r"— Anionic $\mathrm{PO_4^-}$ / Metal wall"),
            (0.79, theme.water_bridge_color, r"$\circ$ Solvent-exposed SAR cleft"),
        ]
        for x_f, col, lbl in items:
            ax.text(x_f, 0.025, lbl, transform=ax.transAxes, fontsize=5.6, fontweight="medium", color=col, ha="center", va="bottom")


# ═════════════════════════════════════════════════════════════════════════════
# DIAGRAM 4: CIRCOS NUCLEIC ACID–LIGAND CHORD DIAGRAM (PandaMap Circos Style)
# ═════════════════════════════════════════════════════════════════════════════
def render_chord(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    bio: BiophysicalProfile | None = None,
    panel_letter: str = "",
    compact: bool = False,
) -> None:
    """Render a Circos-style chord diagram linking 5'->3' nucleotides & metals to ligand moieties."""
    _strip_axes(ax, theme.canvas_bg)
    bio = bio or compute_biophysical_profile(result)

    _draw_panel_title(
        ax,
        panel_letter,
        f"Circos {result.na_type.value}–Ligand Chord Diagram",
        f"{result.pdb_id} · {result.ligand.resname}  " + r"(5$\prime\rightarrow$3$\prime$ binding residues & ions $\leftrightarrow$ ligand moieties)",
        theme,
        compact=compact,
    )

    # Map each ligand atom index to its moiety index
    atom_to_moiety: dict[int, int] = {}
    for m_idx, m in enumerate(bio.moieties):
        for a_i in m.atom_indices:
            atom_to_moiety[a_i] = m_idx

    # Collect receptor nodes (interacting nucleotides in 5'->3' order + ligand-coordinating metals)
    rec_nodes: list[tuple[str, str, str]] = []  # (uid, display_label, color)
    for uid in result.pocket_nt_uids:
        nt = result.nucleotides[uid]
        col_map = {
            "G": theme.hbond_color,
            "A": theme.hydrophobic_color,
            "C": theme.water_bridge_color,
            "U": theme.metal_inner_color,
            "T": theme.metal_inner_color,
        }
        rec_nodes.append((uid, nt.display_label, col_map.get(nt.base_code, theme.text_secondary)))
    for m in result.metals:
        if m.inner_ligand_atoms or m.outer_ligand_bridges or result.g_tetrads:
            _, ec = theme.metal_colors.get(m.element, ("#F4ECF7", theme.metal_inner_color))
            ion_m = {
                "MG": r"$\mathrm{Mg^{2+}}$",
                "K": r"$\mathrm{K^+}$",
                "NA": r"$\mathrm{Na^+}$",
                "PT": r"$\mathrm{Pt^{2+}}$",
                "ZN": r"$\mathrm{Zn^{2+}}$",
            }.get(m.element, m.element.capitalize())
            rec_nodes.append((m.uid, f"{ion_m}{m.atom.resseq}", ec))

    # Build chord links: (rec_uid, moiety_idx, color, weight)
    ix_col_map = {
        InteractionType.HYDROGEN_BOND: theme.hbond_color,
        InteractionType.PI_STACKING: theme.stacking_above_color,
        InteractionType.METAL_INNER: theme.metal_inner_color,
        InteractionType.METAL_OUTER: theme.metal_outer_color,
        InteractionType.WATER_BRIDGE: theme.water_bridge_color,
        InteractionType.COVALENT_METAL: theme.covalent_metal_color,
        InteractionType.ELECTROSTATIC: theme.electrostatic_color,
        InteractionType.C5_METHYL: theme.hydrophobic_color,
        InteractionType.HYDROPHOBIC: theme.hydrophobic_color,
        InteractionType.CH_O_CONTACT: theme.ch_o_color,
        InteractionType.HALOGEN_BOND: theme.halogen_color,
    }
    chords: list[tuple[str, int, str, float]] = []
    seen_pair: set[tuple[str, int]] = set()
    for ix in result.interactions:
        m_idx = atom_to_moiety.get(ix.ligand_atom_idx, 0)
        if ix.nt_uid in result.nucleotides:
            key = (ix.nt_uid, m_idx)
            if key not in seen_pair:
                seen_pair.add(key)
                col = theme.sugar_2oh_active_fill if ix.moiety == NucleotideMoiety.SUGAR_2OH else ix_col_map.get(ix.interaction_type, theme.text_muted)
                w = 1.6 if ix.interaction_type in (InteractionType.HYDROGEN_BOND, InteractionType.PI_STACKING, InteractionType.METAL_INNER) else 1.0
                chords.append((ix.nt_uid, m_idx, col, w))
    for m in result.metals:
        for lig_an, _ in m.inner_ligand_atoms:
            a_idx = result.ligand.atom_name_to_idx.get(lig_an, 0)
            m_idx = atom_to_moiety.get(a_idx, 0)
            key = (m.uid, m_idx)
            if key not in seen_pair:
                seen_pair.add(key)
                chords.append((m.uid, m_idx, theme.metal_inner_color, 2.0))

    # Filter receptor nodes to those with >=1 chord (cap cleanly at 16 for legible perimeter)
    linked_recs = {c[0] for c in chords}
    rec_nodes = [r for r in rec_nodes if r[0] in linked_recs][:16]
    active_rec_set = {r[0] for r in rec_nodes}
    chords = [c for c in chords if c[0] in active_rec_set]

    # Geometry: Upper arc [205° -> -25°] clockwise for 5'->3' nucleotides; Bottom arc [-42° -> -138°] for ligand moieties
    r_out, r_in = 1.02, 0.90
    rec_angles: dict[str, tuple[float, float]] = {}
    n_rec = max(len(rec_nodes), 1)
    # Sweep clockwise from 205 deg down to -25 deg (230 deg span)
    tot_rec_deg = 226.0
    gap_rec = 2.6 if n_rec > 1 else 0.0
    seg_rec = (tot_rec_deg - gap_rec * (n_rec - 1)) / n_rec
    cur_a = 203.0
    for uid, lbl, col in rec_nodes:
        a_hi = cur_a
        a_lo = cur_a - seg_rec
        rec_angles[uid] = (a_lo, a_hi)
        cur_a = a_lo - gap_rec

        wedge = mpatches.Wedge((0.0, 0.0), r_out, a_lo, a_hi, width=r_out - r_in, facecolor=col, edgecolor=theme.canvas_bg, linewidth=1.1, alpha=0.86, zorder=8)
        ax.add_patch(wedge)
        mid_a = math.radians(0.5 * (a_lo + a_hi))
        lx, ly = (r_out + 0.14) * math.cos(mid_a), (r_out + 0.14) * math.sin(mid_a)
        ha = "left" if math.cos(mid_a) > 0.15 else ("right" if math.cos(mid_a) < -0.15 else "center")
        ax.text(lx, ly, lbl, fontsize=5.3 if compact else 6.2, fontfamily="Courier", fontweight="bold", color=theme.text_primary, ha=ha, va="center", zorder=12)

    # Bottom ligand moiety sectors (left-to-right from -136° to -44°)
    moiety_angles: dict[int, tuple[float, float]] = {}
    n_m = max(len(bio.moieties), 1)
    tot_m_deg = 98.0
    gap_m = 3.5 if n_m > 1 else 0.0
    seg_m = (tot_m_deg - gap_m * (n_m - 1)) / n_m
    m_colors = {
        "aromatic": theme.stacking_above_color,
        "phosphate": theme.metal_inner_color,
        "cationic": theme.water_bridge_color,
        "sugar": theme.electrostatic_color,
        "linker": theme.text_muted,
    }
    cur_m = -139.0
    for m_idx, m in enumerate(bio.moieties):
        a_lo = cur_m
        a_hi = cur_m + seg_m
        moiety_angles[m_idx] = (a_lo, a_hi)
        cur_m = a_hi + gap_m
        col = m_colors.get(m.kind, theme.text_secondary)
        wedge = mpatches.Wedge((0.0, 0.0), r_out, a_lo, a_hi, width=r_out - r_in, facecolor=col, edgecolor=theme.canvas_bg, linewidth=1.2, alpha=0.90, zorder=8)
        ax.add_patch(wedge)
        mid_a = math.radians(0.5 * (a_lo + a_hi))
        # Stagger bottom labels slightly radially when ligand has >= 4 moieties to prevent overlap
        r_lbl = r_out + (0.16 if (n_m <= 3 or m_idx % 2 == 0) else 0.30)
        lx, ly = r_lbl * math.cos(mid_a), r_lbl * math.sin(mid_a)
        ha = "right" if math.cos(mid_a) < -0.35 else ("left" if math.cos(mid_a) > 0.35 else "center")
        ax.text(lx, ly, m.name, fontsize=5.3 if compact else 6.2, fontweight="bold", color=col, ha=ha, va="top", zorder=12)

    # Track angular sub-slots inside each moiety sector so ribbons fan smoothly without clumping
    moiety_usage: dict[int, list[int]] = defaultdict(list)
    for idx_c, (_, m_idx, _, _) in enumerate(chords):
        moiety_usage[m_idx].append(idx_c)

    # Draw smooth quadratic Bézier chord ribbons pinched cleanly toward origin (0, 0)
    r_ch = r_in - 0.02
    for idx_c, (rec_uid, m_idx, col, w) in enumerate(chords):
        ra0, ra1 = rec_angles[rec_uid]
        # Sub-band on receptor arc
        rc_mid = 0.5 * (ra0 + ra1)
        rc_hw = min(0.38 * (ra1 - ra0), 3.6 + w * 1.2)
        p1_a = math.radians(rc_mid + rc_hw)
        p2_a = math.radians(rc_mid - rc_hw)

        # Sub-band on ligand moiety arc
        ma0, ma1 = moiety_angles[m_idx]
        slots = moiety_usage[m_idx]
        k_slot = slots.index(idx_c)
        slot_w = (ma1 - ma0) / max(len(slots), 1)
        q1_a = math.radians(ma0 + k_slot * slot_w + slot_w * 0.12)
        q2_a = math.radians(ma0 + (k_slot + 1) * slot_w - slot_w * 0.12)

        p1 = (r_ch * math.cos(p1_a), r_ch * math.sin(p1_a))
        p2 = (r_ch * math.cos(p2_a), r_ch * math.sin(p2_a))
        q1 = (r_ch * math.cos(q1_a), r_ch * math.sin(q1_a))
        q2 = (r_ch * math.cos(q2_a), r_ch * math.sin(q2_a))

        # Arc sample helper
        def _arc_pts(a_start: float, a_end: float, n_s: int = 8) -> list[tuple[float, float]]:
            return [(r_ch * math.cos(a), r_ch * math.sin(a)) for a in np.linspace(a_start, a_end, n_s)]

        verts = [p1]
        codes = [MplPath.MOVETO]
        for pt in _arc_pts(p1_a, p2_a, 6)[1:]:
            verts.append(pt)
            codes.append(MplPath.LINETO)
        verts.extend([(0.0, 0.0), q1])
        codes.extend([MplPath.CURVE3, MplPath.CURVE3])
        for pt in _arc_pts(q1_a, q2_a, 6)[1:]:
            verts.append(pt)
            codes.append(MplPath.LINETO)
        verts.extend([(0.0, 0.0), p1])
        codes.extend([MplPath.CURVE3, MplPath.CURVE3])

        patch = mpatches.PathPatch(
            MplPath(verts, codes),
            facecolor=col,
            edgecolor=col,
            linewidth=0.65,
            alpha=0.38,
            zorder=4,
        )
        ax.add_patch(patch)

    # 5' and 3' polarity cues tucked cleanly into the open side gaps below the upper arc
    ax.text(-1.02, -0.58, "5'", fontsize=6.0 if not compact else 5.3, fontweight="bold", color=theme.text_muted, ha="center", va="center")
    ax.text(1.02, -0.58, "3'", fontsize=6.0 if not compact else 5.3, fontweight="bold", color=theme.text_muted, ha="center", va="center")

    _fit_equal_limits(ax, -1.62, 1.62, -1.62, 1.62)

    if not compact:
        items = [
            (0.14, theme.hbond_color, r"$\blacksquare$ H-bond"),
            (0.32, theme.stacking_above_color, r"$\blacksquare$ $\pi$-Stacking"),
            (0.51, theme.metal_inner_color, r"$\blacksquare$ Metal / $\mathrm{PO_4^-}$"),
            (0.71, theme.water_bridge_color, r"$\blacksquare$ Water bridge"),
            (0.88, theme.hydrophobic_color, r"$\blacksquare$ C5-Me / vdW"),
        ]
        for x_f, col, lbl in items:
            ax.text(x_f, 0.022, lbl, transform=ax.transAxes, fontsize=5.6, fontweight="medium", color=col, ha="center", va="bottom")


# ═════════════════════════════════════════════════════════════════════════════
# DIAGRAM 5: ATOMIC ENERGY ATTRIBUTION (ΔE kcal/mol — PandaMap Style)
# ═════════════════════════════════════════════════════════════════════════════
def render_energy(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    bio: BiophysicalProfile | None = None,
    panel_letter: str = "",
    compact: bool = False,
) -> None:
    """Render per-atom divergent ΔE halos on the 2D ligand + ranked decomposition bars."""
    _strip_axes(ax, theme.canvas_bg)
    bio = bio or compute_biophysical_profile(result)
    eng = bio.energy

    _draw_panel_title(
        ax,
        panel_letter,
        r"Atomic Energy Attribution ($\Delta E$, kcal/mol)",
        f"{result.pdb_id} · {result.ligand.resname}  " + rf"(Est. $\Delta E_{{\mathrm{{bind}}}}$ = {eng.total_delta_e:+.1f} kcal/mol)",
        theme,
        compact=compact,
    )

    # Coordinate space: [0..16] x [0..10] fitted cleanly to axes display aspect so panel letter aligns!
    _fit_equal_limits(ax, 0.0, 16.0, 0.0, 10.2)

    # Subtle vertical hairline separator (no outer boxes!)
    ax.plot([9.65, 9.65], [0.95, 8.70], color=theme.panel_border, lw=0.6, zorder=2)

    # ── LEFT ZONE: Ligand with per-atom divergent ΔE halos ──
    raw_2d = result.ligand.coords_2d
    pts_norm = _scale_ligand_2d(
        raw_2d if raw_2d is not None else np.array([a.coords[:2] for a in result.ligand.atoms]),
        target_span=5.8,
    )
    pts_left = pts_norm + np.array([4.85, 5.05])

    span_x = float(pts_left[:, 0].max() - pts_left[:, 0].min()) if len(pts_left) > 1 else 1.0
    span_y = float(pts_left[:, 1].max() - pts_left[:, 1].min()) if len(pts_left) > 1 else 1.0
    fit_s = min(6.6 / max(span_x, 1.0), 4.8 / max(span_y, 1.0), 1.0)
    pts_left = (pts_left - pts_left.mean(axis=0)) * fit_s + np.array([4.85, 5.05])

    stab_col = theme.hbond_color
    pen_col = theme.atom_colors["O"]

    for idx, e_val in enumerate(eng.atom_energies):
        if abs(e_val) < 0.12:
            continue
        col = stab_col if e_val < 0 else pen_col
        rad = min(0.32 + abs(float(e_val)) * 0.24, 1.05)
        alpha = min(0.14 + abs(float(e_val)) * 0.08, 0.36)
        ax.add_patch(
            mpatches.Circle(
                (pts_left[idx, 0], pts_left[idx, 1]),
                radius=rad,
                facecolor=col,
                edgecolor="none",
                alpha=alpha,
                zorder=3,
            )
        )

    _draw_2d_ligand_clean(
        ax,
        result,
        pts_left,
        theme,
        bond_lw=1.10 if not compact else 0.90,
        font_size=5.8 if not compact else 5.0,
    )

    # Clean moiety energy callout summary along bottom of Left Zone
    m_sorted = sorted(bio.moieties, key=lambda m: m.delta_e)[:3]
    if m_sorted:
        xs_m = np.linspace(1.6, 8.1, len(m_sorted)) if len(m_sorted) > 1 else [4.85]
        for xm, m in zip(xs_m, m_sorted):
            col = stab_col if m.delta_e <= 0 else pen_col
            ax.text(
                xm,
                1.35,
                f"{m.name}\n{m.delta_e:+.1f} kcal/mol",
                fontsize=5.1 if compact else 5.8,
                fontweight="medium",
                color=col,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.12", facecolor=theme.canvas_bg, edgecolor=col, lw=0.6),
                zorder=14,
            )

    # ── RIGHT ZONE: Ranked Per-Nucleotide & Metal ΔE Decomposition Bars ──
    ax.text(
        10.1,
        8.92,
        "PER-RESIDUE & ION DECOMPOSITION",
        fontsize=5.2 if compact else 6.0,
        fontweight="bold",
        color=theme.text_muted,
        ha="left",
        va="center",
    )

    bars = eng.group_bars
    if bars:
        max_abs = max(max(abs(v) for _, v, _ in bars), 2.0)
        cat_col = {
            "metal": theme.metal_inner_color,
            "stack": theme.stacking_above_color,
            "hbond": theme.hbond_color,
            "sugar": theme.sugar_2oh_active_fill,
            "water": theme.water_bridge_color,
            "electrostatic": theme.electrostatic_color,
            "hydrophobic": theme.hydrophobic_color,
            "cho": theme.ch_o_color,
            "penalty": pen_col,
        }
        has_pos = any(v > 0 for _, v, _ in bars)
        zero_x = 14.25 if has_pos else 15.20
        neg_span = zero_x - 10.25
        pos_span = 15.55 - zero_x

        ys_bar = np.linspace(7.45, 1.85, len(bars))
        bar_h = min(0.44, 4.0 / max(len(bars), 1))

        ax.plot([zero_x, zero_x], [ys_bar[-1] - 0.35, ys_bar[0] + 0.45], color=theme.text_muted, lw=0.65, zorder=4)

        for (lbl, val, cat), yb in zip(bars, ys_bar):
            col = cat_col.get(cat, theme.hbond_color)
            clean_lbl = lbl.replace("π", r"$\pi$").replace("Mg²⁺", r"$\mathrm{Mg^{2+}}$").replace("K⁺", r"$\mathrm{K^+}$").replace("Na⁺", r"$\mathrm{Na^+}$").replace("PO₄⁻", r"$\mathrm{PO_4^-}$").replace("H₂O", r"$\mathrm{H_2O}$")
            ax.text(
                10.15,
                yb + bar_h * 0.72,
                clean_lbl,
                fontsize=5.1 if compact else 5.8,
                fontweight="medium",
                color=theme.text_primary,
                ha="left",
                va="bottom",
                zorder=8,
            )
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (10.15, yb - bar_h * 0.45),
                    5.45,
                    bar_h * 0.85,
                    boxstyle="round,pad=0.0,rounding_size=0.06",
                    facecolor=theme.card_bg,
                    edgecolor="none",
                    zorder=3,
                )
            )
            if val < 0:
                bw = min(abs(val) / max_abs * neg_span * 0.86, neg_span * 0.90)
                bx = zero_x - bw
                ax.add_patch(
                    mpatches.FancyBboxPatch(
                        (bx, yb - bar_h * 0.45),
                        bw,
                        bar_h * 0.85,
                        boxstyle="round,pad=0.0,rounding_size=0.06",
                        facecolor=col,
                        edgecolor="none",
                        alpha=0.88,
                        zorder=5,
                    )
                )
                ax.text(bx - 0.14, yb - 0.02, f"{val:+.1f}", fontsize=5.0 if compact else 5.6, fontweight="bold", color=col, ha="right", va="center", zorder=9)
            else:
                bw = min(abs(val) / max_abs * max(pos_span, 0.9), pos_span * 0.85)
                ax.add_patch(
                    mpatches.FancyBboxPatch(
                        (zero_x, yb - bar_h * 0.45),
                        bw,
                        bar_h * 0.85,
                        boxstyle="round,pad=0.0,rounding_size=0.06",
                        facecolor=col,
                        edgecolor="none",
                        alpha=0.88,
                        zorder=5,
                    )
                )
                ax.text(zero_x + bw + 0.12, yb - 0.02, f"{val:+.1f}", fontsize=5.0 if compact else 5.6, fontweight="bold", color=col, ha="left", va="center", zorder=9)

    if not compact:
        ax.text(4.85, 0.35, r"$\bullet$ Stabilizing hotspot ($-\Delta E$)     $\bullet$ Desolvation penalty ($+\Delta E$)", fontsize=5.6, color=theme.text_muted, ha="center", va="center")
        ax.text(12.85, 0.35, r"Empirical contact $\Delta E$ (kcal/mol)", fontsize=5.5, color=theme.text_muted, ha="center", va="center")
