"""Companion Whole-Nucleic-Acid Fold Context renderer (RNA stems, G4 stack, DNA ladders)."""

from __future__ import annotations

import math
from collections import defaultdict

import matplotlib.axes
import matplotlib.patches as mpatches
import numpy as np

from ribomap.models import AnalysisResult, BindingMode, InteractionType
from ribomap.themes import ColorTheme


def render_fold_context(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Render the mode-appropriate whole-nucleic-acid fold context diagram onto `ax` (borderless)."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
        _render_g4_elevation(ax, result, theme, panel_letter=panel_letter, compact=compact)
    elif result.binding_mode == BindingMode.DNA_INTERCALATION and result.stems:
        _render_dna_intercalation_ladder(ax, result, theme, panel_letter=panel_letter, compact=compact)
    elif (
        result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_MAJOR_GROOVE)
        and result.stems
    ):
        _render_dna_groove_ladder(ax, result, theme, panel_letter=panel_letter, compact=compact)
    else:
        _render_rna_stem_loop(ax, result, theme, panel_letter=panel_letter, compact=compact)


def _fit_equal_limits(
    ax: matplotlib.axes.Axes,
    xmin: float = 0.0,
    xmax: float = 10.0,
    ymin: float = 0.0,
    ymax: float = 10.0,
) -> None:
    """Expand xlim or ylim symmetrically to match axes display aspect so panel letters top-align."""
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
        ymin, ymax = ymin - pad * 0.55, ymax + pad * 1.45
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")


def _draw_panel_header(
    ax: matplotlib.axes.Axes,
    title: str,
    subtitle: str,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Nature_Figure_SKILL.md compliant panel header: 8 pt bold lowercase letter + 6-7 pt title."""
    clean_title = title[3:] if title.startswith("B. ") else title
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
        )
        x_t = 0.068 if compact else 0.058
    else:
        x_t = 0.012
    ax.text(
        x_t,
        0.985,
        clean_title,
        transform=ax.transAxes,
        fontsize=6.8 if compact else 7.0,
        fontweight="medium",
        color=theme.text_primary,
        va="top",
        ha="left",
    )
    if subtitle:
        ax.text(
            x_t,
            0.922 if compact else 0.935,
            subtitle,
            transform=ax.transAxes,
            fontsize=5.4 if compact else 5.8,
            color=theme.text_muted,
            va="top",
            ha="left",
        )


def _render_rna_stem_loop(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Render an algorithmic whole-RNA stem-loop secondary structure highlighting the ligand pocket."""
    _fit_equal_limits(ax, 0.0, 10.0, 0.0, 10.0)

    chain_id = next(iter(result.chain_order))
    ordered_uids = result.chain_order[chain_id]
    n_nt = len(ordered_uids)
    pocket_set = set(result.pocket_nt_uids)

    # Identify metal-contacting and 2'-OH-contacting residues for richer highlights
    o2_contact_uids = {
        ix.nt_uid for ix in result.interactions if ix.moiety.value == "sugar_2oh"
    }
    stack_uids = {
        ix.nt_uid
        for ix in result.interactions
        if ix.interaction_type == InteractionType.PI_STACKING
    }
    metal_uids = {
        ix.nt_uid
        for ix in result.interactions
        if ix.interaction_type in (InteractionType.METAL_INNER, InteractionType.METAL_OUTER)
    }

    _draw_panel_header(
        ax,
        "B. Whole-RNA Fold Context",
        f"Chain {chain_id} ({n_nt} nt · {len(result.stems)} stems · {len(result.base_pairs)} pairs)",
        theme,
        panel_letter=panel_letter,
        compact=compact,
    )

    if not result.stems:
        # Clean circular sequence arc fallback when no canonical stems exist
        _render_circular_arc_fold(ax, result, ordered_uids, theme)
        return

    # Build clean nested branching stem-loop tree layout from detected stems!
    uid_to_idx = {u: i for i, u in enumerate(ordered_uids)}

    # Build stem descriptors with span [i_start..i_end] and [j_end..j_start]
    stem_spans: list[tuple[int, int, int, int, str, list[tuple[str, str]]]] = []
    for stem in result.stems:
        idxs = [(uid_to_idx[a], uid_to_idx[b]) for a, b in stem.pairs if a in uid_to_idx and b in uid_to_idx]
        if not idxs:
            continue
        idxs.sort(key=lambda x: x[0])
        s5_start = idxs[0][0]
        s5_end = idxs[-1][0]
        s3_start = idxs[-1][1]
        s3_end = idxs[0][1]
        stem_spans.append((s5_start, s5_end, s3_start, s3_end, stem.name, stem.pairs))

    # Build stem containment tree: stem B is a child of A if A wraps B
    stem_spans.sort(key=lambda s: (s[0], -(s[3] - s[0])))
    n_stems = len(stem_spans)
    parent: list[int | None] = [None] * n_stems
    children: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_stems):
        a0, _, _, b0, _, _ = stem_spans[idx]
        best_p: int | None = None
        best_span = 10**9
        for p_idx in range(n_stems):
            if p_idx == idx:
                continue
            pa0, _, _, pb0, _, _ = stem_spans[p_idx]
            if pa0 < a0 and b0 < pb0 and (pb0 - pa0) < best_span:
                best_p = p_idx
                best_span = pb0 - pa0
        parent[idx] = best_p
        if best_p is not None:
            children[best_p].append(idx)

    roots = [i for i in range(n_stems) if parent[i] is None]

    # Layout each stem as a clean helical ribbon segment starting from root(s) at bottom-center!
    # Stems branch smoothly outward in a crisp publication secondary-structure tree (e.g. TPP Y-fold P1 -> P2/P3 left, P4/P5 right!)
    stem_geom: dict[int, dict[str, np.ndarray | float | list[tuple[np.ndarray, np.ndarray, str, str]]]] = {}
    nt_pos: dict[str, np.ndarray] = {}

    def _layout_stem_tree(
        s_idx: int,
        base_pt: np.ndarray,
        angle: float,
        depth: int,
    ) -> None:
        _, _, _, _, sname, pairs = stem_spans[s_idx]
        n_bp = len(pairs)
        step_len = 0.42
        half_w = 0.36
        d_vec = np.array([math.cos(angle), math.sin(angle)])
        perp = np.array([-d_vec[1], d_vec[0]])

        rung_coords: list[tuple[np.ndarray, np.ndarray, str, str]] = []
        for k, (u5, u3) in enumerate(pairs):
            center = base_pt + d_vec * (k * step_len)
            p5 = center + perp * half_w
            p3 = center - perp * half_w
            nt_pos[u5] = p5
            nt_pos[u3] = p3
            rung_coords.append((p5, p3, u5, u3))

        tip_center = base_pt + d_vec * ((n_bp - 1) * step_len)
        stem_geom[s_idx] = {
            "base": base_pt,
            "tip": tip_center,
            "angle": angle,
            "dir": d_vec,
            "perp": perp,
            "rungs": rung_coords,
            "name": sname,
        }

        kids = children.get(s_idx, [])
        if not kids:
            # Terminal hairpin loop arc beyond tip!
            _, s5_end, s3_start, _, _, _ = stem_spans[s_idx]
            loop_uids = ordered_uids[s5_end + 1 : s3_start]
            if loop_uids:
                r_loop = max(0.52, min(0.88, 0.34 + 0.06 * len(loop_uids)))
                loop_c = tip_center + d_vec * (r_loop + 0.12)
                for m, lu in enumerate(loop_uids):
                    frac = (m + 1) / (len(loop_uids) + 1)
                    # Sweep from +perp side around the tip to -perp side
                    a_loop = angle + math.pi * 0.72 - frac * (math.pi * 1.44)
                    nt_pos[lu] = loop_c + np.array([math.cos(a_loop), math.sin(a_loop)]) * r_loop
        elif len(kids) == 1:
            # Coaxial internal bulge / tandem stem continuation
            k_idx = kids[0]
            k_a0, _, _, k_b0, _, _ = stem_spans[k_idx]
            _, p_a1, p_b0, _, _, _ = stem_spans[s_idx]
            bulge_5 = ordered_uids[p_a1 + 1 : k_a0]
            bulge_3 = ordered_uids[k_b0 + 1 : p_b0]
            gap = max(0.75, 0.36 + 0.14 * max(len(bulge_5), len(bulge_3)))
            next_base = tip_center + d_vec * gap
            # Place bulge residues smoothly on +perp and -perp arcs
            for m, bu in enumerate(bulge_5):
                t = (m + 1) / (len(bulge_5) + 1)
                nt_pos[bu] = tip_center + d_vec * (t * gap) + perp * (half_w + 0.32 * math.sin(math.pi * t))
            for m, bu in enumerate(bulge_3):
                t = (m + 1) / (len(bulge_3) + 1)
                nt_pos[bu] = next_base - d_vec * (t * gap) - perp * (half_w + 0.32 * math.sin(math.pi * t))
            # Gentle ergonomic bend for visual beauty
            bend = 0.08 if depth % 2 == 0 else -0.08
            _layout_stem_tree(k_idx, next_base, angle + bend, depth + 1)
        else:
            # Multi-way junction (e.g. TPP riboswitch 3-way junction splitting P1 -> P2/P3 left & P4/P5 right!)
            j_radius = 1.42 + 0.16 * len(kids)
            j_center = tip_center + d_vec * (j_radius + 0.32)
            spread = min(math.pi * 0.78, 0.98 * (len(kids) - 1))
            for m, k_idx in enumerate(kids):
                frac = m / (len(kids) - 1) - 0.5
                # Reverse sign so 5'-first branch goes left (+perp) and 3'-branch goes right (-perp)
                k_ang = angle - frac * spread
                k_dir = np.array([math.cos(k_ang), math.sin(k_ang)])
                k_base = j_center + k_dir * j_radius
                _layout_stem_tree(k_idx, k_base, k_ang, depth + 1)

            # Place junction linker residues smoothly along the junction ring between stem exits
            _, p_a1, p_b0, _, _, _ = stem_spans[s_idx]
            segments: list[tuple[list[str], np.ndarray, np.ndarray]] = []
            prev_end_idx = p_a1
            prev_pt = tip_center + perp * half_w
            for k_idx in kids:
                k_a0, _, _, k_b0, _, _ = stem_spans[k_idx]
                k_g = stem_geom[k_idx]
                k_start_pt = k_g["rungs"][0][0]
                k_end_pt = k_g["rungs"][0][1]
                segs = ordered_uids[prev_end_idx + 1 : k_a0]
                if segs:
                    segments.append((segs, prev_pt, k_start_pt))
                prev_end_idx = k_b0
                prev_pt = k_end_pt
            last_segs = ordered_uids[prev_end_idx + 1 : p_b0]
            if last_segs:
                segments.append((last_segs, prev_pt, tip_center - perp * half_w))

            for seg_uids, p_start, p_end in segments:
                for m, su in enumerate(seg_uids):
                    t = (m + 1) / (len(seg_uids) + 1)
                    # Bulge slightly inward/outward around junction center
                    pt = (1 - t) * p_start + t * p_end
                    radial = pt - j_center
                    rn = float(np.linalg.norm(radial))
                    if rn > 1e-4:
                        pt = j_center + (radial / rn) * (0.72 * rn + 0.28 * j_radius)
                    nt_pos[su] = pt

    for r_i, root_idx in enumerate(roots):
        start_x = 5.0 + (r_i - 0.5 * (len(roots) - 1)) * 3.0
        _layout_stem_tree(root_idx, np.array([start_x, 1.5]), math.pi * 0.5, 0)

    # Interpolate any leftover terminal overhang residues (5'/3' dangling ends)
    for idx, uid in enumerate(ordered_uids):
        if uid not in nt_pos:
            # Find nearest placed neighbor
            placed_nbs = [(abs(idx - j), j, nt_pos[ordered_uids[j]]) for j in range(n_nt) if ordered_uids[j] in nt_pos]
            if placed_nbs:
                _, j_near, p_near = min(placed_nbs)
                step_dir = np.array([-0.28, -0.25]) if idx < j_near else np.array([0.28, -0.25])
                nt_pos[uid] = p_near + step_dir * min(abs(idx - j_near), 3)

    # Rescale & center all coordinates cleanly inside [0.85..9.15] x [1.15..8.55]
    all_pts = np.array([nt_pos[u] for u in ordered_uids if u in nt_pos], dtype=float)
    xmin, ymin = all_pts.min(axis=0)
    xmax, ymax = all_pts.max(axis=0)
    w = max(xmax - xmin, 1.0)
    h = max(ymax - ymin, 1.0)
    scale = min(7.6 / w, 6.2 / h)
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    target_cx, target_cy = 5.0, 4.55

    def _xform(p: np.ndarray) -> np.ndarray:
        return np.array([(p[0] - cx) * scale + target_cx, (p[1] - cy) * scale + target_cy])

    pos_scaled = {u: _xform(p) for u, p in nt_pos.items()}

    # 1. Draw soft ligand pocket highlight blob behind pocket nucleotides
    pocket_pts = np.array([pos_scaled[u] for u in ordered_uids if u in pocket_set and u in pos_scaled], dtype=float)
    if len(pocket_pts) >= 2:
        pc = pocket_pts.mean(axis=0)
        pr = max(0.85, float(np.linalg.norm(pocket_pts - pc, axis=1).mean()) * 1.18)
        pocket_halo = mpatches.Ellipse(
            (pc[0], pc[1]),
            width=min(pr * 2.15, 5.2),
            height=min(pr * 1.65, 3.8),
            facecolor=theme.fold_ligand_fill,
            edgecolor=theme.fold_ligand_stroke,
            linewidth=1.1,
            linestyle="--",
            alpha=0.58,
            zorder=1,
        )
        ax.add_patch(pocket_halo)
        # Ligand callout pill at pocket centroid
        ax.text(
            pc[0],
            pc[1],
            result.ligand.resname,
            fontsize=6.2 if not compact else 5.5,
            fontweight="bold",
            color=theme.fold_ligand_stroke,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.20,rounding_size=0.18",
                facecolor=theme.pill_bg,
                edgecolor=theme.fold_ligand_stroke,
                linewidth=0.85,
            ),
            zorder=9,
        )

    # 2. Draw stem base-pair rungs and stem badges (P1..Pk)
    for s_idx, g in stem_geom.items():
        rungs = g["rungs"]
        for _, _, u5, u3 in rungs:
            p5, p3 = pos_scaled[u5], pos_scaled[u3]
            ax.plot(
                [p5[0], p3[0]],
                [p5[1], p3[1]],
                color=theme.fold_stem_stroke,
                linewidth=1.0,
                alpha=0.55,
                zorder=2,
            )
        # Label stem P1..Pk slightly outside stem midpoint
        mid_r = rungs[len(rungs) // 2]
        mid_pt = 0.5 * (pos_scaled[mid_r[2]] + pos_scaled[mid_r[3]])
        perp = g["perp"]
        # Offset to whichever side is further from plot center (5.0, 4.75)
        cand1 = mid_pt + perp * 0.72
        cand2 = mid_pt - perp * 0.72
        lbl_pt = cand1 if np.linalg.norm(cand1 - np.array([5.0, 4.75])) >= np.linalg.norm(cand2 - np.array([5.0, 4.75])) else cand2
        ax.text(
            lbl_pt[0],
            lbl_pt[1],
            str(g["name"]),
            fontsize=5.8 if not compact else 5.2,
            fontweight="bold",
            color=theme.text_secondary,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor=theme.canvas_bg,
                edgecolor=theme.panel_border,
                linewidth=0.55,
            ),
            zorder=6,
        )

    # 3. Draw continuous 5' -> 3' backbone path
    bb_pts = np.array([pos_scaled[u] for u in ordered_uids if u in pos_scaled], dtype=float)
    ax.plot(
        bb_pts[:, 0],
        bb_pts[:, 1],
        color=theme.backbone_arc,
        linewidth=1.55,
        solid_capstyle="round",
        zorder=3,
    )

    # 4. Draw individual nucleotide nodes (small crisp dots; pocket residues enlarged & color-coded!)
    for idx, uid in enumerate(ordered_uids):
        if uid not in pos_scaled:
            continue
        p = pos_scaled[uid]
        nt = result.nucleotides[uid]
        in_pocket = uid in pocket_set
        if in_pocket:
            if uid in metal_uids:
                fc, ec = theme.metal_colors.get("MG", (theme.fold_contact_fill, theme.metal_inner_color))
            elif uid in stack_uids:
                fc, ec = theme.fold_ligand_fill, theme.stacking_above_color
            elif uid in o2_contact_uids:
                fc, ec = theme.sugar_2oh_passive_fill, theme.sugar_2oh_active_stroke
            else:
                fc, ec = theme.fold_contact_fill, theme.fold_contact_stroke
            rad = 0.18
            circ = mpatches.Circle((p[0], p[1]), radius=rad, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=7)
            ax.add_patch(circ)
            ax.text(p[0], p[1], nt.base_code, fontsize=5.0, fontfamily="Courier", fontweight="bold", color=theme.text_primary, ha="center", va="center", zorder=8)
        else:
            circ = mpatches.Circle(
                (p[0], p[1]),
                radius=0.115,
                facecolor=theme.fold_stem_fill,
                edgecolor=theme.fold_stem_stroke,
                linewidth=0.55,
                zorder=5,
            )
            ax.add_patch(circ)

    # 5' and 3' end labels
    if ordered_uids[0] in pos_scaled:
        p0 = pos_scaled[ordered_uids[0]]
        ax.text(p0[0] - 0.38, p0[1] - 0.25, "5'", fontsize=6.2, fontweight="bold", color=theme.text_primary, ha="center", va="center", zorder=9)
    if ordered_uids[-1] in pos_scaled:
        pe = pos_scaled[ordered_uids[-1]]
        ax.text(pe[0] + 0.38, pe[1] - 0.25, "3'", fontsize=6.2, fontweight="bold", color=theme.text_primary, ha="center", va="center", zorder=9)

    # Mini fold key at bottom
    _draw_fold_footer(
        ax,
        [
            ("Pocket H-bond", theme.fold_contact_fill, theme.fold_contact_stroke),
            ("2'-OH", theme.sugar_2oh_passive_fill, theme.sugar_2oh_active_stroke),
            (r"$\pi$-Stack", theme.fold_ligand_fill, theme.stacking_above_color),
            (r"$\mathrm{Mg^{2+}}$ shell", theme.metal_colors["MG"][0], theme.metal_colors["MG"][1]),
        ],
        theme,
    )


def _render_circular_arc_fold(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    ordered_uids: list[str],
    theme: ColorTheme,
) -> None:
    """Clean fallback circular arc diagram if an RNA fragment lacks multi-bp stems."""
    pocket_set = set(result.pocket_nt_uids)
    n = len(ordered_uids)
    cx, cy, rad = 5.0, 4.7, 3.0
    angles = np.linspace(math.radians(240), math.radians(-60), max(n, 1))
    pos = {u: np.array([cx + rad * math.cos(a), cy + rad * math.sin(a)]) for u, a in zip(ordered_uids, angles)}
    pts = np.array([pos[u] for u in ordered_uids])
    ax.plot(pts[:, 0], pts[:, 1], color=theme.backbone_arc, linewidth=1.6, zorder=2)
    for bp in result.base_pairs:
        if bp.nt1_uid in pos and bp.nt2_uid in pos:
            p1, p2 = pos[bp.nt1_uid], pos[bp.nt2_uid]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=theme.fold_stem_stroke, linewidth=0.9, alpha=0.5, zorder=1)
    for u in ordered_uids:
        p = pos[u]
        in_p = u in pocket_set
        c = mpatches.Circle(
            (p[0], p[1]),
            radius=0.22 if in_p else 0.12,
            facecolor=theme.fold_contact_fill if in_p else theme.fold_stem_fill,
            edgecolor=theme.fold_contact_stroke if in_p else theme.fold_stem_stroke,
            linewidth=1.2 if in_p else 0.7,
            zorder=5,
        )
        ax.add_patch(c)


def _render_g4_elevation(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Render 3D-perspective stacked G-Tetrad elevation + central K+/Na+ channel + ligand."""
    _fit_equal_limits(ax, 0.0, 10.0, 0.0, 10.0)

    lig_c = result.ligand.centroid
    closest_tet = min(result.g_tetrads, key=lambda t: float(np.linalg.norm(t.centroid - lig_c)))
    n_tet = closest_tet.normal.astype(float)
    n_tet = n_tet / (float(np.linalg.norm(n_tet)) + 1e-8)
    if float(np.dot(lig_c - closest_tet.centroid, n_tet)) < 0:
        n_tet = -n_tet

    tet_with_z = [
        (float(np.dot(t.centroid - lig_c, n_tet)), t) for t in result.g_tetrads
    ]
    lower_tetrads = [t for z, t in sorted(tet_with_z, key=lambda x: x[0]) if z <= 0.5]
    upper_tetrads = [t for z, t in sorted(tet_with_z, key=lambda x: x[0]) if z > 0.5]
    is_dimer_sandwich = bool(lower_tetrads) and bool(upper_tetrads)

    n_t = len(result.g_tetrads)
    channel_ions = [m for m in result.metals if m.element in ("K", "NA", "NH4", "TL", "SR", "BA")]
    n_ions = len(channel_ions)
    if is_dimer_sandwich:
        sub_txt = (
            f"{n_t}-Tetrad dimer ({len(lower_tetrads)}+{len(upper_tetrads)}) · "
            f"{n_ions} channel ion{'s' if n_ions != 1 else ''} · Interface sandwich"
        )
    else:
        sub_txt = f"{n_t}-Tetrad stack · {n_ions} central channel ion{'s' if n_ions != 1 else ''} · End-stacking"
    _draw_panel_header(
        ax,
        "B. G-Quadruplex Elevation",
        sub_txt,
        theme,
        panel_letter=panel_letter,
        compact=compact,
    )

    pocket_set = set(result.pocket_nt_uids)

    def _draw_tetrad_stack(
        stack_tets: list,
        y_vals: np.ndarray,
        dx_front: float,
        dx_back: float,
        dy_tilt: float,
        box_w: float,
        box_h: float,
        font_sz: float,
        tier_offset: int,
        sym_style: bool,
        z_base: int,
    ) -> list[list[np.ndarray]]:
        corners_all: list[list[np.ndarray]] = []
        for idx_s, (tet, yc) in enumerate(zip(stack_tets, y_vals)):
            verts = [
                np.array([5.0 - dx_front, yc - dy_tilt]),
                np.array([5.0 + dx_front - 0.30, yc - dy_tilt - 0.05]),
                np.array([5.0 + dx_back + 0.30, yc + dy_tilt]),
                np.array([5.0 - dx_back, yc + dy_tilt + 0.05]),
            ]
            corners_all.append(verts)
            is_face = (idx_s == len(stack_tets) - 1 and not sym_style) or (idx_s == 0 and sym_style)
            poly = mpatches.Polygon(
                verts,
                closed=True,
                facecolor=theme.g_quartet_fill,
                edgecolor=theme.g_quartet_stroke,
                linewidth=1.35 if not sym_style else 1.15,
                linestyle="-" if not sym_style else "--",
                alpha=0.88 if is_face else 0.68,
                zorder=z_base + idx_s * 4,
            )
            ax.add_patch(poly)
            ax.text(
                1.18,
                yc,
                f"T{tier_offset + idx_s + 1}" + ("*" if sym_style else "") if is_dimer_sandwich else f"Tetrad {tier_offset + idx_s + 1}",
                fontsize=5.4 if is_dimer_sandwich else 5.8,
                fontweight="bold",
                color=theme.text_secondary,
                ha="center",
                va="center",
                zorder=20,
            )
            for k, uid in enumerate(tet.nucleotide_uids[:4]):
                pt = verts[k]
                nt = result.nucleotides[uid]
                in_p = uid in pocket_set
                box = mpatches.FancyBboxPatch(
                    (pt[0] - 0.5 * box_w, pt[1] - 0.5 * box_h),
                    box_w,
                    box_h,
                    boxstyle="round,pad=0.03,rounding_size=0.11",
                    facecolor=theme.base_fill["G"] if not in_p else theme.fold_contact_fill,
                    edgecolor=theme.base_stroke["G"] if not in_p else theme.fold_contact_stroke,
                    linewidth=0.90 if in_p else 0.70,
                    zorder=z_base + 2 + idx_s * 4,
                )
                ax.add_patch(box)
                ax.text(
                    pt[0],
                    pt[1],
                    nt.display_label,
                    fontsize=font_sz,
                    fontfamily="Courier",
                    fontweight="bold",
                    color=theme.base_text["G"] if not in_p else theme.text_primary,
                    ha="center",
                    va="center",
                    zorder=z_base + 3 + idx_s * 4,
                )

        if len(corners_all) >= 2:
            for corner_k in range(4):
                xs = [corners_all[t][corner_k][0] for t in range(len(corners_all))]
                ys = [corners_all[t][corner_k][1] for t in range(len(corners_all))]
                ax.plot(xs, ys, color=theme.backbone_arc, linewidth=1.05, linestyle="-" if not sym_style else "--", alpha=0.62, zorder=2)

        # Draw central channel ions strictly between consecutive tetrads within THIS G4 unit
        for k in range(len(stack_tets) - 1):
            ymid = 0.5 * (y_vals[k] + y_vals[k + 1])
            shared = set(stack_tets[k].channel_ions) & set(stack_tets[k + 1].channel_ions)
            ion = next((m for m in channel_ions if m.uid in shared), None)
            if ion is None and channel_ions:
                ion = channel_ions[min(k, len(channel_ions) - 1)]
            if ion is None:
                continue
            fc, ec = theme.metal_colors.get(ion.element, ("#ECF7FA", "#3C5488"))
            ax.plot([5.0, 5.0], [y_vals[k], y_vals[k + 1]], color=ec, linewidth=0.85, linestyle=":", zorder=z_base + 14)
            hx = mpatches.RegularPolygon(
                (5.0, ymid),
                numVertices=6,
                radius=0.28 if is_dimer_sandwich else 0.38,
                orientation=math.pi / 6,
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.95,
                zorder=z_base + 16,
            )
            ax.add_patch(hx)
            ax.text(
                5.0,
                ymid,
                r"$\mathrm{K^+}$" if ion.element == "K" else ion.charge_label,
                fontsize=5.0 if is_dimer_sandwich else 5.8,
                fontweight="bold",
                color=ec,
                ha="center",
                va="center",
                zorder=z_base + 17,
            )
        return corners_all

    if is_dimer_sandwich:
        # Biological G4 dimer sandwich (e.g. 3CE5 BIOMOLECULE 1): lower ASU G4 + sandwiched ligand + upper sym-mate G4
        y_low = np.linspace(1.30, 3.45, len(lower_tetrads))
        y_high = np.linspace(6.05, 8.20, len(upper_tetrads))
        _draw_tetrad_stack(
            lower_tetrads, y_low, dx_front=1.78, dx_back=1.48, dy_tilt=0.22,
            box_w=0.98, box_h=0.34, font_sz=4.9, tier_offset=0, sym_style=False, z_base=3,
        )
        _draw_tetrad_stack(
            upper_tetrads, y_high, dx_front=1.78, dx_back=1.48, dy_tilt=0.22,
            box_w=1.06, box_h=0.34, font_sz=4.8, tier_offset=len(lower_tetrads), sym_style=True, z_base=20,
        )

        # Sandwiched ligand aromatic slab cleanly between lower ASU G4 and upper capping sym-mate G4!
        mid_y = 4.75
        slab = mpatches.FancyBboxPatch(
            (2.35, mid_y - 0.30),
            5.30,
            0.60,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=theme.fold_ligand_fill,
            edgecolor=theme.fold_ligand_stroke,
            linewidth=1.15,
            zorder=38,
        )
        ax.add_patch(slab)
        ax.text(
            5.0,
            mid_y,
            f"{result.ligand.resname}  (Dimeric Interface Sandwich)",
            fontsize=5.7,
            fontweight="bold",
            color=theme.fold_ligand_stroke,
            ha="center",
            va="center",
            zorder=39,
        )

        # Lower π-stacking arrows to ASU G-tetrad + upper capping-loop arrows to sym-mate G4!
        for x_arr in (3.95, 5.0, 6.05):
            ax.annotate(
                "",
                xy=(x_arr, float(y_low[-1]) + 0.34),
                xytext=(x_arr, mid_y - 0.34),
                arrowprops=dict(arrowstyle="<->", color=theme.stacking_above_color, lw=0.85, ls="--", mutation_scale=6.8),
                zorder=36,
            )
            ax.annotate(
                "",
                xy=(x_arr, float(y_high[0]) - 0.34),
                xytext=(x_arr, mid_y + 0.34),
                arrowprops=dict(arrowstyle="<->", color=theme.stacking_below_color, lw=0.85, ls="--", mutation_scale=6.8),
                zorder=36,
            )
        ax.text(
            7.82,
            0.5 * (float(y_low[-1]) + mid_y),
            r"$\pi$-Stack" + "\n~3.4 Å",
            fontsize=5.1,
            fontweight="bold",
            color=theme.stacking_above_color,
            ha="left",
            va="center",
            zorder=40,
        )
        ax.text(
            7.82,
            0.5 * (mid_y + float(y_high[0])),
            "Sym Cap\n(T-A*)",
            fontsize=5.1,
            fontweight="bold",
            color=theme.stacking_below_color,
            ha="left",
            va="center",
            zorder=40,
        )
        ax.text(8.95, float(y_low[len(y_low) // 2]), "ASU\nG4", fontsize=5.1, fontweight="bold", color=theme.text_muted, ha="center", va="center")
        ax.text(8.95, float(y_high[len(y_high) // 2]), "Sym*\nG4", fontsize=5.1, fontweight="bold", color=theme.text_muted, ha="center", va="center")

        tetrads = lower_tetrads + upper_tetrads
    else:
        tetrads = lower_tetrads if lower_tetrads else upper_tetrads
        y_levels = np.linspace(2.05, 6.15, max(len(tetrads), 1))
        if len(tetrads) == 1:
            y_levels = np.array([4.3])

        _draw_tetrad_stack(
            tetrads, y_levels, dx_front=1.85, dx_back=1.55, dy_tilt=0.48,
            box_w=1.08, box_h=0.48, font_sz=5.5, tier_offset=0, sym_style=False, z_base=3,
        )

        if len(tetrads) >= 2:
            # Propeller TTA loop arc on right edge
            y_bot_t, y_top_t = float(y_levels[0]), float(y_levels[-1])
            loop_arc = mpatches.FancyArrowPatch(
                (7.42, y_top_t),
                (7.42, y_bot_t),
                connectionstyle="arc3,rad=-0.42",
                arrowstyle="-|>,head_length=3.5,head_width=2.2",
                color=theme.water_bridge_color,
                linewidth=1.1,
                linestyle="--",
                zorder=15,
            )
            ax.add_patch(loop_arc)
            ax.text(
                8.75,
                0.5 * (y_bot_t + y_top_t),
                "TTA Loop",
                fontsize=5.4,
                fontfamily="Courier",
                fontweight="bold",
                color=theme.water_bridge_color,
                ha="center",
                va="center",
                rotation=90,
                zorder=16,
            )

        # End-stacked ligand aromatic slab directly atop the highest tetrad!
        top_y = float(y_levels[-1]) + 1.75
        slab = mpatches.FancyBboxPatch(
            (2.45, top_y - 0.34),
            5.10,
            0.68,
            boxstyle="round,pad=0.05,rounding_size=0.20",
            facecolor=theme.fold_ligand_fill,
            edgecolor=theme.fold_ligand_stroke,
            linewidth=1.15,
            zorder=22,
        )
        ax.add_patch(slab)
        ax.text(
            5.0,
            top_y,
            f"{result.ligand.resname}  (End-Stacked Planar Core)",
            fontsize=6.0,
            fontweight="bold",
            color=theme.fold_ligand_stroke,
            ha="center",
            va="center",
            zorder=23,
        )

        # Vertical π-stacking indicator arrows between ligand slab and top G-tetrad
        y_arr_bot = float(y_levels[-1]) + 0.56
        y_arr_top = top_y - 0.38
        for x_arr in (3.85, 5.0, 6.15):
            ax.annotate(
                "",
                xy=(x_arr, y_arr_bot),
                xytext=(x_arr, y_arr_top),
                arrowprops=dict(
                    arrowstyle="<->",
                    color=theme.stacking_above_color,
                    lw=0.9,
                    ls="--",
                    mutation_scale=7.5,
                ),
                zorder=21,
            )
        ax.text(
            7.85,
            0.5 * (y_arr_bot + y_arr_top),
            r"$\pi$-Stack" + "\n~3.4 Å",
            fontsize=5.5,
            fontweight="bold",
            color=theme.stacking_above_color,
            ha="left",
            va="center",
            zorder=22,
        )

    # Highlight flanking loop / symmetry-cap residues
    tet_uid_set = {u for t in tetrads for u in t.nucleotide_uids}
    loop_pocket = [result.nucleotides[u].display_label for u in result.pocket_nt_uids if u not in tet_uid_set]
    if loop_pocket:
        ax.text(
            5.0,
            0.48 if is_dimer_sandwich else 0.72,
            f"Loop / Cap Contacts: {', '.join(loop_pocket)}",
            fontsize=5.3 if is_dimer_sandwich else 5.6,
            fontfamily="Courier",
            color=theme.text_secondary,
            ha="center",
            va="center",
            zorder=25,
        )


def _render_dna_intercalation_ladder(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Render an unwound dsDNA ladder with true proportional step rise highlighting the >6 Å cavity."""
    _fit_equal_limits(ax, 0.0, 10.0, 0.0, 10.0)

    stem = result.stems[0]
    pairs = stem.pairs
    rises = stem.rise_values
    site = result.intercalation_sites[0] if result.intercalation_sites else None

    _draw_panel_header(
        ax,
        "B. Intercalation Ladder & Rise",
        f"dsDNA ({len(pairs)} bp · max step rise {max(rises, default=3.4):.2f} Å vs 3.4 Å B-DNA)",
        theme,
        panel_letter=panel_letter,
        compact=compact,
    )

    # Compute cumulative vertical heights proportional to true base-pair step rises!
    raw_y = [0.0]
    for r in rises:
        raw_y.append(raw_y[-1] + max(r, 2.6))
    total_h = max(raw_y[-1], 1.0)
    y_coords = [7.75 - (y / total_h) * 6.05 for y in raw_y]

    pocket_set = set(result.pocket_nt_uids)
    x_left, x_right = 3.25, 6.75

    # Draw 5'->3' and 3'<-5' sugar-phosphate backbone rails
    ax.plot([x_left, x_left], [y_coords[0] + 0.35, y_coords[-1] - 0.35], color=theme.backbone_arc, lw=1.4, zorder=2)
    ax.plot([x_right, x_right], [y_coords[0] + 0.35, y_coords[-1] - 0.35], color=theme.backbone_arc, lw=1.4, zorder=2)
    ax.text(x_left, y_coords[0] + 0.56, "5'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_left, y_coords[-1] - 0.62, "3'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_right, y_coords[0] + 0.56, "3'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_right, y_coords[-1] - 0.62, "5'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")

    # Draw base-pair rungs and nucleotide tiles
    for k, (u1, u2) in enumerate(pairs):
        yk = y_coords[k]
        nt1, nt2 = result.nucleotides[u1], result.nucleotides[u2]
        n_lines = 3 if {nt1.base_code, nt2.base_code} == {"G", "C"} else 2
        offsets = np.linspace(-0.07, 0.07, n_lines)
        for dy in offsets:
            ax.plot([x_left + 0.72, x_right - 0.72], [yk + dy, yk + dy], color=theme.fold_stem_stroke, lw=0.75, alpha=0.55, zorder=2)

        for x_pos, nt, uid in ((x_left, nt1, u1), (x_right, nt2, u2)):
            in_p = uid in pocket_set
            fc = theme.base_fill.get(nt.base_code, theme.fold_stem_fill)
            ec = theme.fold_contact_stroke if in_p else theme.base_stroke.get(nt.base_code, theme.fold_stem_stroke)
            box = mpatches.FancyBboxPatch(
                (x_pos - 0.68, yk - 0.25),
                1.36,
                0.50,
                boxstyle="round,pad=0.03,rounding_size=0.14",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.1 if in_p else 0.75,
                zorder=5,
            )
            ax.add_patch(box)
            ax.text(
                x_pos,
                yk,
                nt.short_label,
                fontsize=5.8,
                fontfamily="Courier",
                fontweight="bold",
                color=theme.base_text.get(nt.base_code, theme.text_primary),
                ha="center",
                va="center",
                zorder=6,
            )

        if k < len(rises):
            r_val = rises[k]
            y_next = y_coords[k + 1]
            ymid = 0.5 * (yk + y_next)
            is_cavity = r_val > 5.6
            if is_cavity:
                slab = mpatches.FancyBboxPatch(
                    (3.45, ymid - 0.28),
                    3.10,
                    0.56,
                    boxstyle="round,pad=0.04,rounding_size=0.16",
                    facecolor=theme.fold_ligand_fill,
                    edgecolor=theme.fold_ligand_stroke,
                    linewidth=1.15,
                    zorder=8,
                )
                ax.add_patch(slab)
                ax.text(
                    5.0,
                    ymid,
                    f"{result.ligand.resname} Chromophore",
                    fontsize=5.8,
                    fontweight="bold",
                    color=theme.fold_ligand_stroke,
                    ha="center",
                    va="center",
                    zorder=9,
                )
                ax.annotate(
                    "",
                    xy=(8.10, yk - 0.08),
                    xytext=(8.10, y_next + 0.08),
                    arrowprops=dict(arrowstyle="<->", color=theme.stacking_above_color, lw=1.0),
                    zorder=9,
                )
                ax.text(
                    8.30,
                    ymid,
                    f"{r_val:.2f} Å\n(Unwound)",
                    fontsize=5.5,
                    fontweight="bold",
                    color=theme.stacking_above_color,
                    ha="left",
                    va="center",
                )
            else:
                ax.text(
                    8.15,
                    ymid,
                    f"{r_val:.1f} Å",
                    fontsize=5.3,
                    color=theme.text_muted,
                    ha="left",
                    va="center",
                )

    _draw_fold_footer(
        ax,
        [
            ("Intercalator", theme.fold_ligand_fill, theme.fold_ligand_stroke),
            ("Pocket Base", theme.fold_contact_fill, theme.fold_contact_stroke),
        ],
        theme,
    )


def _render_dna_groove_ladder(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    theme: ColorTheme,
    panel_letter: str = "b",
    compact: bool = False,
) -> None:
    """Render an unrolled B-DNA duplex ladder showing groove occupancy & H-bond contacts."""
    _fit_equal_limits(ax, 0.0, 10.0, 0.0, 10.0)

    stem = result.stems[0]
    pairs = stem.pairs
    n_bp = len(pairs)
    groove_lbl = "Minor Groove" if result.binding_mode == BindingMode.DNA_MINOR_GROOVE else "Major Groove"

    _draw_panel_header(
        ax,
        f"B. B-DNA {groove_lbl} Context",
        f"Antiparallel duplex ({n_bp} bp · {len(result.pocket_nt_uids)} groove contacts)",
        theme,
        panel_letter=panel_letter,
        compact=compact,
    )

    y_coords = np.linspace(7.85, 1.50, max(n_bp, 1))
    x_left, x_right = 2.65, 7.35
    pocket_set = set(result.pocket_nt_uids)
    hb_set = {
        ix.nt_uid
        for ix in result.interactions
        if ix.interaction_type == InteractionType.HYDROGEN_BOND
    }

    # Sugar-phosphate rails
    ax.plot([x_left, x_left], [y_coords[0] + 0.3, y_coords[-1] - 0.3], color=theme.backbone_arc, lw=1.35, zorder=2)
    ax.plot([x_right, x_right], [y_coords[0] + 0.3, y_coords[-1] - 0.3], color=theme.backbone_arc, lw=1.35, zorder=2)
    ax.text(x_left, y_coords[0] + 0.48, "5'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_left, y_coords[-1] - 0.50, "3'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_right, y_coords[0] + 0.48, "3'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")
    ax.text(x_right, y_coords[-1] - 0.50, "5'", fontsize=6.0, fontweight="bold", color=theme.text_primary, ha="center")

    # Find vertical span occupied by the groove-binding ligand
    occ_indices = [k for k, (u1, u2) in enumerate(pairs) if (u1 in pocket_set or u2 in pocket_set)]
    if occ_indices:
        y_top_g = float(y_coords[min(occ_indices)]) + 0.25
        y_bot_g = float(y_coords[max(occ_indices)]) - 0.25
        capsule = mpatches.FancyBboxPatch(
            (4.15, y_bot_g),
            1.70,
            max(y_top_g - y_bot_g, 0.8),
            boxstyle="round,pad=0.05,rounding_size=0.45",
            facecolor=theme.fold_ligand_fill,
            edgecolor=theme.fold_ligand_stroke,
            linewidth=1.1,
            alpha=0.88,
            zorder=6,
        )
        ax.add_patch(capsule)
        ax.text(
            5.0,
            0.5 * (y_top_g + y_bot_g),
            f"{result.ligand.resname}\n({groove_lbl})",
            fontsize=5.8,
            fontweight="bold",
            color=theme.fold_ligand_stroke,
            ha="center",
            va="center",
            rotation=90 if (y_top_g - y_bot_g) > 2.2 else 0,
            zorder=8,
        )

    for k, (u1, u2) in enumerate(pairs):
        yk = float(y_coords[k])
        nt1, nt2 = result.nucleotides[u1], result.nucleotides[u2]
        is_at = {nt1.base_code, nt2.base_code} == {"A", "T"}
        ax.plot(
            [x_left + 0.65, x_right - 0.65],
            [yk, yk],
            color=theme.fold_stem_stroke,
            lw=0.75,
            linestyle=":" if is_at else "-",
            alpha=0.45,
            zorder=2,
        )

        for x_pos, nt, uid, side in ((x_left, nt1, u1, -1), (x_right, nt2, u2, 1)):
            in_p = uid in pocket_set
            has_hb = uid in hb_set
            fc = theme.base_fill.get(nt.base_code, theme.fold_stem_fill)
            ec = (
                theme.hbond_color
                if has_hb
                else (theme.fold_contact_stroke if in_p else theme.base_stroke.get(nt.base_code, theme.fold_stem_stroke))
            )
            box = mpatches.FancyBboxPatch(
                (x_pos - 0.62, yk - 0.21),
                1.24,
                0.42,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.1 if has_hb else (0.9 if in_p else 0.65),
                zorder=5,
            )
            ax.add_patch(box)
            ax.text(
                x_pos,
                yk,
                nt.short_label,
                fontsize=5.4,
                fontfamily="Courier",
                fontweight="bold",
                color=theme.base_text.get(nt.base_code, theme.text_primary),
                ha="center",
                va="center",
                zorder=6,
            )
            if has_hb:
                x_edge = x_pos + (0.64 if side == -1 else -0.64)
                x_cap = 4.12 if side == -1 else 5.88
                ax.plot([x_edge, x_cap], [yk, yk], color=theme.hbond_color, lw=1.05, linestyle="--", zorder=7)

    _draw_fold_footer(
        ax,
        [
            ("H-Bond Contact", theme.base_fill["T"], theme.hbond_color),
            ("Groove Floor", theme.fold_contact_fill, theme.fold_contact_stroke),
            (result.ligand.resname, theme.fold_ligand_fill, theme.fold_ligand_stroke),
        ],
        theme,
    )


def _draw_fold_footer(
    ax: matplotlib.axes.Axes,
    items: list[tuple[str, str, str]],
    theme: ColorTheme,
) -> None:
    """Draw a sleek compact 5.4 pt Nature-spec legend strip along the bottom edge."""
    n = len(items)
    if n == 0:
        return
    xs = np.linspace(1.3, 8.7, n) if n > 1 else [5.0]
    y = 0.45
    for x, (label, fc, ec) in zip(xs, items):
        ax.add_patch(
            mpatches.Circle((x - 0.42, y), radius=0.12, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=10)
        )
        ax.text(x - 0.22, y, label, fontsize=5.3, color=theme.text_secondary, ha="left", va="center", zorder=10)
