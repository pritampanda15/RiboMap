"""3-View Orthographic Pocket Atlas (`--diagrams atlas`) + Synchronized 3-Axis Crosshair HTML.

CAD-style pure-NumPy/Matplotlib architectural blueprint for nucleic acid–ligand pockets:
- Panel a: Bathymetric XY Plan View (1.5 Å depth terraces + limestone/obsidian slab + Base/2'-OH/PO4- tint)
- Panel b: 1:1 Å-Locked YZ Transverse Elevation (shared Y axis with Panel a)
- Panel c: 1:1 Å-Locked XZ Longitudinal Elevation (shared X axis with Panel a)
- Panel d: Quantitative Nucleic Acid Pocket Telemetry Card
"""

from __future__ import annotations

import base64
import io
import json
import math
import pathlib
from typing import Any

import matplotlib
import matplotlib.axes
import matplotlib.figure
import matplotlib.patches as mpatches
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ribomap.models import AnalysisResult, BindingMode, InteractionType, NucleotideMoiety
from ribomap.themes import ColorTheme, get_theme
from ribomap.volumetric import (
    CHEM_BASE,
    CHEM_PHOSPHATE,
    CHEM_SUGAR,
    OrthoProjection,
    PocketVolume,
    compute_pocket_volume,
)


def _hex_to_rgb01(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=float) / 255.0


def _compose_bathymetric_rgba(
    proj: OrthoProjection,
    is_dark: bool = False,
    mineral_tint: bool = True,
) -> np.ndarray:
    """Compose a publication-grade Limestone (light) or Obsidian (dark) bathymetric terrain image."""
    nv, nu = proj.depth_map.shape
    rgba = np.zeros((nv, nu, 4), dtype=float)

    if not is_dark:
        # Warm architectural Limestone bathymetry (shallow ivory -> sandstone -> slate umbra)
        bg_sky = _hex_to_rgb01("#FAF9F6")
        c_shallow = _hex_to_rgb01("#F3EFE6")
        c_mid = _hex_to_rgb01("#DFD8C8")
        c_deep = _hex_to_rgb01("#ABA69C")
        c_cut = _hex_to_rgb01("#E6E2D8")
        tint_base = _hex_to_rgb01("#3C5488")   # NPG slate-navy (nucleobase)
        tint_sugar = _hex_to_rgb01("#00A087")  # NPG emerald-teal (ribose / 2'-OH)
        tint_phos = _hex_to_rgb01("#E64B35")   # NPG vermilion-coral (anionic PO4-)
        tint_strength = (0.06, 0.17, 0.19) if mineral_tint else (0.0, 0.0, 0.0)
    else:
        # Deep Obsidian engineering slab (elevated graphite -> slate -> deep midnight)
        bg_sky = _hex_to_rgb01("#11151B")
        c_shallow = _hex_to_rgb01("#313A47")
        c_mid = _hex_to_rgb01("#232A35")
        c_deep = _hex_to_rgb01("#151A22")
        c_cut = _hex_to_rgb01("#394352")
        tint_base = _hex_to_rgb01("#8FA7D4")
        tint_sugar = _hex_to_rgb01("#49B68E")
        tint_phos = _hex_to_rgb01("#E08B53")
        tint_strength = (0.09, 0.19, 0.21) if mineral_tint else (0.0, 0.0, 0.0)

    rgba[:, :, :3] = bg_sky
    rgba[:, :, 3] = 1.0

    valid = ~np.isnan(proj.depth_map)
    if not np.any(valid):
        return rgba

    # Normalize exposed bathymetric depth cleanly relative to cut plane (0 = at cut, 1 = deep floor)
    depth_below = np.where(valid, np.maximum(proj.w_cut - proj.depth_map, 0.0), 0.0)
    span = max(float(proj.w_cut - proj.w_min), 6.0)
    t_norm = np.clip(depth_below / span, 0.0, 1.0)

    # Piecewise smooth bathymetric ramp (shallow -> mid -> deep)
    base_rgb = np.zeros((nv, nu, 3), dtype=float)
    lo_mask = t_norm <= 0.45
    t1 = np.clip(t_norm / 0.45, 0.0, 1.0)[..., None]
    t2 = np.clip((t_norm - 0.45) / 0.55, 0.0, 1.0)[..., None]
    rgb_lo = (1.0 - t1) * c_shallow + t1 * c_mid
    rgb_hi = (1.0 - t2) * c_mid + t2 * c_deep
    base_rgb = np.where(lo_mask[..., None], rgb_lo, rgb_hi)

    # Subtle mineral chemistry tinting (Nucleobase / Ribose 2'-OH / PO4- backbone!)
    if mineral_tint:
        for cid, tcol, strength in (
            (CHEM_BASE, tint_base, tint_strength[0]),
            (CHEM_SUGAR, tint_sugar, tint_strength[1]),
            (CHEM_PHOSPHATE, tint_phos, tint_strength[2]),
        ):
            cm = (proj.chem_map == cid) & valid & (~proj.cut_mask)
            if np.any(cm):
                base_rgb[cm] = (1.0 - strength) * base_rgb[cm] + strength * tcol

    # Apply crisp multi-scale Ambient Occlusion & gentle architectural hillshade
    shade = (proj.ao_map * proj.hillshade)[..., None]
    if is_dark:
        shaded = np.clip(base_rgb * (0.55 + 0.65 * shade), 0.0, 1.0)
    else:
        # Preserve light airy paper value while giving crevices crisp sculptural depth
        shaded = np.clip(base_rgb * (0.48 + 0.56 * shade), 0.0, 1.0)

    rgba[valid, :3] = shaded[valid]

    # Architectural cut-wall poché fill where the slice plane cuts straight through nucleic acid atoms!
    if np.any(proj.cut_mask):
        cut_rgb = np.broadcast_to(c_cut, (nv, nu, 3)).copy()
        if mineral_tint:
            for cid, tcol, strength in (
                (CHEM_BASE, tint_base, tint_strength[0] * 0.7),
                (CHEM_SUGAR, tint_sugar, tint_strength[1] * 0.85),
                (CHEM_PHOSPHATE, tint_phos, tint_strength[2] * 0.90),
            ):
                cm = (proj.chem_map == cid) & proj.cut_mask
                if np.any(cm):
                    cut_rgb[cm] = (1.0 - strength) * cut_rgb[cm] + strength * tcol
        rgba[proj.cut_mask, :3] = cut_rgb[proj.cut_mask]

    return rgba


def _draw_ortho_terrain(
    ax: matplotlib.axes.Axes,
    proj: OrthoProjection,
    theme: ColorTheme,
    terrace_step: float = 1.5,
    show_roof_arch: bool = True,
    mineral_tint: bool = True,
) -> None:
    """Render the bathymetric terrain raster, 1.5 Å depth terrace contours, cut rim & roof arch."""
    is_dark = theme.is_dark
    rgba = _compose_bathymetric_rgba(proj, is_dark=is_dark, mineral_tint=mineral_tint)
    extent = [float(proj.u_grid[0]), float(proj.u_grid[-1]), float(proj.v_grid[0]), float(proj.v_grid[-1])]

    ax.imshow(
        rgba,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        aspect="equal",
        zorder=1,
    )

    U, V = np.meshgrid(proj.u_grid, proj.v_grid)

    # 1.5 Å Bathymetric Depth Terraces on exposed floor (masked out of cut-plane solid!)
    floor_depth = np.where((~np.isnan(proj.depth_map)) & (~proj.cut_mask), proj.w_cut - proj.depth_map, np.nan)
    valid_d = floor_depth[~np.isnan(floor_depth)]
    if len(valid_d) > 20:
        max_d = float(np.nanpercentile(valid_d, 98))
        levels = np.arange(terrace_step, max(max_d, terrace_step + 0.1), terrace_step)
        if len(levels) > 0:
            t_col = "#8A95A5" if is_dark else "#6D685E"
            ax.contour(
                U,
                V,
                np.where(np.isnan(floor_depth), -1.0, floor_depth),
                levels=levels,
                colors=[t_col],
                linewidths=0.45,
                alpha=0.52,
                zorder=2,
            )

    # Crisp architectural section-cut outline around cut_mask!
    if np.any(proj.cut_mask) and not np.all(proj.cut_mask):
        rim_col = "#CBD4E1" if is_dark else "#33312E"
        ax.contour(
            U,
            V,
            proj.cut_mask.astype(float),
            levels=[0.5],
            colors=[rim_col],
            linewidths=0.95,
            alpha=0.88,
            zorder=4,
        )

    # Subtle outer silhouette of exposed bathymetric floor against open solvent sky
    has_any = (~np.isnan(proj.depth_map)).astype(float)
    if np.any(has_any > 0) and np.any(has_any < 1):
        sil_col = "#616C7C" if is_dark else "#8E897F"
        ax.contour(
            U,
            V,
            has_any,
            levels=[0.5],
            colors=[sil_col],
            linewidths=0.65,
            alpha=0.68,
            zorder=3,
        )

    # Dashed Roof Arch contour showing overhanging ceiling nucleotides in front of cut plane!
    if show_roof_arch and np.any(proj.roof_mask) and not np.all(proj.roof_mask):
        roof_col = "#68B5DA" if is_dark else "#3C5488"
        ax.contour(
            U,
            V,
            proj.roof_mask.astype(float),
            levels=[0.5],
            colors=[roof_col],
            linewidths=0.75,
            linestyles="--",
            alpha=0.52,
            zorder=5,
        )


def _draw_3d_ligand_projected(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
    u_idx: int,
    v_idx: int,
    w_idx: int,
    bond_lw: float = 1.65,
) -> None:
    """Draw 3D depth-sorted charcoal/CPK ligand sticks, metals, waters & key contact vectors."""
    lig = result.ligand
    xyz = vol.lig_xyz
    is_dark = theme.is_dark
    halo_col = "#11151B" if is_dark else "#FFFFFF"
    c_ink = "#E6ECF4" if is_dark else "#1F2227"

    # Depth-sort bonds back-to-front along w_idx so 3D overlaps read intuitively
    bond_order = sorted(
        lig.bonds,
        key=lambda b: 0.5 * (float(xyz[b[0], w_idx]) + float(xyz[b[1], w_idx])),
    )

    for i, j, order in bond_order:
        u1, v1 = float(xyz[i, u_idx]), float(xyz[i, v_idx])
        u2, v2 = float(xyz[j, u_idx]), float(xyz[j, v_idx])
        el1, el2 = lig.atoms[i].element, lig.atoms[j].element
        col1 = c_ink if el1 == "C" else theme.atom_colors.get(el1, c_ink)
        col2 = c_ink if el2 == "C" else theme.atom_colors.get(el2, c_ink)

        # Crisp paper/obsidian halo under-stroke so sticks pop cleanly over topographic terraces
        ax.plot(
            [u1, u2],
            [v1, v2],
            color=halo_col,
            linewidth=bond_lw + 1.35,
            solid_capstyle="round",
            alpha=0.82,
            zorder=9,
        )

        # Split half-bond CPK coloring for heteroatom bonds
        um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
        if col1 == col2:
            ax.plot([u1, u2], [v1, v2], color=col1, linewidth=bond_lw, solid_capstyle="round", zorder=10)
        else:
            ax.plot([u1, um], [v1, vm], color=col1, linewidth=bond_lw, solid_capstyle="round", zorder=10)
            ax.plot([um, u2], [vm, v2], color=col2, linewidth=bond_lw, solid_capstyle="round", zorder=10)

    # Crisp subtle heteroatom nodes (depth-sorted)
    atom_order = np.argsort(xyz[:, w_idx])
    for idx in atom_order:
        el = lig.atoms[idx].element
        if el == "C":
            continue
        u, v = float(xyz[idx, u_idx]), float(xyz[idx, v_idx])
        col = theme.atom_colors.get(el, c_ink)
        r_dot = 0.28 if el in ("P", "S") else 0.22
        ax.add_patch(
            mpatches.Circle(
                (u, v),
                radius=r_dot,
                facecolor=col,
                edgecolor=halo_col,
                linewidth=0.65,
                zorder=11,
            )
        )

    # Key direct H-bond & inner-sphere metal vectors (subtle dashed threads into pocket walls)
    drawn_pairs: set[tuple[int, str]] = set()
    for ix in result.interactions:
        if ix.interaction_type not in (
            InteractionType.HYDROGEN_BOND,
            InteractionType.METAL_INNER,
            InteractionType.COVALENT_METAL,
        ):
            continue
        if ix.nt_uid not in vol.pocket_nt_xyz:
            continue
        key = (ix.ligand_atom_idx, ix.nt_uid)
        if key in drawn_pairs:
            continue
        drawn_pairs.add(key)
        p_l = xyz[ix.ligand_atom_idx]
        p_n = vol.pocket_nt_xyz[ix.nt_uid]
        col = theme.hbond_color if ix.interaction_type == InteractionType.HYDROGEN_BOND else theme.metal_inner_color
        ax.plot(
            [float(p_l[u_idx]), float(p_n[u_idx])],
            [float(p_l[v_idx]), float(p_n[v_idx])],
            color=col,
            linewidth=0.85,
            linestyle=(0, (2.6, 2.0)),
            alpha=0.78,
            zorder=8,
        )

    # Metal ions (Mg2+, K+, Na+, Pt2+) as crisp double-ring spheres — strictly clipped to 3D slab & viewport!
    xlim_lo, xlim_hi = ax.get_xlim()
    ylim_lo, ylim_hi = ax.get_ylim()
    x_min_v, x_max_v = min(xlim_lo, xlim_hi), max(xlim_lo, xlim_hi)
    y_min_v, y_max_v = min(ylim_lo, ylim_hi), max(ylim_lo, ylim_hi)
    slab_bounds = (vol.bounds_x, vol.bounds_y, vol.bounds_z)
    w_lo, w_hi = slab_bounds[w_idx]
    w_cut_ref = vol.proj_xy.w_cut if (u_idx == 0 and v_idx == 1) else 0.0

    # Sort metals by distance to the active cut plane so nearer ions win on collinear XY overlaps
    sorted_metals = sorted(vol.metal_xyz, key=lambda item: abs(float(item[3][w_idx]) - w_cut_ref))
    drawn_metal_uv: list[tuple[float, float]] = []
    for m_uid, elem, chg, m_xyz in sorted_metals:
        u, v, w = float(m_xyz[u_idx]), float(m_xyz[v_idx]), float(m_xyz[w_idx])
        if not (w_lo <= w <= w_hi):
            continue
        # In XY plan view (front lid lifted at z_cut), omit deep ceiling ions that belong to the removed lid
        if u_idx == 0 and v_idx == 1 and w > vol.proj_xy.w_cut + 1.5:
            continue
        if not (x_min_v + 0.55 <= u <= x_max_v - 0.55 and y_min_v + 0.55 <= v <= y_max_v - 0.55):
            continue
        if any(math.hypot(u - du, v - dv) < 1.05 for du, dv in drawn_metal_uv):
            continue
        drawn_metal_uv.append((u, v))
        fc, ec = theme.metal_colors.get(elem, ("#F2ECEE", "#3D1B24"))
        ax.add_patch(
            mpatches.Circle((u, v), radius=0.80, facecolor=fc, edgecolor=ec, linewidth=1.05, zorder=14, clip_on=True)
        )
        ax.add_patch(
            mpatches.Circle((u, v), radius=0.63, facecolor="none", edgecolor=ec, linewidth=0.45, alpha=0.5, zorder=14, clip_on=True)
        )
        ion_txt = {
            "MG": r"$\mathrm{Mg^{2+}}$",
            "K": r"$\mathrm{K^+}$",
            "NA": r"$\mathrm{Na^+}$",
            "PT": r"$\mathrm{Pt^{2+}}$",
        }.get(elem, elem.capitalize())
        ax.text(
            u,
            v - 0.03,
            ion_txt,
            fontsize=5.0,
            fontweight="bold",
            color=ec,
            ha="center",
            va="center",
            zorder=15,
            clip_on=True,
        )

    # Direct bridging crystallographic waters — strictly clipped to 3D slab & viewport!
    for _, w_lbl, w_xyz in vol.water_xyz:
        u, v, w = float(w_xyz[u_idx]), float(w_xyz[v_idx]), float(w_xyz[w_idx])
        if not (w_lo <= w <= w_hi):
            continue
        if not (x_min_v + 0.35 <= u <= x_max_v - 0.35 and y_min_v + 0.35 <= v <= y_max_v - 0.35):
            continue
        ax.add_patch(
            mpatches.Circle(
                (u, v),
                radius=0.34,
                facecolor=theme.water_fill,
                edgecolor=theme.water_stroke,
                linewidth=0.75,
                zorder=13,
                clip_on=True,
            )
        )
        ax.text(
            u,
            v,
            "W",
            fontsize=5.0,
            fontweight="bold",
            color=theme.water_stroke,
            ha="center",
            va="center",
            zorder=14,
            clip_on=True,
        )


def _draw_pocket_nt_callouts(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
    u_idx: int,
    v_idx: int,
    w_idx: int,
    w_cut: float,
    max_labels: int = 8,
    xlim: tuple[float, float] = (-10.0, 10.0),
    ylim: tuple[float, float] = (-10.0, 10.0),
) -> None:
    """Place collision-free Courier callouts for key contacting nucleotides (solid=back wall, dashed=front lid)."""
    # Rank pocket nucleotides by biophysical importance (pi-stack, inner metal, 2'-OH, H-bond)
    scores: dict[str, float] = {}
    for ix in result.interactions:
        w = {
            InteractionType.PI_STACKING: 4.0,
            InteractionType.METAL_INNER: 3.8,
            InteractionType.COVALENT_METAL: 4.5,
            InteractionType.HYDROGEN_BOND: 3.2,
            InteractionType.WATER_BRIDGE: 1.5,
            InteractionType.C5_METHYL: 2.0,
            InteractionType.ELECTROSTATIC: 1.8,
        }.get(ix.interaction_type, 0.8)
        if ix.moiety == NucleotideMoiety.SUGAR_2OH:
            w += 1.2
        scores[ix.nt_uid] = scores.get(ix.nt_uid, 0.0) + w

    ranked = sorted(
        [u for u in vol.pocket_nt_xyz if u in result.nucleotides],
        key=lambda u: -scores.get(u, 0.0),
    )[:max_labels]

    # Collision boxes initialized with ligand bounding points + metals
    placed: list[tuple[float, float, float, float]] = []
    for p in vol.lig_xyz:
        placed.append((float(p[u_idx]), float(p[v_idx]), 1.35, 0.95))
    for _, _, _, m_xyz in vol.metal_xyz:
        placed.append((float(m_xyz[u_idx]), float(m_xyz[v_idx]), 1.8, 1.4))

    uc = 0.5 * (xlim[0] + xlim[1])
    vc = 0.5 * (ylim[0] + ylim[1])
    lw_box, lh_box = 2.45, 1.05
    pad_u = 1.25
    pad_v = 0.85

    for uid in ranked:
        p = vol.pocket_nt_xyz[uid]
        u0, v0, w0 = float(p[u_idx]), float(p[v_idx]), float(p[w_idx])
        if not (xlim[0] + 0.4 <= u0 <= xlim[1] - 0.4 and ylim[0] + 0.4 <= v0 <= ylim[1] - 0.4):
            continue

        # Outward radial direction from view center
        du, dv = u0 - uc, v0 - vc
        dn = math.hypot(du, dv) + 1e-6
        ru, rv = du / dn, dv / dn
        pu, pv = -rv, ru

        best_pt: tuple[float, float] | None = None
        best_pen = 1e18
        for rad in (1.55, 2.35, 3.15, 0.85):
            for lat in (0.0, 1.1, -1.1, 2.1, -2.1):
                cu = u0 + ru * rad + pu * lat
                cv = v0 + rv * rad + pv * lat
                if not (xlim[0] + pad_u <= cu <= xlim[1] - pad_u and ylim[0] + pad_v <= cv <= ylim[1] - pad_v - 0.9):
                    continue
                pen = 0.0
                for bx, by, bw, bh in placed:
                    ox = 0.5 * (lw_box + bw) - abs(cu - bx)
                    oy = 0.5 * (lh_box + bh) - abs(cv - by)
                    if ox > 0 and oy > 0:
                        pen += ox * oy * 15.0 + 4.0
                if pen == 0.0:
                    best_pt = (cu, cv)
                    break
                if pen < best_pen:
                    best_pen = pen
                    best_pt = (cu, cv)
            if best_pt is not None and best_pen == 0.0:
                break

        if best_pt is None or best_pen > 18.0:
            continue

        cu, cv = best_pt
        placed.append((cu, cv, lw_box, lh_box))
        nt = result.nucleotides[uid]
        is_front_lid = w0 > w_cut + 0.45
        edge_col = "#3C5488" if is_front_lid else theme.text_secondary
        ls = "--" if is_front_lid else "-"

        # Crisp thin leader pin to exact 3D nucleotide contact coordinate
        ax.plot([u0, cu], [v0, cv], color=edge_col, lw=0.55, ls=ls, alpha=0.72, zorder=15)
        ax.add_patch(
            mpatches.Circle((u0, v0), radius=0.14, facecolor=edge_col, edgecolor=theme.canvas_bg, lw=0.45, zorder=15)
        )
        ax.text(
            cu,
            cv,
            nt.display_label,
            fontsize=5.2,
            fontfamily="Courier",
            fontweight="bold",
            color=edge_col if is_front_lid else theme.text_primary,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.16,rounding_size=0.14",
                facecolor=theme.canvas_bg,
                edgecolor=edge_col,
                linewidth=0.55,
                linestyle=ls,
                alpha=0.92,
            ),
            zorder=16,
            clip_on=True,
        )


def _draw_telemetry_card(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
    panel_letter: str = "d",
) -> None:
    """Render Panel d: Borderless Nature-spec Nucleic Acid Pocket Telemetry Card."""
    tel = vol.telemetry
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Panel letter + crisp heading (Nature_Figure_SKILL §4: 8 pt bold lowercase + 6.8 pt title)
    ax.text(0.15, 9.85, panel_letter.lower(), fontsize=8.0, fontweight="bold", color=theme.text_primary, va="top", ha="left")
    ax.text(0.85, 9.82, "Pocket Telemetry", fontsize=6.8, fontweight="medium", color=theme.text_primary, va="top", ha="left")
    ax.text(
        0.85,
        9.18,
        f"PDB {result.pdb_id} · {result.ligand.resname} · {result.binding_mode.value}",
        fontsize=5.2,
        color=theme.text_muted,
        va="top",
        ha="left",
    )

    # Subtle hairline divider under header
    ax.plot([0.15, 9.85], [8.58, 8.58], color=theme.panel_border, lw=0.6)

    # 1. 3D Solid-Angle Enclosure Bar
    y = 7.95
    ax.text(0.15, y, "3D SOLID-ANGLE ENCLOSURE", fontsize=5.1, fontweight="bold", color=theme.text_muted, va="center")
    ax.text(9.85, y, f"{tel.solid_angle_enclosure_pct:.1f}%", fontsize=6.2, fontweight="bold", color=theme.text_primary, va="center", ha="right")
    y_bar = y - 0.52
    ax.add_patch(mpatches.FancyBboxPatch((0.15, y_bar), 9.70, 0.34, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor=theme.card_bg, edgecolor=theme.panel_border, lw=0.45))
    w_enc = 9.70 * np.clip(tel.solid_angle_enclosure_pct / 100.0, 0.02, 1.0)
    ax.add_patch(mpatches.FancyBboxPatch((0.15, y_bar), w_enc, 0.34, boxstyle="round,pad=0.0,rounding_size=0.10", facecolor="#3C5488", edgecolor="none", alpha=0.88))

    # 2. Floor vs Roof Arch Balance Split Bar
    y = 6.72
    ax.text(0.15, y, "FLOOR / ROOF BALANCE", fontsize=5.1, fontweight="bold", color=theme.text_muted, va="center")
    ax.text(
        9.85,
        y,
        f"Floor {tel.floor_share_pct:.0f}% · Roof {tel.roof_share_pct:.0f}%",
        fontsize=5.3,
        fontweight="medium",
        color=theme.text_secondary,
        va="center",
        ha="right",
    )
    y_bar = y - 0.50
    w_fl = 9.70 * np.clip(tel.floor_share_pct / 100.0, 0.04, 0.96)
    ax.add_patch(mpatches.Rectangle((0.15, y_bar), w_fl, 0.32, facecolor="#8E877B" if not theme.is_dark else "#5E6B7E", edgecolor="none"))
    ax.add_patch(mpatches.Rectangle((0.15 + w_fl, y_bar), 9.70 - w_fl, 0.32, facecolor="#4DBBD5", edgecolor="none", alpha=0.82))

    # 3. Nucleic Acid Surface Lining Mix (Base vs Ribose/2'-OH vs Anionic PO4-)
    y = 5.48
    sugar_name = "2'-OH" if result.na_type.value != "DNA" else "Sugar"
    ax.text(0.15, y, "WALL CHEMISTRY", fontsize=5.1, fontweight="bold", color=theme.text_muted, va="center")
    ax.text(
        9.85,
        y,
        f"Base {tel.base_lining_pct:.0f}% · {sugar_name} {tel.sugar_lining_pct:.0f}% · " + r"$\mathrm{PO_4^-}$" + f" {tel.phosphate_lining_pct:.0f}%",
        fontsize=5.0,
        color=theme.text_secondary,
        va="center",
        ha="right",
    )
    y_bar = y - 0.50
    wb = 9.70 * tel.base_lining_pct / 100.0
    ws = 9.70 * tel.sugar_lining_pct / 100.0
    wp = max(9.70 - wb - ws, 0.0)
    ax.add_patch(mpatches.Rectangle((0.15, y_bar), wb, 0.32, facecolor="#3C5488", edgecolor="none", alpha=0.80))
    ax.add_patch(mpatches.Rectangle((0.15 + wb, y_bar), ws, 0.32, facecolor="#00A087", edgecolor="none", alpha=0.85))
    ax.add_patch(mpatches.Rectangle((0.15 + wb + ws, y_bar), wp, 0.32, facecolor="#E64B35", edgecolor="none", alpha=0.85))

    # 4. Quantitative Metrics Grid (2 columns × 3 rows)
    ax.plot([0.15, 9.85], [4.55, 4.55], color=theme.panel_border, lw=0.55)
    c = tel.contact_counts
    hb_n = c.get("hydrogen_bond", 0)
    st_n = c.get("pi_stacking", 0)
    o2_n = sum(1 for ix in result.interactions if ix.moiety == NucleotideMoiety.SUGAR_2OH)
    if tel.intercalation_rise_a is not None:
        extra_lbl, extra_val = "Step Rise", f"{tel.intercalation_rise_a:.2f} Å"
    elif tel.n_tetrads > 0:
        extra_lbl, extra_val = "G-Tetrads", f"{tel.n_tetrads} stacked"
    elif result.na_type.value == "DNA":
        extra_lbl, extra_val = "Groove", result.groove_preference.capitalize()
    else:
        extra_lbl, extra_val = "RNA 2'-OH", f"{o2_n} hits"

    rows = [
        ("Cavity (Å)", f"{tel.cavity_length_a:.1f}×{tel.cavity_width_a:.1f}×{tel.cavity_depth_a:.1f}", "Pocket", f"{tel.n_pocket_nt} nt"),
        ("SASA Buried", f"{tel.mean_buriedness_pct:.0f}%", "H-B / " + r"$\pi$", f"{hb_n} / {st_n}"),
        (extra_lbl, extra_val, "Ions / " + r"$\mathrm{H_2O}$", f"{tel.n_metals} / {tel.n_waters}"),
    ]
    y_rows = [4.05, 3.30, 2.55]
    for y_r, (k1, v1, k2, v2) in zip(y_rows, rows):
        ax.text(0.15, y_r, k1, fontsize=5.0, color=theme.text_muted, va="center")
        ax.text(5.15, y_r, v1, fontsize=5.2, fontweight="bold", color=theme.text_primary, va="center", ha="right")
        ax.text(5.65, y_r, k2, fontsize=5.0, color=theme.text_muted, va="center")
        ax.text(9.85, y_r, v2, fontsize=5.2, fontweight="bold", color=theme.text_primary, va="center", ha="right")

    # 5. Compact Architectural Map Key at bottom
    ax.plot([0.15, 9.85], [1.95, 1.95], color=theme.panel_border, lw=0.55)
    key_items = [
        (0.20, 1.38, "#E6E2D8" if not theme.is_dark else "#394352", "#33312E" if not theme.is_dark else "#CBD4E1", "-", "Cut Wall"),
        (3.45, 1.38, "none", "#3C5488", "--", "Roof Arch"),
        (6.75, 1.38, "none", "#6D685E", "-", "1.5 Å Terrace"),
        (0.20, 0.58, "#3C5488", "#3C5488", "-", "Base Wall"),
        (3.45, 0.58, "#00A087", "#00A087", "-", "2'-OH / Sugar"),
        (6.75, 0.58, "#E64B35", "#E64B35", "-", r"$\mathrm{PO_4^-}$ Ridge"),
    ]
    for xk, yk, fc, ec, ls, lbl in key_items:
        if fc == "none":
            ax.plot([xk, xk + 0.65], [yk, yk], color=ec, lw=1.1, ls=ls)
        else:
            ax.add_patch(mpatches.Rectangle((xk, yk - 0.14), 0.62, 0.28, facecolor=fc, edgecolor=ec, lw=0.65, alpha=0.85))
        ax.text(xk + 0.85, yk, lbl, fontsize=5.0, color=theme.text_secondary, va="center")


def render_pocket_atlas(
    result: AnalysisResult,
    output_path: str | pathlib.Path | None = None,
    theme: str | ColorTheme = "publication",
    vol: PocketVolume | None = None,
    dpi: int = 300,
    mineral_tint: bool = True,
) -> matplotlib.figure.Figure:
    """Render the CAD-style 3-View Orthographic Pocket Atlas (`--diagrams atlas`).

    Produces a 1:1 Ångström-locked 2×2 Nature double-column (183 mm) architectural figure:
    - a (top-left): XY Bathymetric Plan View
    - b (top-right): YZ Transverse Elevation (Y locked 1:1 with a)
    - c (bottom-left): XZ Longitudinal Elevation (X locked 1:1 with a)
    - d (bottom-right): Nucleic Acid Pocket Telemetry Card
    """
    t = get_theme(theme) if isinstance(theme, str) else theme
    vol = vol or compute_pocket_volume(result)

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

    dx = vol.bounds_x[1] - vol.bounds_x[0]
    dy = vol.bounds_y[1] - vol.bounds_y[0]
    dz = vol.bounds_z[1] - vol.bounds_z[0]

    # Exact Nature double-column width (183 mm = 7.20 in) with exact 1:1 Å aspect lock!
    fig_w = 7.20
    # Compute exact matching height so GridSpec width_ratios=[dx, dz] and height_ratios=[dy, dz]
    # give IDENTICAL data-units-per-inch across XY, YZ, and XZ!
    usable_w = fig_w * 0.90
    in_per_ang = usable_w / (dx + dz)
    usable_h = (dy + dz) * in_per_ang
    fig_h = float(np.clip(usable_h / 0.87, 4.95, 7.60))

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[dx, dz],
        height_ratios=[dy, dz],
        left=0.055,
        right=0.985,
        top=0.925,
        bottom=0.055,
        wspace=0.085,
        hspace=0.145,
    )

    ax_xy = fig.add_subplot(gs[0, 0])
    ax_yz = fig.add_subplot(gs[0, 1])
    ax_xz = fig.add_subplot(gs[1, 0])
    ax_tel = fig.add_subplot(gs[1, 1])

    guide_col = "#68B5DA" if t.is_dark else "#3C5488"
    tick_col = t.text_muted

    def _style_ortho_ax(
        ax: matplotlib.axes.Axes,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        letter: str,
        title: str,
        xlabel: str,
        ylabel: str,
    ) -> None:
        ax.set_facecolor(t.canvas_bg)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
        # Borderless open CAD axes: only subtle thin hairlines on left & bottom for Å ticks
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(t.panel_border)
            ax.spines[side].set_linewidth(0.55)
        ax.tick_params(axis="both", labelsize=5.0, colors=tick_col, length=2.2, width=0.5, pad=1.8)
        ax.set_xlabel(xlabel, fontsize=5.3, color=tick_col, labelpad=2.0)
        ax.set_ylabel(ylabel, fontsize=5.3, color=tick_col, labelpad=2.0)

        # Nature 8 pt bold lowercase panel letter + 6.8 pt title seated cleanly ABOVE data box!
        ax.text(
            0.0,
            1.025,
            letter,
            transform=ax.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color=t.text_primary,
            va="bottom",
            ha="left",
        )
        ax.text(
            0.065 if letter in ("a", "c") else 0.115,
            1.025,
            title,
            transform=ax.transAxes,
            fontsize=6.5,
            fontweight="medium",
            color=t.text_primary,
            va="bottom",
            ha="left",
        )

    # ── PANEL a: Bathymetric XY Plan View ──
    _draw_ortho_terrain(ax_xy, vol.proj_xy, t, terrace_step=1.5, show_roof_arch=True, mineral_tint=mineral_tint)
    _draw_3d_ligand_projected(ax_xy, result, vol, t, u_idx=0, v_idx=1, w_idx=2, bond_lw=1.75)
    _draw_pocket_nt_callouts(
        ax_xy, result, vol, t, u_idx=0, v_idx=1, w_idx=2, w_cut=vol.proj_xy.w_cut,
        max_labels=9, xlim=vol.bounds_x, ylim=vol.bounds_y,
    )
    # CAD section-plane cut hairlines (B-B' at x=0, C-C' at y=0)
    ax_xy.axvline(0.0, color=guide_col, lw=0.55, ls=":", alpha=0.55, zorder=6)
    ax_xy.axhline(0.0, color=guide_col, lw=0.55, ls=":", alpha=0.55, zorder=6)
    ax_xy.text(0.25, vol.bounds_y[1] - 0.55, "B", fontsize=5.0, fontweight="bold", color=guide_col, va="top", ha="left", zorder=17)
    ax_xy.text(vol.bounds_x[1] - 0.45, 0.25, "C", fontsize=5.0, fontweight="bold", color=guide_col, va="bottom", ha="right", zorder=17)
    # 5 Å Architectural Scale Bar in bottom-left corner of Panel a
    sb_x0 = vol.bounds_x[0] + 0.85
    sb_y0 = vol.bounds_y[0] + 0.85
    ax_xy.plot([sb_x0, sb_x0 + 5.0], [sb_y0, sb_y0], color=t.text_primary, lw=1.4, solid_capstyle="butt", zorder=18)
    ax_xy.plot([sb_x0, sb_x0], [sb_y0 - 0.18, sb_y0 + 0.18], color=t.text_primary, lw=0.9, zorder=18)
    ax_xy.plot([sb_x0 + 5.0, sb_x0 + 5.0], [sb_y0 - 0.18, sb_y0 + 0.18], color=t.text_primary, lw=0.9, zorder=18)
    ax_xy.text(sb_x0 + 2.5, sb_y0 + 0.32, "5 Å", fontsize=5.2, fontweight="bold", color=t.text_primary, ha="center", va="bottom", zorder=18)
    _style_ortho_ax(
        ax_xy, vol.bounds_x, vol.bounds_y, "a",
        f"XY Bathymetric Plan  (z ≤ {vol.proj_xy.w_cut:+.1f} Å · 1.5 Å terraces)",
        "", "Y (Å)",
    )

    # ── PANEL b: YZ Transverse Elevation (Y locked 1:1 with Panel a!) ──
    _draw_ortho_terrain(ax_yz, vol.proj_yz, t, terrace_step=1.5, show_roof_arch=False, mineral_tint=mineral_tint)
    _draw_3d_ligand_projected(ax_yz, result, vol, t, u_idx=2, v_idx=1, w_idx=0, bond_lw=1.55)
    _draw_pocket_nt_callouts(
        ax_yz, result, vol, t, u_idx=2, v_idx=1, w_idx=0, w_cut=vol.proj_yz.w_cut,
        max_labels=6, xlim=vol.bounds_z, ylim=vol.bounds_y,
    )
    ax_yz.axvline(vol.proj_xy.w_cut, color=guide_col, lw=0.65, ls="--", alpha=0.65, zorder=6)
    ax_yz.axhline(0.0, color=guide_col, lw=0.50, ls=":", alpha=0.45, zorder=6)
    lbl_box = dict(boxstyle="round,pad=0.10", facecolor=t.canvas_bg, edgecolor="none", alpha=0.80)
    ax_yz.text(vol.bounds_z[0] + 0.4, vol.bounds_y[0] + 0.45, "Floor (−Z)", fontsize=5.0, color=t.text_muted, ha="left", va="bottom", bbox=lbl_box, zorder=17)
    ax_yz.text(vol.bounds_z[1] - 0.4, vol.bounds_y[0] + 0.45, "Open (+Z)", fontsize=5.0, color=guide_col, ha="right", va="bottom", bbox=lbl_box, zorder=17)
    _style_ortho_ax(
        ax_yz, vol.bounds_z, vol.bounds_y, "b",
        "YZ Transverse (B–B')",
        "Z Depth (Å)", "",
    )
    ax_yz.tick_params(axis="y", labelleft=False)

    # ── PANEL c: XZ Longitudinal Elevation (X locked 1:1 with Panel a!) ──
    _draw_ortho_terrain(ax_xz, vol.proj_xz, t, terrace_step=1.5, show_roof_arch=False, mineral_tint=mineral_tint)
    _draw_3d_ligand_projected(ax_xz, result, vol, t, u_idx=0, v_idx=2, w_idx=1, bond_lw=1.55)
    _draw_pocket_nt_callouts(
        ax_xz, result, vol, t, u_idx=0, v_idx=2, w_idx=1, w_cut=vol.proj_xz.w_cut,
        max_labels=7, xlim=vol.bounds_x, ylim=vol.bounds_z,
    )
    ax_xz.axhline(vol.proj_xy.w_cut, color=guide_col, lw=0.65, ls="--", alpha=0.65, zorder=6)
    ax_xz.axvline(0.0, color=guide_col, lw=0.50, ls=":", alpha=0.45, zorder=6)
    ax_xz.text(vol.bounds_x[0] + 0.5, vol.bounds_z[0] + 0.45, "Pocket Floor (−Z)", fontsize=5.0, color=t.text_muted, ha="left", va="bottom", bbox=lbl_box, zorder=17)
    ax_xz.text(vol.bounds_x[0] + 0.5, vol.bounds_z[1] - 0.45, "Roof / Solvent (+Z)", fontsize=5.0, color=guide_col, ha="left", va="top", bbox=lbl_box, zorder=17)
    _style_ortho_ax(
        ax_xz, vol.bounds_x, vol.bounds_z, "c",
        "XZ Longitudinal Elevation (C–C')",
        "X Longitudinal (Å)", "Z Depth (Å)",
    )

    # ── PANEL d: Nucleic Acid Pocket Telemetry Card ──
    _draw_telemetry_card(ax_tel, result, vol, t, panel_letter="d")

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


def _render_single_ortho_b64(
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
    view: str,  # "xy" | "yz" | "xz"
    dpi: int = 200,
) -> tuple[str, int, int]:
    """Render one clean edge-to-edge orthographic view (no margins!) as base64 PNG for exact crosshair lock."""
    if view == "xy":
        proj, u_idx, v_idx, w_idx = vol.proj_xy, 0, 1, 2
        xlim, ylim, show_roof = vol.bounds_x, vol.bounds_y, True
    elif view == "yz":
        proj, u_idx, v_idx, w_idx = vol.proj_yz, 2, 1, 0
        xlim, ylim, show_roof = vol.bounds_z, vol.bounds_y, False
    else:
        proj, u_idx, v_idx, w_idx = vol.proj_xz, 0, 2, 1
        xlim, ylim, show_roof = vol.bounds_x, vol.bounds_z, False

    du = xlim[1] - xlim[0]
    dv = ylim[1] - ylim[0]
    scale_in = 0.24  # Exact constant inches-per-Ångström across all 3 views!
    fig = plt.figure(figsize=(du * scale_in, dv * scale_in), facecolor=theme.canvas_bg)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    _draw_ortho_terrain(ax, proj, theme, terrace_step=1.5, show_roof_arch=show_roof, mineral_tint=True)
    _draw_3d_ligand_projected(ax, result, vol, theme, u_idx=u_idx, v_idx=v_idx, w_idx=w_idx, bond_lw=1.7)
    _draw_pocket_nt_callouts(
        ax, result, vol, theme, u_idx=u_idx, v_idx=v_idx, w_idx=w_idx, w_cut=proj.w_cut,
        max_labels=8 if view == "xy" else 6, xlim=xlim, ylim=ylim,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=theme.canvas_bg, edgecolor="none")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, int(round(du * scale_in * dpi)), int(round(dv * scale_in * dpi))


def export_atlas_html(
    result: AnalysisResult,
    output_path: str | pathlib.Path,
    theme: str | ColorTheme = "publication",
    vol: PocketVolume | None = None,
) -> pathlib.Path:
    """Export an offline interactive 3-View Orthographic Pocket Atlas HTML with live synchronized 3-axis crosshairs."""
    t = get_theme(theme) if isinstance(theme, str) else theme
    vol = vol or compute_pocket_volume(result)
    tel = vol.telemetry

    xy_b64, xy_w, xy_h = _render_single_ortho_b64(result, vol, t, "xy", dpi=180)
    yz_b64, yz_w, yz_h = _render_single_ortho_b64(result, vol, t, "yz", dpi=180)
    xz_b64, xz_w, xz_h = _render_single_ortho_b64(result, vol, t, "xz", dpi=180)

    # Compact 3D atom & nucleotide index for live nearest-feature readout under cursor!
    atoms_meta = [
        {
            "label": f"{result.ligand.resname}:{a.name} ({a.element})",
            "kind": "Ligand",
            "x": round(float(vol.lig_xyz[i, 0]), 2),
            "y": round(float(vol.lig_xyz[i, 1]), 2),
            "z": round(float(vol.lig_xyz[i, 2]), 2),
        }
        for i, a in enumerate(result.ligand.atoms)
    ]
    for uid, xyz in vol.pocket_nt_xyz.items():
        nt = result.nucleotides[uid]
        atoms_meta.append(
            {
                "label": f"{nt.short_label} (Chain {nt.chain_id})",
                "kind": "Nucleotide",
                "x": round(float(xyz[0]), 2),
                "y": round(float(xyz[1]), 2),
                "z": round(float(xyz[2]), 2),
            }
        )
    for m_uid, elem, chg, m_xyz in vol.metal_xyz:
        atoms_meta.append(
            {
                "label": f"{chg} ({m_uid})",
                "kind": "Metal Ion",
                "x": round(float(m_xyz[0]), 2),
                "y": round(float(m_xyz[1]), 2),
                "z": round(float(m_xyz[2]), 2),
            }
        )
    for w_uid, w_lbl, w_xyz in vol.water_xyz:
        atoms_meta.append(
            {
                "label": f"Water {w_lbl} ({w_uid})",
                "kind": "Water",
                "x": round(float(w_xyz[0]), 2),
                "y": round(float(w_xyz[1]), 2),
                "z": round(float(w_xyz[2]), 2),
            }
        )

    atlas_payload: dict[str, Any] = {
        "bx": [round(vol.bounds_x[0], 3), round(vol.bounds_x[1], 3)],
        "by": [round(vol.bounds_y[0], 3), round(vol.bounds_y[1], 3)],
        "bz": [round(vol.bounds_z[0], 3), round(vol.bounds_z[1], 3)],
        "z_cut": round(vol.proj_xy.w_cut, 2),
        "features": atoms_meta,
    }

    bg = t.canvas_bg
    ink = t.text_primary
    muted = t.text_muted
    border = t.panel_border
    card = t.card_bg
    sugar_lbl = "2'-OH/Ribose" if result.na_type.value != "DNA" else "Deoxyribose"
    c = tel.contact_counts
    dx = vol.bounds_x[1] - vol.bounds_x[0]
    dz = vol.bounds_z[1] - vol.bounds_z[0]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RiboMap 3-View Pocket Atlas — PDB {result.pdb_id} ({result.ligand.resname})</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    background: {bg}; color: {ink}; padding: 18px 24px 28px;
  }}
  .top {{
    max-width: 1180px; margin: 0 auto 14px; display: flex; flex-wrap: wrap;
    justify-content: space-between; align-items: baseline; gap: 10px;
    border-bottom: 1px solid {border}; padding-bottom: 10px;
  }}
  .top h1 {{ font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }}
  .top .meta {{ font-size: 12px; color: {muted}; }}
  .readout {{
    font-family: "SFMono-Regular", Menlo, Courier, monospace; font-size: 12px;
    background: {card}; border: 1px solid {border}; border-radius: 5px;
    padding: 5px 10px; color: {ink};
  }}
  .grid {{
    max-width: 1180px; margin: 0 auto;
    display: grid;
    grid-template-columns: {dx:.3f}fr {dz:.3f}fr;
    gap: 16px; align-items: start;
  }}
  .panel {{ position: relative; }}
  .ptitle {{
    font-size: 12px; font-weight: 600; margin-bottom: 5px; display: flex;
    justify-content: space-between; align-items: baseline;
  }}
  .ptitle .let {{ font-size: 14px; font-weight: 800; margin-right: 6px; }}
  .ptitle .sub {{ font-size: 11px; color: {muted}; font-weight: 400; }}
  .viewport {{
    position: relative; width: 100%; cursor: crosshair; user-select: none;
    border-left: 1px solid {border}; border-bottom: 1px solid {border};
    overflow: hidden; background: {bg};
  }}
  .viewport img {{ display: block; width: 100%; height: auto; pointer-events: none; }}
  .xh-v, .xh-h {{
    position: absolute; pointer-events: none; display: none; z-index: 10;
  }}
  .xh-v {{ top: 0; bottom: 0; width: 1px; background: rgba(230, 75, 53, 0.85); }}
  .xh-h {{ left: 0; right: 0; height: 1px; background: rgba(230, 75, 53, 0.85); }}
  .pin {{
    position: absolute; width: 9px; height: 9px; margin: -4.5px 0 0 -4.5px;
    border: 1.5px solid #E64B35; border-radius: 50%; background: rgba(230,75,53,0.18);
    pointer-events: none; display: none; z-index: 11;
  }}
  .tel {{ padding: 4px 2px; font-size: 12px; }}
  .bar-row {{ margin-bottom: 11px; }}
  .bar-hdr {{ display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 4px; color: {muted}; }}
  .bar-hdr b {{ color: {ink}; }}
  .bar-track {{
    height: 9px; border-radius: 3px; background: {card}; border: 1px solid {border};
    overflow: hidden; display: flex;
  }}
  .kv-grid {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px 14px;
    border-top: 1px solid {border}; padding-top: 10px; margin-top: 10px; font-size: 11.5px;
  }}
  .kv {{ display: flex; justify-content: space-between; }}
  .kv span {{ color: {muted}; }}
  .nearest {{
    margin-top: 12px; padding: 8px 10px; border-radius: 5px;
    background: {card}; border: 1px solid {border}; font-size: 11.5px;
  }}
  .hint {{ font-size: 11px; color: {muted}; margin-top: 10px; }}
</style>
</head>
<body>
<div class="top">
  <div>
    <h1>RiboMap 3-View Orthographic Pocket Atlas &mdash; PDB {result.pdb_id} ({result.ligand.resname})</h1>
    <div class="meta">{result.na_type.value} &middot; {result.binding_mode.value} &middot; 1.5 &Aring; Bathymetric Terraces &middot; 1:1 &Aring;-Locked Projections</div>
  </div>
  <div class="readout" id="coordReadout">Hover any view &middot; X: 0.00 &Aring; &nbsp; Y: 0.00 &Aring; &nbsp; Z: 0.00 &Aring;</div>
</div>

<div class="grid">
  <div class="panel">
    <div class="ptitle"><span><span class="let">a</span>XY Bathymetric Plan</span><span class="sub">z &le; {vol.proj_xy.w_cut:+.1f} &Aring;</span></div>
    <div class="viewport" id="vp-xy">
      <img src="data:image/png;base64,{xy_b64}" width="{xy_w}" height="{xy_h}" alt="XY Plan View" />
      <div class="xh-v" id="xy-v"></div><div class="xh-h" id="xy-h"></div><div class="pin" id="xy-p"></div>
    </div>
  </div>

  <div class="panel">
    <div class="ptitle"><span><span class="let">b</span>YZ Transverse (B&ndash;B')</span><span class="sub">Y locked 1:1</span></div>
    <div class="viewport" id="vp-yz">
      <img src="data:image/png;base64,{yz_b64}" width="{yz_w}" height="{yz_h}" alt="YZ Transverse View" />
      <div class="xh-v" id="yz-v"></div><div class="xh-h" id="yz-h"></div><div class="pin" id="yz-p"></div>
    </div>
  </div>

  <div class="panel">
    <div class="ptitle"><span><span class="let">c</span>XZ Longitudinal (C&ndash;C')</span><span class="sub">X locked 1:1</span></div>
    <div class="viewport" id="vp-xz">
      <img src="data:image/png;base64,{xz_b64}" width="{xz_w}" height="{xz_h}" alt="XZ Longitudinal View" />
      <div class="xh-v" id="xz-v"></div><div class="xh-h" id="xz-h"></div><div class="pin" id="xz-p"></div>
    </div>
  </div>

  <div class="panel tel">
    <div class="ptitle"><span><span class="let">d</span>Pocket Telemetry</span><span class="sub">PCA Frame (&Aring;)</span></div>
    <div class="bar-row">
      <div class="bar-hdr"><span>3D Solid-Angle Enclosure</span><b>{tel.solid_angle_enclosure_pct:.1f}%</b></div>
      <div class="bar-track"><div style="width:{tel.solid_angle_enclosure_pct:.1f}%;background:#3C5488;"></div></div>
    </div>
    <div class="bar-row">
      <div class="bar-hdr"><span>Floor / Roof Balance</span><b>Floor {tel.floor_share_pct:.0f}% &middot; Roof {tel.roof_share_pct:.0f}%</b></div>
      <div class="bar-track">
        <div style="width:{tel.floor_share_pct:.1f}%;background:#8E877B;"></div>
        <div style="width:{tel.roof_share_pct:.1f}%;background:#4DBBD5;"></div>
      </div>
    </div>
    <div class="bar-row">
      <div class="bar-hdr"><span>Pocket Wall Chemistry</span><b>Base {tel.base_lining_pct:.0f}% &middot; {sugar_lbl} {tel.sugar_lining_pct:.0f}% &middot; PO<sub>4</sub><sup>&minus;</sup> {tel.phosphate_lining_pct:.0f}%</b></div>
      <div class="bar-track">
        <div style="width:{tel.base_lining_pct:.1f}%;background:#3C5488;"></div>
        <div style="width:{tel.sugar_lining_pct:.1f}%;background:#00A087;"></div>
        <div style="width:{tel.phosphate_lining_pct:.1f}%;background:#E64B35;"></div>
      </div>
    </div>
    <div class="kv-grid">
      <div class="kv"><span>Cavity L&times;W&times;D</span><b>{tel.cavity_length_a:.1f}&times;{tel.cavity_width_a:.1f}&times;{tel.cavity_depth_a:.1f} &Aring;</b></div>
      <div class="kv"><span>Pocket Residues</span><b>{tel.n_pocket_nt} nt</b></div>
      <div class="kv"><span>SASA Buriedness</span><b>{tel.mean_buriedness_pct:.0f}%</b></div>
      <div class="kv"><span>H-Bonds / &pi;-Stacks</span><b>{c.get('hydrogen_bond', 0)} / {c.get('pi_stacking', 0)}</b></div>
      <div class="kv"><span>Metal Ions / Waters</span><b>{tel.n_metals} / {tel.n_waters}</b></div>
      <div class="kv"><span>Assembly</span><b>{result.assembly_used.upper()}</b></div>
    </div>
    <div class="nearest" id="nearestBox"><strong>Nearest 3D Feature:</strong> Move cursor across XY, YZ, or XZ to sync 3-axis crosshairs.</div>
    <div class="hint">Click any viewport to pin/unpin the synchronized 3D marker across all three orthographic planes.</div>
  </div>
</div>

<script>
const DATA = {json.dumps(atlas_payload)};
let state = {{ x: 0, y: 0, z: DATA.z_cut, pinned: false }};

const el = id => document.getElementById(id);
function norm(v, b) {{ return Math.max(0, Math.min(1, (v - b[0]) / (b[1] - b[0]))); }}
function unnorm(f, b) {{ return b[0] + Math.max(0, Math.min(1, f)) * (b[1] - b[0]); }}

function renderCrosshairs() {{
  const fx = norm(state.x, DATA.bx) * 100;
  const fy = (1 - norm(state.y, DATA.by)) * 100;
  const fz_h = norm(state.z, DATA.bz) * 100;
  const fz_v = (1 - norm(state.z, DATA.bz)) * 100;

  const sets = [
    ['xy', fx, fy],
    ['yz', fz_h, fy],
    ['xz', fx, fz_v],
  ];
  for (const [k, px, py] of sets) {{
    el(k + '-v').style.display = 'block';
    el(k + '-h').style.display = 'block';
    el(k + '-p').style.display = 'block';
    el(k + '-v').style.left = px + '%';
    el(k + '-h').style.top = py + '%';
    el(k + '-p').style.left = px + '%';
    el(k + '-p').style.top = py + '%';
  }}

  const tag = state.pinned ? '[PINNED] ' : '';
  el('coordReadout').textContent =
    `${{tag}}X: ${{state.x.toFixed(2)}} Å   Y: ${{state.y.toFixed(2)}} Å   Z: ${{state.z.toFixed(2)}} Å`;

  let best = null, bestD = 1e9;
  for (const f of DATA.features) {{
    const d = Math.hypot(f.x - state.x, f.y - state.y, f.z - state.z);
    if (d < bestD) {{ bestD = d; best = f; }}
  }}
  if (best) {{
    el('nearestBox').innerHTML =
      `<strong>Nearest 3D Feature:</strong> ${{best.label}} <em>(${{best.kind}})</em> &middot; d = ${{bestD.toFixed(2)}} &Aring; ` +
      `<span style="color:{muted}">[${{best.x}}, ${{best.y}}, ${{best.z}}]</span>`;
  }}
}}

function bindViewport(id, mode) {{
  const vp = el(id);
  vp.addEventListener('mousemove', ev => {{
    if (state.pinned) return;
    const r = vp.getBoundingClientRect();
    const u = (ev.clientX - r.left) / r.width;
    const v = 1 - (ev.clientY - r.top) / r.height;
    if (mode === 'xy') {{ state.x = unnorm(u, DATA.bx); state.y = unnorm(v, DATA.by); }}
    if (mode === 'yz') {{ state.z = unnorm(u, DATA.bz); state.y = unnorm(v, DATA.by); }}
    if (mode === 'xz') {{ state.x = unnorm(u, DATA.bx); state.z = unnorm(v, DATA.bz); }}
    renderCrosshairs();
  }});
  vp.addEventListener('click', ev => {{
    state.pinned = !state.pinned;
    renderCrosshairs();
  }});
}}

bindViewport('vp-xy', 'xy');
bindViewport('vp-yz', 'yz');
bindViewport('vp-xz', 'xz');
renderCrosshairs();
</script>
</body>
</html>
"""
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
