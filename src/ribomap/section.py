"""Tomographic 3D Pocket Cross-Section (`--diagrams section`) for RiboMap.

Pure-NumPy/Matplotlib architectural slice through any RNA, dsDNA, or G-Quadruplex pocket:
- Panel a (top-left): Whole-nucleic-acid side orientation showing exact tomographic slice slab
- Panel b (bottom-left): Lifted front lid / roof ceiling contacts (z > z_cut)
- Panel c (top-right): Main tomographic XY cross-section (multi-scale AO, 2 Å contours, mineral wall tint)
- Panel d (bottom-right): 1:1 Å-locked longitudinal canyon depth profile (X vs Z floor & roof arch)
"""

from __future__ import annotations

import pathlib

import matplotlib
import matplotlib.axes
import matplotlib.figure
import matplotlib.patches as mpatches
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ribomap.atlas import (
    _draw_3d_ligand_projected,
    _draw_ortho_terrain,
    _draw_pocket_nt_callouts,
)
from ribomap.models import AnalysisResult
from ribomap.themes import ColorTheme, get_theme
from ribomap.volumetric import (
    PocketVolume,
    _extract_ortho_projection,
    compute_pocket_volume,
)


def _draw_whole_orientation_panel(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
) -> None:
    """Panel a: Whole-nucleic-acid XZ side orientation with highlighted tomographic slice slab."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    all_pts = [pts for pts in vol.all_na_xyz.values() if len(pts) > 0]
    if all_pts:
        cat = np.vstack(all_pts + [vol.lig_xyz])
    else:
        cat = vol.lig_xyz

    x_min, x_max = float(cat[:, 0].min()) - 4.0, float(cat[:, 0].max()) + 4.0
    z_min, z_max = float(cat[:, 2].min()) - 4.0, float(cat[:, 2].max()) + 4.0
    # Match display aspect ratio cleanly so panel letter sits at top
    span = max(x_max - x_min, z_max - z_min, 16.0)
    cx = 0.5 * (x_min + x_max)
    cz = 0.5 * (z_min + z_max)
    ax.set_xlim(cx - 0.55 * span, cx + 0.55 * span)
    ax.set_ylim(cz - 0.50 * span, cz + 0.58 * span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("N")

    # Draw subtle whole-nucleic-acid backbone traces in architectural slate-gray
    ch_cols = ["#8C96A4", "#A4AEB9", "#6F7C8C", "#B0B8C2"] if not theme.is_dark else ["#5C687A", "#738196"]
    for idx_ch, (ch, pts) in enumerate(vol.all_na_xyz.items()):
        if len(pts) < 2:
            continue
        col = ch_cols[idx_ch % len(ch_cols)]
        ax.plot(pts[:, 0], pts[:, 2], color=col, lw=1.6, solid_capstyle="round", alpha=0.82, zorder=2)
        ax.scatter(pts[:, 0], pts[:, 2], s=6.5, color=col, edgecolors="none", alpha=0.72, zorder=3)

    # Highlight pocket nucleotides
    p_pts = np.array(list(vol.pocket_nt_xyz.values()), dtype=float) if vol.pocket_nt_xyz else np.zeros((0, 3))
    if len(p_pts) > 0:
        ax.scatter(p_pts[:, 0], p_pts[:, 2], s=14, color="#00A087", edgecolors=theme.canvas_bg, lw=0.45, zorder=4)

    # Highlight bound ligand cluster
    ax.scatter(vol.lig_xyz[:, 0], vol.lig_xyz[:, 2], s=12, color="#E64B35", edgecolors=theme.canvas_bg, lw=0.35, zorder=5)

    # Tomographic cut-slab box (bounds_x × bounds_z) + exact XY slice plane dashed line!
    bx0, bx1 = vol.bounds_x
    bz0, bz1 = vol.bounds_z
    rect = mpatches.Rectangle(
        (bx0, bz0),
        bx1 - bx0,
        bz1 - bz0,
        facecolor="#3C5488",
        edgecolor="#3C5488",
        linewidth=0.85,
        linestyle="--",
        alpha=0.07,
        zorder=1,
    )
    ax.add_patch(rect)
    rect_rim = mpatches.Rectangle(
        (bx0, bz0),
        bx1 - bx0,
        bz1 - bz0,
        facecolor="none",
        edgecolor="#3C5488",
        linewidth=0.85,
        linestyle="--",
        alpha=0.80,
        zorder=6,
    )
    ax.add_patch(rect_rim)
    ax.plot([bx0, bx1], [vol.proj_xy.w_cut, vol.proj_xy.w_cut], color="#E64B35", lw=1.05, ls="-", alpha=0.90, zorder=7)
    ax.text(
        bx1 + 0.6,
        vol.proj_xy.w_cut,
        "Cut",
        fontsize=5.0,
        fontweight="bold",
        color="#E64B35",
        va="center",
        ha="left",
        zorder=8,
    )

    ax.text(0.0, 1.02, "a", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=theme.text_primary, va="bottom", ha="left")
    ax.text(0.11, 1.02, f"Whole {result.na_type.value} Orientation", transform=ax.transAxes, fontsize=6.4, fontweight="medium", color=theme.text_primary, va="bottom", ha="left")


def _draw_lifted_lid_panel(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
    mineral_tint: bool = True,
) -> None:
    """Panel b: Zoomed lifted front lid showing overhanging ceiling nucleotides (z > z_cut)."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xlim(vol.bounds_x)
    ax.set_ylim(vol.bounds_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("N")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    # Extract inverted ceiling bathymetry looking UP into the lifted lid (z >= z_cut)!
    proj_lid = _extract_ortho_projection(
        vol.sdf,
        vol.chem_grid,
        vol.xs,
        vol.ys,
        vol.zs,
        axis_order=(0, 1, 2),
        w_cut=vol.proj_xy.w_cut,
        look_from_positive=False,
    )
    _draw_ortho_terrain(ax, proj_lid, theme, terrace_step=2.0, show_roof_arch=False, mineral_tint=mineral_tint)

    # Subtle ghost footprint of ligand sticks underneath the lifted lid for spatial reference
    xyz = vol.lig_xyz
    ghost_col = "#8C98A8" if not theme.is_dark else "#6D7A8C"
    for i, j, _ in result.ligand.bonds:
        ax.plot(
            [float(xyz[i, 0]), float(xyz[j, 0])],
            [float(xyz[i, 1]), float(xyz[j, 1])],
            color=ghost_col,
            lw=0.95,
            ls="--",
            alpha=0.55,
            zorder=8,
        )

    # Label ONLY ceiling nucleotides sitting above the cut plane (z > z_cut + 0.25 Å)!
    lid_nts = [
        (uid, p)
        for uid, p in vol.pocket_nt_xyz.items()
        if float(p[2]) > vol.proj_xy.w_cut + 0.20 and uid in result.nucleotides
    ]
    lid_nts.sort(key=lambda item: -float(item[1][2]))
    placed_lid: list[tuple[float, float]] = []
    for uid, p in lid_nts[:6]:
        u0, v0 = float(p[0]), float(p[1])
        if not (vol.bounds_x[0] + 1.2 <= u0 <= vol.bounds_x[1] - 1.2 and vol.bounds_y[0] + 1.0 <= v0 <= vol.bounds_y[1] - 1.0):
            continue
        if any(abs(u0 - pu) < 2.6 and abs(v0 - pv) < 1.3 for pu, pv in placed_lid):
            continue
        placed_lid.append((u0, v0))
        nt = result.nucleotides[uid]
        ax.text(
            u0,
            v0,
            nt.display_label,
            fontsize=5.1,
            fontfamily="Courier",
            fontweight="bold",
            color="#3C5488" if not theme.is_dark else "#8FA7D4",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.14,rounding_size=0.12",
                facecolor=theme.canvas_bg,
                edgecolor="#3C5488",
                lw=0.55,
                ls="--",
                alpha=0.90,
            ),
            zorder=15,
            clip_on=True,
        )

    if not lid_nts:
        ax.text(
            0.5,
            0.5,
            "Open Solvent Face\n(No Overhanging Roof)",
            transform=ax.transAxes,
            fontsize=5.5,
            color=theme.text_muted,
            ha="center",
            va="center",
            zorder=16,
        )

    ax.text(0.0, 1.02, "b", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=theme.text_primary, va="bottom", ha="left")
    ax.text(0.11, 1.02, f"Lifted Front Lid (z > {vol.proj_xy.w_cut:+.1f} Å)", transform=ax.transAxes, fontsize=6.4, fontweight="medium", color=theme.text_primary, va="bottom", ha="left")


def _draw_canyon_depth_profile(
    ax: matplotlib.axes.Axes,
    result: AnalysisResult,
    vol: PocketVolume,
    theme: ColorTheme,
) -> None:
    """Panel d: 1:1 Å-locked longitudinal canyon depth profile (X vs Z floor bedrock & roof arch)."""
    ax.set_facecolor(theme.canvas_bg)
    ax.set_xlim(vol.bounds_x)
    ax.set_ylim(vol.bounds_z)
    ax.set_aspect("equal", adjustable="box")

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.panel_border)
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(axis="both", labelsize=5.0, colors=theme.text_muted, length=2.2, width=0.5, pad=1.8)
    ax.set_xlabel("X Longitudinal Canyon Axis (Å)", fontsize=5.3, color=theme.text_muted, labelpad=2.0)
    ax.set_ylabel("Z Depth (Å)", fontsize=5.3, color=theme.text_muted, labelpad=2.0)

    # Extract canyon slab within |y| <= 1.6 Å along the ligand core to compute crisp floor & roof profiles!
    xs = vol.xs
    ys = vol.ys
    zs = vol.zs
    y_slab = np.abs(ys) <= 1.6
    if not np.any(y_slab):
        y_slab = np.zeros(len(ys), dtype=bool)
        y_slab[len(ys) // 2] = True

    # Minimum SDF across the narrow longitudinal corridor -> solid wall/floor/roof envelope
    slab_sdf = vol.sdf[:, y_slab, :].min(axis=1)  # (Nx, Nz)
    solid = slab_sdf <= 0.0
    k_mid = int(np.argmin(np.abs(zs - vol.proj_xy.w_cut)))

    # Floor profile: highest z <= z_cut that is solid; Roof profile: lowest z > z_cut that is solid!
    # Mask out solid-wall regions where the slice plane itself is inside nucleic acid masonry (no open cavity!)
    z_floor = np.full(len(xs), np.nan)
    z_roof = np.full(len(xs), np.nan)
    for ix in range(len(xs)):
        if solid[ix, k_mid]:
            continue
        below_idx = np.where(solid[ix, : k_mid + 1])[0]
        if len(below_idx) > 0:
            z_floor[ix] = float(zs[below_idx[-1]])
        above_idx = np.where(solid[ix, k_mid + 1 :])[0]
        if len(above_idx) > 0:
            z_roof[ix] = float(zs[k_mid + 1 + above_idx[0]])

    # Also render faint XZ terrain backdrop underneath for seamless 3D geological context!
    _draw_ortho_terrain(ax, vol.proj_xz, theme, terrace_step=2.0, show_roof_arch=False, mineral_tint=True)

    # Bold architectural canyon floor & roof arch curves!
    floor_col = "#33312E" if not theme.is_dark else "#CBD4E1"
    roof_col = "#3C5488" if not theme.is_dark else "#68B5DA"
    if np.any(~np.isnan(z_floor)):
        ax.plot(xs, z_floor, color=floor_col, lw=1.25, zorder=7)
    if np.any(~np.isnan(z_roof)):
        ax.plot(xs, z_roof, color=roof_col, lw=1.15, ls="--", zorder=7)

    # Exact XY cut-plane line
    ax.axhline(vol.proj_xy.w_cut, color="#E64B35", lw=0.75, ls=":", alpha=0.75, zorder=6)

    # Draw 3D ligand sticks + metals + waters floating inside the canyon!
    _draw_3d_ligand_projected(ax, result, vol, theme, u_idx=0, v_idx=2, w_idx=1, bond_lw=1.55)
    _draw_pocket_nt_callouts(
        ax, result, vol, theme, u_idx=0, v_idx=2, w_idx=1, w_cut=vol.proj_xz.w_cut,
        max_labels=6, xlim=vol.bounds_x, ylim=vol.bounds_z,
    )

    # Annotate cavity clearance / intercalation rise inside the canyon if clearly measurable
    valid_both = (~np.isnan(z_floor)) & (~np.isnan(z_roof)) & (np.abs(xs) <= 4.5)
    if np.any(valid_both):
        gaps = z_roof[valid_both] - z_floor[valid_both]
        idx_c = np.where(valid_both)[0][int(np.argmax(gaps))]
        xc_a = float(xs[idx_c])
        zf_a, zr_a = float(z_floor[idx_c]), float(z_roof[idx_c])
        if zr_a - zf_a >= 2.4:
            ax.annotate(
                "",
                xy=(vol.bounds_x[1] - 1.1, zf_a),
                xytext=(vol.bounds_x[1] - 1.1, zr_a),
                arrowprops=dict(arrowstyle="<->", color="#E64B35", lw=0.85, mutation_scale=7.0),
                zorder=16,
            )
            ax.text(
                vol.bounds_x[1] - 1.35,
                0.5 * (zf_a + zr_a),
                f"{zr_a - zf_a:.1f} Å",
                fontsize=5.2,
                fontweight="bold",
                color="#E64B35",
                ha="right",
                va="center",
                bbox=dict(boxstyle="round,pad=0.10", facecolor=theme.canvas_bg, edgecolor="none", alpha=0.88),
                zorder=17,
            )

    ax.text(0.0, 1.03, "d", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=theme.text_primary, va="bottom", ha="left")
    ax.text(
        0.055,
        1.03,
        "1:1 Å-Locked Longitudinal Canyon Depth Profile (X vs Z)",
        transform=ax.transAxes,
        fontsize=6.4,
        fontweight="medium",
        color=theme.text_primary,
        va="bottom",
        ha="left",
    )


def render_tomographic_section(
    result: AnalysisResult,
    output_path: str | pathlib.Path | None = None,
    theme: str | ColorTheme = "publication",
    vol: PocketVolume | None = None,
    dpi: int = 300,
    section_color: str = "mineral",
) -> matplotlib.figure.Figure:
    """Render the 4-panel Tomographic 3D Pocket Cross-Section (`--diagrams section`).

    - a (top-left): Whole-nucleic-acid orientation with cut slab
    - b (bottom-left): Lifted front lid (ceiling contacts)
    - c (top-right): Main tomographic architectural cross-section (multi-scale AO + 2 Å contours)
    - d (bottom-right): 1:1 Å-locked longitudinal canyon depth profile (X vs Z)
    """
    t = get_theme(theme) if isinstance(theme, str) else theme
    vol = vol or compute_pocket_volume(result)
    mineral_tint = section_color.strip().lower() != "monochrome"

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

    # Nature double-column width (183 mm = 7.20 in); right column X-locked between c (XY) and d (XZ)!
    fig_w = 7.20
    right_w = fig_w * 0.62
    in_per_ang = right_w / dx
    usable_h = (dy + dz) * in_per_ang
    fig_h = float(np.clip(usable_h / 0.84, 5.0, 7.6))

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.44, 1.0],
        height_ratios=[dy, dz],
        left=0.025,
        right=0.985,
        top=0.925,
        bottom=0.065,
        wspace=0.11,
        hspace=0.17,
    )

    ax_ori = fig.add_subplot(gs[0, 0])
    ax_lid = fig.add_subplot(gs[1, 0])
    ax_sec = fig.add_subplot(gs[0, 1])
    ax_can = fig.add_subplot(gs[1, 1])

    # Panel a: Whole-NA orientation
    _draw_whole_orientation_panel(ax_ori, result, vol, t)

    # Panel b: Lifted front lid
    _draw_lifted_lid_panel(ax_lid, result, vol, t, mineral_tint=mineral_tint)

    # Panel c: Main Tomographic Architectural Cross-Section (2.0 Å contours + AO + mineral wall tint!)
    ax_sec.set_facecolor(t.canvas_bg)
    ax_sec.set_xlim(vol.bounds_x)
    ax_sec.set_ylim(vol.bounds_y)
    ax_sec.set_aspect("equal", adjustable="box")
    for side in ("top", "right"):
        ax_sec.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_sec.spines[side].set_color(t.panel_border)
        ax_sec.spines[side].set_linewidth(0.55)
    ax_sec.tick_params(axis="both", labelsize=5.0, colors=t.text_muted, length=2.2, width=0.5, pad=1.8)
    ax_sec.set_ylabel("Y Transverse (Å)", fontsize=5.3, color=t.text_muted, labelpad=2.0)

    _draw_ortho_terrain(ax_sec, vol.proj_xy, t, terrace_step=2.0, show_roof_arch=True, mineral_tint=mineral_tint)
    _draw_3d_ligand_projected(ax_sec, result, vol, t, u_idx=0, v_idx=1, w_idx=2, bond_lw=1.75)
    _draw_pocket_nt_callouts(
        ax_sec, result, vol, t, u_idx=0, v_idx=1, w_idx=2, w_cut=vol.proj_xy.w_cut,
        max_labels=10, xlim=vol.bounds_x, ylim=vol.bounds_y,
    )

    # Canyon slice axis line y = 0 matching Panel d directly beneath!
    ax_sec.axhline(0.0, color="#E64B35", lw=0.65, ls=":", alpha=0.65, zorder=6)
    ax_sec.text(
        vol.bounds_x[1] - 0.45,
        0.35,
        "Canyon Slice (y = 0)",
        fontsize=5.0,
        color="#E64B35",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.10", facecolor=t.canvas_bg, edgecolor="none", alpha=0.84),
        zorder=17,
    )

    # 5 Å scale bar
    sb_x0 = vol.bounds_x[0] + 0.85
    sb_y0 = vol.bounds_y[0] + 0.85
    ax_sec.plot([sb_x0, sb_x0 + 5.0], [sb_y0, sb_y0], color=t.text_primary, lw=1.4, solid_capstyle="butt", zorder=18)
    ax_sec.text(sb_x0 + 2.5, sb_y0 + 0.30, "5 Å", fontsize=5.2, fontweight="bold", color=t.text_primary, ha="center", va="bottom", zorder=18)

    tel = vol.telemetry
    ax_sec.text(0.0, 1.025, "c", transform=ax_sec.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_sec.text(
        0.055,
        1.025,
        f"Tomographic Cross-Section — PDB {result.pdb_id} · {result.ligand.resname}  "
        f"(2 Å contours · {tel.solid_angle_enclosure_pct:.0f}% enclosed)",
        transform=ax_sec.transAxes,
        fontsize=6.4,
        fontweight="medium",
        color=t.text_primary,
        va="bottom",
        ha="left",
    )

    # Panel d: 1:1 X-locked Longitudinal Canyon Depth Profile
    _draw_canyon_depth_profile(ax_can, result, vol, t)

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
