"""Publication-quality Matplotlib vector renderer for RiboMap Pocket + Fold diagrams."""

from __future__ import annotations

import math
import pathlib
from collections import defaultdict

import matplotlib
import matplotlib.axes
import matplotlib.figure
import matplotlib.patches as mpatches
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ribomap.atlas import export_atlas_html, render_pocket_atlas
from ribomap.biophysics import compute_biophysical_profile
from ribomap.diagrams import (
    render_chord,
    render_contour,
    render_energy,
    render_pharmacophore,
)
from ribomap.fold_renderer import render_fold_context
from ribomap.lattice import render_pocket_lattice
from ribomap.layout import NodeLayout, PocketLayout, compute_pocket_layout
from ribomap.section import render_tomographic_section
from ribomap.selectivity import render_selectivity_figure
from ribomap.models import (
    AnalysisResult,
    BindingMode,
    Interaction,
    InteractionType,
    LWEdge,
    MetalIon,
    Nucleotide,
    NucleotideMoiety,
    StackingFace,
    WaterMolecule,
)
from ribomap.themes import ColorTheme, get_theme


class RiboMapRenderer:
    """Render publication-ready 2D nucleic acid–ligand interaction maps (PNG, SVG, PDF)."""

    def __init__(self, theme: str | ColorTheme = "default") -> None:
        self.theme: ColorTheme = get_theme(theme) if isinstance(theme, str) else theme

    def render(
        self,
        result: AnalysisResult,
        output_path: str | pathlib.Path | None = None,
        diagrams: str = "both",  # "pocket" | "fold" | "both"
        dpi: int = 300,
        title: str | None = None,
        show_legend: bool = True,
        show_backbone_arcs: bool = True,
        show_pocket_contour: bool = True,
        show_distances: bool = True,
        section_color: str = "mineral",
    ) -> matplotlib.figure.Figure:
        """Render the RiboMap figure and optionally save to PNG, SVG, or PDF."""
        t = self.theme
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
                "mathtext.fontset": "custom",
                "mathtext.rm": "Arial",
                "mathtext.it": "Arial:italic",
                "mathtext.bf": "Arial:bold",
                "svg.fonttype": "none",  # Editable vector text (Nature_Figure_SKILL §19)
                "pdf.fonttype": 42,
            }
        )

        mode = diagrams.strip().lower()
        if mode == "modern":
            mode = "pocket"

        if mode == "atlas":
            return render_pocket_atlas(
                result=result,
                output_path=output_path,
                theme=t,
                dpi=dpi,
                mineral_tint=(section_color.strip().lower() != "monochrome"),
            )

        if mode == "section":
            return render_tomographic_section(
                result=result,
                output_path=output_path,
                theme=t,
                dpi=dpi,
                section_color=section_color,
            )

        if mode == "lattice":
            return render_pocket_lattice(
                result=result,
                output_path=output_path,
                theme=t,
                dpi=dpi,
            )

        if mode == "selectivity":
            return render_selectivity_figure(
                result=result,
                output_path=output_path,
                theme=t,
                dpi=dpi,
            )

        # True Nature physical figure dimensions (183 mm = 7.20 in double-column,
        # 120 mm = 4.72 in 1.5-column) so 8 pt bold panel letters and 5–7 pt text
        # render at exact print-ready Nature scale without unintended scaling!
        if mode == "plate":
            fig = plt.figure(figsize=(10.8, 7.2), facecolor=t.canvas_bg)
            gs = fig.add_gridspec(
                2,
                3,
                left=0.015,
                right=0.985,
                top=0.975,
                bottom=0.02,
                wspace=0.06,
                hspace=0.10,
            )
            bio = compute_biophysical_profile(result)

            ax_a = fig.add_subplot(gs[0, 0])
            layout = compute_pocket_layout(result)
            self._draw_pocket_map(
                ax=ax_a,
                result=result,
                layout=layout,
                show_backbone_arcs=show_backbone_arcs,
                show_pocket_contour=show_pocket_contour,
                show_distances=show_distances,
                panel_prefix="a",
                compact=True,
            )
            render_pharmacophore(fig.add_subplot(gs[0, 1]), result, t, bio=bio, panel_letter="b", compact=True)
            render_contour(fig.add_subplot(gs[0, 2]), result, t, bio=bio, panel_letter="c", compact=True)
            render_chord(fig.add_subplot(gs[1, 0]), result, t, bio=bio, panel_letter="d", compact=True)
            render_energy(fig.add_subplot(gs[1, 1]), result, t, bio=bio, panel_letter="e", compact=True)
            render_fold_context(fig.add_subplot(gs[1, 2]), result, t, panel_letter="f", compact=True)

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

        if mode in ("pharmacophore", "contour", "chord", "energy"):
            fig_w, fig_h = (7.20, 4.45) if mode == "energy" else (5.80, 4.65)
            fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
            ax_main = fig.add_axes([0.02, 0.02, 0.96, 0.95])
            bio = compute_biophysical_profile(result)
            if mode == "pharmacophore":
                render_pharmacophore(ax_main, result, t, bio=bio)
            elif mode == "contour":
                render_contour(ax_main, result, t, bio=bio)
            elif mode == "chord":
                render_chord(ax_main, result, t, bio=bio)
            elif mode == "energy":
                render_energy(ax_main, result, t, bio=bio)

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

        if mode == "both":
            # Exact Nature Double-Column width (183 mm = 7.20 in)
            fig_w, fig_h = 7.20, 4.35
            fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
            gs = fig.add_gridspec(
                2,
                2,
                height_ratios=[0.88, 0.12],
                width_ratios=[1.46, 1.0],
                left=0.015,
                right=0.985,
                top=0.98,
                bottom=0.015,
                wspace=0.04,
                hspace=0.02,
            )
            ax_head = None
            ax_pocket = fig.add_subplot(gs[0, 0])
            ax_fold = fig.add_subplot(gs[0, 1])
            ax_leg = fig.add_subplot(gs[1, :])
        elif mode == "pocket":
            fig_w, fig_h = 5.80, 4.85
            fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
            gs = fig.add_gridspec(
                2,
                1,
                height_ratios=[0.88, 0.12],
                left=0.02,
                right=0.98,
                top=0.98,
                bottom=0.015,
                hspace=0.02,
            )
            ax_head = None
            ax_pocket = fig.add_subplot(gs[0, 0])
            ax_fold = None
            ax_leg = fig.add_subplot(gs[1, 0])
        elif mode == "fold":
            fig_w, fig_h = 4.60, 4.70
            fig = plt.figure(figsize=(fig_w, fig_h), facecolor=t.canvas_bg)
            ax_head = None
            ax_pocket = None
            ax_fold = fig.add_axes([0.02, 0.02, 0.96, 0.96])
            ax_leg = None
        else:
            raise ValueError(
                f"Unknown diagrams mode '{diagrams}'. Choose from: "
                "modern, pocket, pharmacophore, contour, chord, energy, fold, both, plate, atlas, section, lattice, selectivity."
            )

        # 1. Optional compact header ONLY if user explicitly passed a custom --title
        if ax_head is not None:
            self._draw_header(ax_head, result, title)

        # 2. Panel A: Pocket Contact Map
        if ax_pocket is not None:
            layout = compute_pocket_layout(result)
            self._draw_pocket_map(
                ax=ax_pocket,
                result=result,
                layout=layout,
                show_backbone_arcs=show_backbone_arcs,
                show_pocket_contour=show_pocket_contour,
                show_distances=show_distances,
                panel_prefix="a" if mode == "both" else "",
            )

        # 3. Panel B: Whole-Fold Context
        if ax_fold is not None:
            render_fold_context(ax_fold, result, t, panel_letter="b" if mode == "both" else "")

        # 4. Crisp Unified Bottom Legend Strip
        if ax_leg is not None:
            if show_legend:
                self._draw_legend_bar(ax_leg, result)
            else:
                ax_leg.axis("off")

        if output_path is not None:
            out = pathlib.Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                out,
                dpi=dpi,
                facecolor=t.canvas_bg,
                edgecolor="none",
                bbox_inches="tight",
                pad_inches=0.12,
            )

        return fig

    @staticmethod
    def _format_pdb_title(raw_title: str) -> str:
        """Convert ALL-CAPS PDB titles into clean editorial sentence case preserving bio acronyms."""
        if not raw_title:
            return ""
        text = raw_title.strip()
        if text.isupper():
            text = text[0].upper() + text[1:].lower()
            replacements = {
                "dna": "DNA",
                "rna": "RNA",
                "tpp": "TPP",
                "atp": "ATP",
                "gtp": "GTP",
                "fmn": "FMN",
                "sam": "SAM",
                "braco19": "BRACO-19",
                "braco-19": "BRACO-19",
                "a-tract": "A-tract",
                "b-dna": "B-DNA",
                "g-quadruplex": "G-quadruplex",
                "e. coli": "E. coli",
                "d(cgcaaatttgcg)": "d(CGCAAATTTGCG)",
                "d(cgatcg)": "d(CGATCG)",
            }
            for src, dst in replacements.items():
                text = text.replace(src, dst)
        if len(text) > 108:
            text = text[:105].rstrip() + "…"
        return text

    def _draw_header(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        custom_title: str | None,
    ) -> None:
        """Draw a restrained Nature/PandaMap editorial header (no SaaS pills or UI chrome)."""
        t = self.theme
        ax.set_facecolor(t.canvas_bg)
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        main_title = custom_title or f"PDB {result.pdb_id}  ·  {result.ligand.resname}–{result.na_type.value} Complex"
        ax.text(
            0.0,
            0.74,
            main_title,
            fontsize=13.5,
            fontweight="bold",
            color=t.text_primary,
            va="center",
            ha="left",
        )

        sub = self._format_pdb_title(result.title)
        ax.text(
            0.0,
            0.28,
            sub,
            fontsize=8.4,
            color=t.text_muted,
            va="center",
            ha="left",
        )

        # Clean right-aligned typographic metadata (no dashboard pill chrome)
        counts = result.summary_counts()
        hb_n = counts.get("hydrogen_bond", 0)
        st_n = counts.get("pi_stacking", 0)
        mt_n = len(result.metals)

        ax.text(
            1.0,
            0.74,
            result.binding_mode.value,
            fontsize=9.2,
            fontweight="bold",
            color=t.text_primary,
            ha="right",
            va="center",
        )
        stat_parts = [f"{len(result.pocket_nt_uids)} pocket nt", f"{hb_n} H-bonds"]
        if st_n > 0:
            stat_parts.append(f"{st_n} π-stacks")
        if mt_n > 0:
            ion_str = ", ".join(sorted({m.charge_label for m in result.metals}))
            stat_parts.append(f"{mt_n}× {ion_str}")
        ax.text(
            1.0,
            0.28,
            "  ·  ".join(stat_parts),
            fontsize=8.2,
            color=t.text_muted,
            ha="right",
            va="center",
        )

        # Subtle editorial hairline rule beneath header
        ax.plot([0.0, 1.0], [0.02, 0.02], color=t.panel_border, linewidth=0.8, clip_on=False)

    def _draw_pocket_map(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        layout: PocketLayout,
        show_backbone_arcs: bool,
        show_pocket_contour: bool,
        show_distances: bool,
        panel_prefix: str,
        compact: bool = False,
    ) -> None:
        t = self.theme
        ax.set_facecolor(t.canvas_bg)
        # Expand xlim or ylim cleanly to match axes display aspect ratio (1:1 without warnings!)
        fig = ax.get_figure()
        pos = ax.get_position()
        box_aspect = (pos.width * fig.get_figwidth()) / max(pos.height * fig.get_figheight(), 1e-4)
        xmin, xmax = layout.xlim
        ymin, ymax = layout.ylim
        dx = xmax - xmin
        dy = ymax - ymin
        if dx / max(dy, 1e-4) < box_aspect:
            new_dx = dy * box_aspect
            pad = 0.5 * (new_dx - dx)
            xmin, xmax = xmin - pad, xmax + pad
        else:
            new_dy = dx / max(box_aspect, 1e-4)
            pad = 0.5 * (new_dy - dy)
            ymin, ymax = ymin - pad * 0.85, ymax + pad * 1.15
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        # Pure borderless open canvas (zero rectangular panel frames!)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Nature_Figure_SKILL.md panel heading: 8 pt bold lowercase letter + compact 6-7 pt title
        if panel_prefix:
            ax.text(
                0.012,
                0.988,
                panel_prefix.lower(),
                transform=ax.transAxes,
                fontsize=8.0,
                fontweight="bold",
                color=t.text_primary,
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
            f"PDB {result.pdb_id} · {result.ligand.resname} Pocket Map",
            transform=ax.transAxes,
            fontsize=6.8 if compact else 7.0,
            fontweight="medium",
            color=t.text_primary,
            va="top",
            ha="left",
            zorder=30,
        )
        mode_note = self._mode_annotation_line(result)
        ax.text(
            x_t,
            0.922 if compact else 0.935,
            mode_note,
            transform=ax.transAxes,
            fontsize=5.3 if compact else 5.8,
            color=t.text_muted,
            va="top",
            ha="left",
            zorder=30,
        )

        # Layer 1: Organic pocket / groove envelope or G-Quartet cyclic frame
        backdrop_obstacles: list[tuple[float, float, float, float]] = []
        if show_pocket_contour:
            backdrop_obstacles = self._draw_structural_backdrop(ax, result, layout)

        # Layer 2: 5' -> 3' strand-direction backbone arcs between sequence-adjacent pocket tiles
        if show_backbone_arcs:
            self._draw_backbone_arcs(ax, result, layout)

        # Layer 3: Chemical 2D ligand structure (RDKit CoordGen layout with aromatic highlights)
        self._draw_ligand(ax, result, layout)

        # Layer 4: Interaction vectors + Leontis-Westhof edge glyphs + collision-free distance pills
        self._draw_interactions(
            ax,
            result,
            layout,
            show_distances=show_distances,
            compact=compact,
            extra_obstacles=backdrop_obstacles,
        )

        # Layer 5: Metal hexagons & direct bridging water nodes
        for metal in result.metals:
            if metal.uid in layout.nodes:
                self._draw_metal_hexagon(ax, metal, layout.nodes[metal.uid])
        for wm in result.waters:
            if wm.uid in layout.nodes:
                self._draw_water_node(ax, wm, layout.nodes[wm.uid])

        # Layer 6: Signature 3-Part Nucleotide Tiles (Base + 2'-OH/2'-H Pentagon + PO4- Dot)
        active_moieties = self._collect_active_moieties(result)
        for uid in result.pocket_nt_uids:
            if uid in layout.nodes:
                self._draw_nucleotide_tile(
                    ax=ax,
                    nt=result.nucleotides[uid],
                    nd=layout.nodes[uid],
                    active_moieties=active_moieties[uid],
                    show_chain=(len(result.chain_order) > 1),
                )

    @staticmethod
    def _mode_annotation_line(result: AnalysisResult) -> str:
        if result.sandwiches:
            sw = result.sandwiches[0]
            ab = "/".join(result.nucleotides[u].display_label for u in sw.above_nts)
            bl = "/".join(result.nucleotides[u].display_label for u in sw.below_nts)
            return rf"$\pi$-Sandwich: {ab} || {sw.ligand_ring_label} || {bl}"
        if result.binding_mode == BindingMode.G_QUADRUPLEX:
            return r"Cyclic Hoogsteen–WC G-quartet + central $\mathrm{K^+}$"
        if result.binding_mode == BindingMode.DNA_MINOR_GROOVE:
            return "Unrolled antiparallel B-DNA minor groove"
        return result.binding_mode.value

    def _draw_structural_backdrop(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        layout: PocketLayout,
    ) -> list[tuple[float, float, float, float]]:
        """Draw mode-specific structural context backdrop and return any placed label obstacle boxes."""
        t = self.theme
        placed_obs: list[tuple[float, float, float, float]] = []

        # 1. G-Quadruplex cyclic Hoogsteen-WC quartet frame + ■/● glyphs + Groove I-IV labels
        if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
            lig_c3 = result.ligand.centroid
            top_t = min(result.g_tetrads, key=lambda g: float(np.linalg.norm(g.centroid - lig_c3)))
            pts = [
                np.array([layout.nodes[u].x, layout.nodes[u].y])
                for u in top_t.nucleotide_uids
                if u in layout.nodes
            ]
            if len(pts) == 4:
                poly = mpatches.Polygon(
                    pts,
                    closed=True,
                    facecolor=t.g_quartet_fill,
                    edgecolor=t.g_quartet_stroke,
                    linewidth=1.05,
                    linestyle="--",
                    alpha=0.55,
                    zorder=1,
                )
                ax.add_patch(poly)
                groove_names = ["Groove I", "Groove II", "Groove III", "Groove IV"]
                center_q = np.mean(pts, axis=0)
                for k in range(4):
                    p1 = pts[k]
                    p2 = pts[(k + 1) % 4]
                    seg = p2 - p1
                    d = float(np.linalg.norm(seg))
                    if d > 2.2:
                        u_dir = seg / d
                        # Cyclic Hoogsteen (■) and Watson-Crick (●) glyphs along each quartet edge!
                        gh = p1 + u_dir * (d * 0.40)
                        gw = p1 + u_dir * (d * 0.60)
                        ax.add_patch(
                            mpatches.RegularPolygon(
                                (gh[0], gh[1]), 4, radius=0.14, orientation=math.pi / 4,
                                facecolor=t.hbond_color, edgecolor=t.canvas_bg, lw=0.75, zorder=3,
                            )
                        )
                        ax.add_patch(
                            mpatches.Circle(
                                (gw[0], gw[1]), radius=0.115,
                                facecolor=t.hbond_color, edgecolor=t.canvas_bg, lw=0.75, zorder=3,
                            )
                        )
                        # Collision-free Groove I-IV label outside each edge midpoint
                        mid_e = 0.5 * (p1 + p2)
                        out_e = mid_e - center_q
                        out_e = out_e / (float(np.linalg.norm(out_e)) + 1e-6)
                        chosen_gp: np.ndarray | None = None
                        for out_d, tang_d in (
                            (0.88, 0.0),
                            (1.25, 0.0),
                            (0.95, 0.75),
                            (0.95, -0.75),
                            (1.45, 0.65),
                            (1.45, -0.65),
                        ):
                            cand = mid_e + out_e * out_d + u_dir * tang_d
                            # Ensure label stays inside panel limits with margin and clears all nodes & ligand
                            if not (
                                layout.xlim[0] + 0.8 < cand[0] < layout.xlim[1] - 0.8
                                and layout.ylim[0] + 0.5 < cand[1] < layout.ylim[1] - 1.5
                            ):
                                continue
                            clear = True
                            for nd in layout.nodes.values():
                                if abs(cand[0] - nd.x) < nd.width * 0.5 + 0.95 and abs(cand[1] - nd.y) < nd.height * 0.5 + 0.55:
                                    clear = False
                                    break
                            if clear:
                                chosen_gp = cand
                                break
                        if chosen_gp is not None:
                            ax.text(
                                chosen_gp[0],
                                chosen_gp[1],
                                groove_names[k],
                                fontsize=5.0,
                                color=t.text_muted,
                                ha="center",
                                va="center",
                                zorder=3,
                            )
                            placed_obs.append((float(chosen_gp[0]), float(chosen_gp[1]), 1.35, 0.48))
                # Subtle dotted coordination rays from central K+/Na+ channel ion to the quartet guanines
                for metal in result.metals:
                    if metal.uid in layout.nodes:
                        m_nd = layout.nodes[metal.uid]
                        _, m_ec = t.metal_colors.get(metal.element, ("#ECF7FA", "#3C5488"))
                        for u in top_t.nucleotide_uids:
                            if u in layout.nodes:
                                g_nd = layout.nodes[u]
                                ax.plot(
                                    [m_nd.x, g_nd.x],
                                    [m_nd.y, g_nd.y],
                                    color=m_ec,
                                    linewidth=0.75,
                                    linestyle=":",
                                    alpha=0.45,
                                    zorder=2,
                                )
            return placed_obs

        # 2. B-DNA Intercalation explicit boxed WC base-pair ceiling & floor bars (matching dna_g4_maps_showcase.html!)
        if result.binding_mode == BindingMode.DNA_INTERCALATION and result.intercalation_sites:
            site = result.intercalation_sites[0]
            for pair in (site.upper_pair, site.lower_pair):
                u1, u2 = pair
                if u1 in layout.nodes and u2 in layout.nodes:
                    n1, n2 = layout.nodes[u1], layout.nodes[u2]
                    ax.plot([n1.x, n2.x], [n1.y, n2.y], color=t.text_muted, linewidth=1.2, linestyle=":", alpha=0.65, zorder=2)
                    mid_x, mid_y = 0.5 * (n1.x + n2.x), 0.5 * (n1.y + n2.y)
                    ax.text(
                        mid_x, mid_y, "WC",
                        fontsize=5.0, fontweight="bold", color=t.text_muted, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.10", facecolor=t.canvas_bg, edgecolor="none"),
                        zorder=4,
                    )

        # 3. B-DNA Minor Groove antiparallel strand rails, curved groove walls, & displaced water spine!
        if result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_MAJOR_GROOVE):
            chains = list(result.chain_order.keys())[:2]
            if len(chains) == 2:
                for ch_idx, ch in enumerate(chains):
                    ch_nodes = [layout.nodes[u] for u in result.chain_order[ch] if u in layout.nodes]
                    if len(ch_nodes) >= 2:
                        ch_nodes.sort(key=lambda n: n.x)
                        xs_r = [n.x for n in ch_nodes]
                        ys_r = [n.y for n in ch_nodes]
                        ax.plot(xs_r, ys_r, color=t.backbone_arc, lw=1.25, zorder=2)
                        # Label 5' / 3' strand ends along the rails
                        first_uid = result.chain_order[ch][0]
                        is_ltr = ch_nodes[0].x <= ch_nodes[-1].x
                        l5 = "5'" if (ch_idx == 0) == is_ltr else "3'"
                        l3 = "3'" if l5 == "5'" else "5'"
                        ax.text(xs_r[0] - 1.15, ys_r[0], l5, fontsize=5.8, fontweight="bold", color=t.text_muted, ha="center", va="center", zorder=4)
                        ax.text(xs_r[-1] + 1.15, ys_r[-1], l3, fontsize=5.8, fontweight="bold", color=t.text_muted, ha="center", va="center", zorder=4)

                # Curved minor-groove wall contours (matching dna_g4_maps_showcase.html!)
                lpts = layout.ligand_coords
                gx = np.linspace(float(lpts[:, 0].min()) - 0.8, float(lpts[:, 0].max()) + 0.8, 36)
                t_u = np.linspace(-1.0, 1.0, 36)
                y_top_w = float(lpts[:, 1].max()) + 0.82 + 0.25 * (1.0 - t_u**2)
                y_bot_w = float(lpts[:, 1].min()) - 0.82 - 0.25 * (1.0 - t_u**2)
                for yw in (y_top_w, y_bot_w):
                    ax.plot(gx, yw, color=t.water_bridge_color, lw=4.5, alpha=0.14, solid_capstyle="round", zorder=1)
                    ax.plot(gx, yw, color=t.water_bridge_color, lw=0.9, alpha=0.72, solid_capstyle="round", zorder=2)
                # Displaced spine-of-hydration ghost waters underneath an unhydrated A-tract minor groove
                if result.binding_mode == BindingMode.DNA_MINOR_GROOVE and not result.waters:
                    for wx in np.linspace(float(lpts[:, 0].min()) + 1.1, float(lpts[:, 0].max()) - 1.1, 3):
                        ax.add_patch(
                            mpatches.Circle(
                                (float(wx), float(lpts[:, 1].mean())),
                                radius=0.42,
                                facecolor=t.water_fill,
                                edgecolor=t.water_stroke,
                                linewidth=0.75,
                                linestyle="--",
                                alpha=0.45,
                                zorder=2,
                            )
                        )
                return placed_obs

        # 4. Soft whisper-faint pocket contour ellipse around the central ligand
        lpts = layout.ligand_coords
        cx, cy = float(lpts[:, 0].mean()), float(lpts[:, 1].mean())
        w = max(float(lpts[:, 0].max() - lpts[:, 0].min()) + 2.3, 3.8)
        h = max(float(lpts[:, 1].max() - lpts[:, 1].min()) + 2.1, 3.0)
        contour = mpatches.Ellipse(
            (cx, cy),
            width=w,
            height=h,
            facecolor=t.pocket_fill,
            edgecolor=t.pocket_stroke,
            linewidth=0.65,
            linestyle="--",
            alpha=0.65,
            zorder=1,
        )
        ax.add_patch(contour)
        return placed_obs

    def _draw_backbone_arcs(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        layout: PocketLayout,
    ) -> None:
        """Draw delicate curved 5' -> 3' backbone arrows linking consecutive pocket nucleotides."""
        t = self.theme
        by_chain: dict[str, list[Nucleotide]] = defaultdict(list)
        for uid in result.pocket_nt_uids:
            if uid in layout.nodes:
                nt = result.nucleotides[uid]
                by_chain[nt.chain_id].append(nt)

        for ch, nts in by_chain.items():
            nts.sort(key=lambda x: (x.resseq, x.icode))
            for k in range(len(nts) - 1):
                nt1, nt2 = nts[k], nts[k + 1]
                gap = nt2.resseq - nt1.resseq
                if not (1 <= gap <= 2):
                    continue
                n1, n2 = layout.nodes[nt1.uid], layout.nodes[nt2.uid]
                p1 = np.array([n1.x, n1.y])
                p2 = np.array([n2.x, n2.y])
                dist = float(np.linalg.norm(p2 - p1))
                # Only connect reasonably neighboring tiles so arcs don't slash across the ligand
                if dist > 6.5 or dist < 0.8:
                    continue
                # Avoid arcs that pass directly through the ligand bounding center
                mid = 0.5 * (p1 + p2)
                if float(np.linalg.norm(mid)) < 1.35:
                    continue
                # Curve gently outward away from origin (0, 0)
                seg = p2 - p1
                cross_z = seg[0] * (-mid[1]) - seg[1] * (-mid[0])
                rad = 0.18 if cross_z >= 0 else -0.18
                arr = mpatches.FancyArrowPatch(
                    (n1.x, n1.y),
                    (n2.x, n2.y),
                    connectionstyle=f"arc3,rad={rad}",
                    arrowstyle="-|>,head_length=5.0,head_width=2.8",
                    shrinkA=22,
                    shrinkB=22,
                    color=t.backbone_arc,
                    linewidth=1.25,
                    linestyle="-" if gap == 1 else ":",
                    alpha=0.78,
                    zorder=3,
                )
                ax.add_patch(arr)

    def _draw_ligand(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        layout: PocketLayout,
    ) -> None:
        """Render publication-crisp 2D ligand chemistry (bonds, aromatic rings, heteroatom labels)."""
        t = self.theme
        lig = result.ligand
        pts = layout.ligand_coords

        # Build adjacency & bond lookup for implicit-H labeling and ring-side double bonds
        adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for i, j, order in lig.bonds:
            adj[i].append((j, order))
            adj[j].append((i, order))

        # Subtle highlighted fill for pi-stacked aromatic ligand rings!
        stacked_ring_idxs = {
            ix.ligand_ring_idx
            for ix in result.interactions
            if ix.interaction_type == InteractionType.PI_STACKING and ix.ligand_ring_idx is not None
        }
        ring_centers = [pts[r.atom_indices].mean(axis=0) for r in lig.rings]
        for r_idx, ring in enumerate(lig.rings):
            r_pts = pts[ring.atom_indices]
            is_stacked = r_idx in stacked_ring_idxs
            poly = mpatches.Polygon(
                r_pts,
                closed=True,
                facecolor=t.ligand_ring_highlight if is_stacked else t.panel_bg,
                edgecolor="none",
                alpha=0.75 if is_stacked else 0.0,
                zorder=4,
            )
            ax.add_patch(poly)

            # If aromatic ring has 1.5 bond orders (non-Kekulized 3D fallback), draw clean inner aromatic ring
            ring_orders = []
            for k in range(len(ring.atom_indices)):
                u = ring.atom_indices[k]
                v = ring.atom_indices[(k + 1) % len(ring.atom_indices)]
                for nb, o in adj[u]:
                    if nb == v:
                        ring_orders.append(o)
            if ring_orders and all(abs(o - 1.5) < 0.1 for o in ring_orders):
                rc = ring_centers[r_idx]
                rad = float(np.linalg.norm(r_pts - rc, axis=1).mean()) * 0.56
                inner_ring = mpatches.Circle(
                    (rc[0], rc[1]),
                    radius=rad,
                    facecolor="none",
                    edgecolor=t.ligand_bond,
                    linewidth=1.05,
                    linestyle="--",
                    alpha=0.70,
                    zorder=5,
                )
                ax.add_patch(inner_ring)

        # Draw crisp chemical bonds
        for i, j, order in lig.bonds:
            p1, p2 = pts[i], pts[j]
            v = p2 - p1
            length = float(np.linalg.norm(v))
            if length < 1e-4:
                continue
            perp = np.array([-v[1], v[0]]) / length

            if order >= 2.8:
                # Triple bond
                for shift in (-0.09, 0.0, 0.09):
                    s = perp * shift
                    ax.plot(
                        [p1[0] + s[0], p2[0] + s[0]],
                        [p1[1] + s[1], p2[1] + s[1]],
                        color=t.ligand_bond,
                        linewidth=1.55,
                        solid_capstyle="round",
                        zorder=6,
                    )
            elif order >= 1.8:
                # Check if bond belongs to a ring -> shift secondary double-bond line inward!
                parent_rc = None
                for r_idx, ring in enumerate(lig.rings):
                    if i in ring.atom_indices and j in ring.atom_indices:
                        parent_rc = ring_centers[r_idx]
                        break
                if parent_rc is not None:
                    # Primary outer bond + shorter inward parallel double bond
                    mid = 0.5 * (p1 + p2)
                    inward = parent_rc - mid
                    if float(np.dot(inward, perp)) < 0:
                        perp = -perp
                    ax.plot(
                        [p1[0], p2[0]],
                        [p1[1], p2[1]],
                        color=t.ligand_bond,
                        linewidth=1.9,
                        solid_capstyle="round",
                        zorder=6,
                    )
                    q1 = p1 + 0.14 * v + perp * 0.115
                    q2 = p2 - 0.14 * v + perp * 0.115
                    ax.plot(
                        [q1[0], q2[0]],
                        [q1[1], q2[1]],
                        color=t.ligand_bond,
                        linewidth=1.45,
                        solid_capstyle="round",
                        zorder=6,
                    )
                else:
                    # Symmetric exocyclic double bond (C=O, P=O, C=N)
                    for shift in (-0.062, 0.062):
                        s = perp * shift
                        ax.plot(
                            [p1[0] + s[0], p2[0] + s[0]],
                            [p1[1] + s[1], p2[1] + s[1]],
                            color=t.ligand_bond,
                            linewidth=1.65,
                            solid_capstyle="round",
                            zorder=6,
                        )
            else:
                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    color=t.ligand_bond,
                    linewidth=1.9,
                    solid_capstyle="round",
                    zorder=6,
                )

        # Draw crisp heteroatom labels with clean circular background masks (never crossed by bonds!)
        for idx, atom in enumerate(lig.atoms):
            el = atom.element
            if el == "C":
                continue
            p = pts[idx]
            label = self._format_atom_symbol(idx, el, adj[idx], lig.formal_charges.get(idx, 0), lig)
            color = t.atom_colors.get(el, t.ligand_bond)

            # Circular halo mask matching pocket backdrop
            rad = 0.21 if len(label) == 1 else (0.27 if len(label) == 2 else 0.33)
            mask = mpatches.Circle(
                (p[0], p[1]),
                radius=rad,
                facecolor=t.pocket_fill,
                edgecolor="none",
                alpha=0.96,
                zorder=7,
            )
            ax.add_patch(mask)
            ax.text(
                p[0],
                p[1],
                label,
                fontsize=6.2 if len(label) <= 2 else 5.4,
                fontweight="bold",
                color=color,
                ha="center",
                va="center",
                zorder=8,
            )

    @staticmethod
    def _format_atom_symbol(
        idx: int,
        element: str,
        neighbors: list[tuple[int, float]],
        charge: int,
        lig,
    ) -> str:
        """Render clean textbook heteroatom labels using Helvetica-safe mathtext."""
        val_sum = sum(1.5 if abs(o - 1.5) < 0.1 else o for _, o in neighbors)
        if element == "O":
            if charge < 0:
                return r"$\mathrm{O^-}$"
            if len(neighbors) == 1 and val_sum <= 1.1:
                return "OH"
            return "O"
        if element == "N":
            if charge > 0:
                if len(neighbors) == 1:
                    return r"$\mathrm{NH_3^+}$"
                return r"$\mathrm{N^+}$"
            if len(neighbors) == 1 and val_sum <= 1.1:
                return r"$\mathrm{NH_2}$"
            if len(neighbors) == 2 and val_sum <= 2.1:
                return "NH"
            if len(neighbors) == 2:
                in_5 = any(idx in r.atom_indices and len(r.atom_indices) == 5 for r in lig.rings)
                if in_5 and all(o < 1.8 for _, o in neighbors):
                    return "NH"
            return "N"
        if element == "S":
            return "S"
        if element == "P":
            return "P"
        return element.capitalize()

    def _draw_interactions(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
        layout: PocketLayout,
        show_distances: bool,
        compact: bool = False,
        extra_obstacles: list[tuple[float, float, float, float]] | None = None,
    ) -> None:
        """Draw all interaction vectors, Leontis–Westhof glyphs, and non-overlapping distance pills."""
        t = self.theme
        pts = layout.ligand_coords
        placed_labels: list[tuple[float, float, float, float]] = []
        # In compact 2x3 plates with very dense pockets (>14 contacts), suppress secondary distance text
        # (lines & LW glyphs still render cleanly!) to guarantee zero text clutter.
        show_secondary_dist = show_distances and not (compact and len(result.interactions) > 14)

        # Seed obstacle boxes with ALL placed nodes (tiles + corner badges, metals, waters) and heteroatoms
        # so NO distance pill EVER overlaps a nucleotide badge, water circle, or ligand atom!
        obstacles: list[tuple[float, float, float, float]] = list(extra_obstacles or [])
        for nd in layout.nodes.values():
            extra_w = 0.92 if nd.kind == "nucleotide" else 0.42
            extra_h = 0.92 if nd.kind == "nucleotide" else 0.42
            obstacles.append((nd.x, nd.y, nd.width + extra_w, nd.height + extra_h))
        for idx, atom in enumerate(result.ligand.atoms):
            if atom.element != "C":
                obstacles.append((float(pts[idx, 0]), float(pts[idx, 1]), 0.62, 0.50))

        def _claim_label_spot(
            p1: np.ndarray,
            p2: np.ndarray,
            w_box: float = 1.22,
            h_box: float = 0.50,
            pref_t: float = 0.48,
            curve_mid: np.ndarray | None = None,
        ) -> tuple[float, float]:
            seg = p2 - p1
            d = float(np.linalg.norm(seg))
            perp = np.array([-seg[1], seg[0]]) / (d + 1e-6)
            base_mid = curve_mid if curve_mid is not None else (p1 + pref_t * seg)
            candidates_pts = [base_mid]
            for p_off in (0.44, -0.44, 0.72, -0.72, 1.02, -1.02, 1.32, -1.32):
                candidates_pts.append(base_mid + perp * p_off)
            if curve_mid is None:
                for t_val, p_off in (
                    (pref_t - 0.15, 0.0),
                    (pref_t + 0.15, 0.0),
                    (pref_t - 0.16, 0.52),
                    (pref_t + 0.16, -0.52),
                    (pref_t + 0.16, 0.52),
                    (pref_t - 0.16, -0.52),
                    (0.28, 0.0),
                    (0.68, 0.0),
                    (0.28, 0.64),
                    (0.68, -0.64),
                    (0.28, -0.64),
                    (0.68, 0.64),
                    (0.22, 0.92),
                    (0.74, -0.92),
                    (0.22, -0.92),
                    (0.74, 0.92),
                ):
                    candidates_pts.append(p1 + t_val * seg + perp * p_off)
            else:
                # Slide gently along curve tangent around curve_mid
                u_dir = seg / (d + 1e-6)
                for s_t in (-0.50, 0.50, -0.95, 0.95):
                    for p_off in (0.0, 0.48, -0.48, 0.85, -0.85):
                        candidates_pts.append(base_mid + u_dir * s_t + perp * p_off)

            best = base_mid
            best_pen = 1e18
            for c in candidates_pts:
                pen = 0.0
                for lx, ly, lw, lh in placed_labels:
                    ox = 0.5 * (w_box + lw) - abs(c[0] - lx)
                    oy = 0.5 * (h_box + lh) - abs(c[1] - ly)
                    if ox > 0 and oy > 0:
                        pen += (ox * oy) * 25.0 + 8.0
                for ox_c, oy_c, ow, oh in obstacles:
                    ox = 0.5 * (w_box + ow) - abs(c[0] - ox_c)
                    oy = 0.5 * (h_box + oh) - abs(c[1] - oy_c)
                    if ox > 0 and oy > 0:
                        pen += (ox * oy) * 18.0 + 4.0
                if pen == 0.0:
                    best = c
                    break
                if pen < best_pen:
                    best_pen = pen
                    best = c
            placed_labels.append((float(best[0]), float(best[1]), w_box, h_box))
            return float(best[0]), float(best[1])

        # Helper to draw a straight or obstacle-avoiding gentle curved vector between p1 and p2
        def _draw_routed_line(
            p1: np.ndarray,
            p2: np.ndarray,
            skip_uids: set[str],
            color: str,
            lw: float,
            ls,
            zorder: int = 9,
            alpha: float = 1.0,
        ) -> tuple[np.ndarray, np.ndarray]:
            """Draw vector p1->p2; gently curve away if an unrelated node blocks the straight path.
            Returns (mid_pt_on_curve, tangent_dir) for clean label placement."""
            seg = p2 - p1
            d = float(np.linalg.norm(seg))
            if d < 1e-4:
                return 0.5 * (p1 + p2), np.array([1.0, 0.0])
            u_dir = seg / d
            perp = np.array([-u_dir[1], u_dir[0]])

            # Check if any unrelated node intersects the interior of segment p1->p2
            blocker: NodeLayout | None = None
            best_pen = 0.0
            for u_other, o_nd in layout.nodes.items():
                if u_other in skip_uids:
                    continue
                oc = np.array([o_nd.x, o_nd.y])
                t_proj = float(np.dot(oc - p1, u_dir)) / d
                if not (0.14 < t_proj < 0.86):
                    continue
                closest = p1 + t_proj * seg
                dx = abs(oc[0] - closest[0])
                dy = abs(oc[1] - closest[1])
                rx = o_nd.width * 0.56
                ry = o_nd.height * 0.56
                if dx < rx and dy < ry:
                    pen = (rx - dx) * (ry - dy)
                    if pen > best_pen:
                        best_pen = pen
                        blocker = o_nd

            if blocker is None:
                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    color=color,
                    linewidth=lw,
                    linestyle=ls,
                    alpha=alpha,
                    zorder=zorder,
                )
                return 0.5 * (p1 + p2), u_dir

            # Smooth quadratic Bezier curving cleanly away from the blocking node
            bc = np.array([blocker.x, blocker.y])
            side = -1.0 if float(np.dot(bc - 0.5 * (p1 + p2), perp)) >= 0 else 1.0
            bulge = max(1.15, min(2.05, 0.52 * blocker.width + 0.55))
            ctrl = 0.5 * (p1 + p2) + perp * (side * bulge)
            ts = np.linspace(0.0, 1.0, 28)
            curve = (
                ((1.0 - ts) ** 2)[:, None] * p1[None, :]
                + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl[None, :]
                + (ts**2)[:, None] * p2[None, :]
            )
            ax.plot(
                curve[:, 0],
                curve[:, 1],
                color=color,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                zorder=zorder,
            )
            mid_curve = 0.25 * p1 + 0.5 * ctrl + 0.25 * p2
            return mid_curve, u_dir

        # 1. Draw Metal inner-sphere ligand bonds first (Metal <-> Ligand)
        for metal in result.metals:
            if metal.uid not in layout.nodes:
                continue
            m_nd = layout.nodes[metal.uid]
            m_pos = np.array([m_nd.x, m_nd.y])
            for lig_an, dist in metal.inner_ligand_atoms:
                l_idx = result.ligand.atom_name_to_idx.get(lig_an)
                if l_idx is None:
                    continue
                l_pos = pts[l_idx]
                ax.plot(
                    [l_pos[0], m_pos[0]],
                    [l_pos[1], m_pos[1]],
                    color=t.metal_inner_color,
                    linewidth=1.55,
                    linestyle="-",
                    zorder=9,
                )
                if show_distances:
                    lx, ly = _claim_label_spot(l_pos, m_pos, w_box=1.14, h_box=0.48)
                    self._draw_distance_pill(ax, lx, ly, f"{dist:.2f} Å", t.metal_inner_color)

        # 2. Draw Direct Water <-> Ligand legs
        for wm in result.waters:
            if wm.uid not in layout.nodes or not wm.ligand_contacts:
                continue
            w_nd = layout.nodes[wm.uid]
            w_pos = np.array([w_nd.x, w_nd.y])
            l_name, d_lw = wm.ligand_contacts[0]
            l_idx = result.ligand.atom_name_to_idx.get(l_name, 0)
            l_pos = pts[l_idx]
            ax.plot(
                [l_pos[0], w_pos[0]],
                [l_pos[1], w_pos[1]],
                color=t.water_bridge_color,
                linewidth=1.25,
                linestyle=(0, (3.2, 2.2)),
                zorder=9,
            )
            if show_secondary_dist:
                lx, ly = _claim_label_spot(l_pos, w_pos, w_box=0.92, h_box=0.40)
                self._draw_distance_pill(ax, lx, ly, f"{d_lw:.2f} Å", t.water_bridge_color, fontsize=5.1)

        # 3. Draw all Nucleotide interactions (grouped by pair to curve multi-bond pairs gently!)
        pair_groups: dict[tuple[str, str], list[Interaction]] = defaultdict(list)
        for ix in result.interactions:
            if ix.nt_uid not in layout.nodes:
                continue
            src_key = ix.mediator_uid if ix.mediator_uid in layout.nodes else f"L:{ix.ligand_atom_idx}"
            pair_groups[(src_key, ix.nt_uid)].append(ix)

        for (src_key, nt_uid), grp in pair_groups.items():
            nt_nd = layout.nodes[nt_uid]
            nt_pos = np.array([nt_nd.x, nt_nd.y])

            for k_ix, ix in enumerate(grp):
                # Determine source coordinates
                if ix.interaction_type == InteractionType.PI_STACKING and ix.ligand_ring_idx is not None:
                    if ix.ligand_ring_idx < len(layout.ring_centroids_2d):
                        p_src = layout.ring_centroids_2d[ix.ligand_ring_idx]
                    else:
                        p_src = pts[ix.ligand_atom_idx]
                elif ix.mediator_uid and ix.mediator_uid in layout.nodes:
                    m_nd = layout.nodes[ix.mediator_uid]
                    p_src = np.array([m_nd.x, m_nd.y])
                else:
                    p_src = pts[ix.ligand_atom_idx]

                # Trim endpoint neatly to tile border so lines touch cleanly without penetrating text
                p_end = self._clip_to_box(p_src, nt_pos, nt_nd.width * 0.52, nt_nd.height * 0.54)
                if ix.mediator_uid and ix.mediator_uid in layout.nodes:
                    m_nd = layout.nodes[ix.mediator_uid]
                    p_start = self._clip_to_box(nt_pos, p_src, m_nd.width * 0.48, m_nd.height * 0.48)
                else:
                    # Slight offset from ligand atom center
                    v = p_end - p_src
                    vn = float(np.linalg.norm(v))
                    p_start = p_src + (v / (vn + 1e-6)) * (0.28 if ix.interaction_type != InteractionType.PI_STACKING else 0.08)

                # Slight lateral separation if multiple interactions share the exact same src -> nt
                if len(grp) > 1:
                    seg = p_end - p_start
                    perp = np.array([-seg[1], seg[0]]) / (float(np.linalg.norm(seg)) + 1e-6)
                    shift = (k_ix - 0.5 * (len(grp) - 1)) * 0.24
                    p_start = p_start + perp * shift
                    p_end = p_end + perp * shift

                # Render by physical interaction type!
                skip_set = {nt_uid}
                if ix.mediator_uid:
                    skip_set.add(ix.mediator_uid)

                if ix.interaction_type == InteractionType.PI_STACKING:
                    self._draw_pi_stack_vector(ax, p_start, p_end, ix, _claim_label_spot, show_distances)
                elif ix.interaction_type == InteractionType.HYDROGEN_BOND:
                    mid_c, _ = _draw_routed_line(
                        p_start, p_end, skip_set, t.hbond_color, 1.45, (0, (3.8, 2.2)), zorder=9
                    )
                    self._draw_lw_glyph(ax, mid_c, p_end, ix.lw_edge, t.hbond_color)
                    if show_distances:
                        is_curved = float(np.linalg.norm(mid_c - 0.5 * (p_start + p_end))) > 0.25
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.45, curve_mid=mid_c if is_curved else None)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.hbond_color)
                elif ix.interaction_type == InteractionType.METAL_INNER:
                    mid_c, _ = _draw_routed_line(
                        p_start, p_end, skip_set, t.metal_inner_color, 1.60, "-", zorder=9
                    )
                    self._draw_lw_glyph(ax, mid_c, p_end, ix.lw_edge, t.metal_inner_color)
                    if show_distances:
                        is_curved = float(np.linalg.norm(mid_c - 0.5 * (p_start + p_end))) > 0.25
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.46, curve_mid=mid_c if is_curved else None)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.metal_inner_color)
                elif ix.interaction_type == InteractionType.METAL_OUTER:
                    # Draw miniature outer-sphere water droplet halfway between Metal and Nucleotide!
                    w_mid = 0.48 * p_start + 0.52 * p_end
                    ax.plot(
                        [p_start[0], w_mid[0]],
                        [p_start[1], w_mid[1]],
                        color=t.metal_outer_color,
                        linewidth=1.35,
                        linestyle=(0, (2.2, 2.0)),
                        zorder=9,
                    )
                    ax.plot(
                        [w_mid[0], p_end[0]],
                        [w_mid[1], p_end[1]],
                        color=t.water_bridge_color,
                        linewidth=1.35,
                        linestyle=(0, (2.5, 2.2)),
                        zorder=9,
                    )
                    ax.add_patch(
                        mpatches.Circle(
                            (w_mid[0], w_mid[1]),
                            radius=0.17,
                            facecolor=t.water_fill,
                            edgecolor=t.water_stroke,
                            linewidth=1.1,
                            zorder=11,
                        )
                    )
                    ax.text(w_mid[0], w_mid[1], "W", fontsize=5.8, fontweight="bold", color=t.water_stroke, ha="center", va="center", zorder=12)
                    self._draw_lw_glyph(ax, w_mid, p_end, ix.lw_edge, t.metal_outer_color)
                elif ix.interaction_type == InteractionType.COVALENT_METAL:
                    mid_c, _ = _draw_routed_line(
                        p_start, p_end, skip_set, t.covalent_metal_color, 2.6, "-", zorder=10
                    )
                    self._draw_lw_glyph(ax, mid_c, p_end, ix.lw_edge, t.covalent_metal_color)
                    if show_distances:
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.46)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.covalent_metal_color)
                elif ix.interaction_type == InteractionType.WATER_BRIDGE:
                    mid_c, _ = _draw_routed_line(
                        p_start, p_end, skip_set, t.water_bridge_color, 1.55, (0, (3.2, 2.2)), zorder=9
                    )
                    self._draw_lw_glyph(ax, mid_c, p_end, ix.lw_edge, t.water_bridge_color)
                    if show_secondary_dist:
                        is_curved = float(np.linalg.norm(mid_c - 0.5 * (p_start + p_end))) > 0.25
                        lx, ly = _claim_label_spot(
                            p_start, p_end, w_box=0.96, h_box=0.42, pref_t=0.45, curve_mid=mid_c if is_curved else None
                        )
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.water_bridge_color, fontsize=5.1)
                elif ix.interaction_type == InteractionType.ELECTROSTATIC:
                    ax.plot(
                        [p_start[0], p_end[0]],
                        [p_start[1], p_end[1]],
                        color=t.electrostatic_color,
                        linewidth=1.6,
                        linestyle=(0, (1.6, 2.2)),
                        zorder=9,
                    )
                    self._draw_lw_glyph(ax, p_start, p_end, ix.lw_edge, t.electrostatic_color)
                    if show_secondary_dist:
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.46)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.electrostatic_color)
                elif ix.interaction_type in (InteractionType.C5_METHYL, InteractionType.HYDROPHOBIC):
                    ax.plot(
                        [p_start[0], p_end[0]],
                        [p_start[1], p_end[1]],
                        color=t.hydrophobic_color,
                        linewidth=1.4,
                        linestyle=(0, (1.5, 2.4)),
                        zorder=8,
                    )
                    if show_distances:
                        lbl = f"Me {ix.distance:.1f}Å" if ix.interaction_type == InteractionType.C5_METHYL else f"{ix.distance:.1f} Å"
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.48)
                        self._draw_distance_pill(ax, lx, ly, lbl, t.hydrophobic_color, fontsize=5.1)
                elif ix.interaction_type == InteractionType.CH_O_CONTACT:
                    ax.plot(
                        [p_start[0], p_end[0]],
                        [p_start[1], p_end[1]],
                        color=t.ch_o_color,
                        linewidth=1.25,
                        linestyle=(0, (2.4, 2.8)),
                        alpha=0.80,
                        zorder=8,
                    )
                    self._draw_lw_glyph(ax, p_start, p_end, ix.lw_edge, t.ch_o_color)
                    if show_secondary_dist:
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.46)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.ch_o_color, fontsize=5.1)
                elif ix.interaction_type == InteractionType.HALOGEN_BOND:
                    ax.plot(
                        [p_start[0], p_end[0]],
                        [p_start[1], p_end[1]],
                        color=t.halogen_color,
                        linewidth=1.7,
                        linestyle="-.",
                        zorder=9,
                    )
                    self._draw_lw_glyph(ax, p_start, p_end, ix.lw_edge, t.halogen_color)
                    if show_distances:
                        lx, ly = _claim_label_spot(p_start, p_end, pref_t=0.46)
                        self._draw_distance_pill(ax, lx, ly, f"{ix.distance:.2f} Å", t.halogen_color)

    def _draw_pi_stack_vector(
        self,
        ax: matplotlib.axes.Axes,
        p_start: np.ndarray,
        p_end: np.ndarray,
        ix: Interaction,
        claim_spot,
        show_distances: bool,
    ) -> None:
        """Render twin-rail above-plane (solid indigo) vs below-plane (dashed teal) π-stacking."""
        t = self.theme
        is_above = ix.stacking_face == StackingFace.ABOVE
        color = t.stacking_above_color if is_above else t.stacking_below_color
        ls = "-" if is_above else (0, (4.5, 2.6))

        seg = p_end - p_start
        length = float(np.linalg.norm(seg))
        perp = np.array([-seg[1], seg[0]]) / (length + 1e-6)

        # Twin parallel stacking rails symbolizing face-to-face aromatic planes
        for shift in (-0.055, 0.055):
            s = perp * shift
            ax.plot(
                [p_start[0] + s[0], p_end[0] + s[0]],
                [p_start[1] + s[1], p_end[1] + s[1]],
                color=color,
                linewidth=1.25,
                linestyle=ls,
                zorder=9,
            )

        # Small aromatic centroid ring anchor dot
        ax.add_patch(
            mpatches.Circle((p_start[0], p_start[1]), radius=0.095, facecolor=color, edgecolor=t.pill_bg, linewidth=0.8, zorder=10)
        )

        if show_distances:
            arrow = r"$\blacktriangle$" if is_above else r"$\blacktriangledown$"
            tag = rf"{arrow} $\pi$ {ix.distance:.1f} Å"
            lx, ly = claim_spot(p_start, p_end, w_box=1.45, h_box=0.50, pref_t=0.50)
            self._draw_distance_pill(ax, lx, ly, tag, color, fontsize=5.3, bold=True)

    def _draw_lw_glyph(
        self,
        ax: matplotlib.axes.Axes,
        p_start: np.ndarray,
        p_end: np.ndarray,
        edge: LWEdge,
        color: str,
    ) -> None:
        """Place crisp vector Leontis–Westhof edge glyph (● WC, ■ H, ▲ S/2'-OH, ◆ PO4) near tile edge."""
        if edge in (LWEdge.UNKNOWN, LWEdge.BASE_FACE):
            return
        t = self.theme
        seg = p_end - p_start
        d = float(np.linalg.norm(seg))
        if d < 0.55:
            return
        # Position cleanly just outside the nucleotide tile edge
        pos = p_end - (seg / d) * min(0.32, d * 0.25)

        if edge == LWEdge.WATSON_CRICK:
            patch = mpatches.Circle((pos[0], pos[1]), radius=0.125, facecolor=color, edgecolor=t.pill_bg, linewidth=1.1, zorder=13)
        elif edge == LWEdge.HOOGSTEEN:
            patch = mpatches.RegularPolygon(
                (pos[0], pos[1]),
                numVertices=4,
                radius=0.155,
                orientation=math.pi / 4,
                facecolor=color,
                edgecolor=t.pill_bg,
                linewidth=1.1,
                zorder=13,
            )
        elif edge == LWEdge.SUGAR:
            patch = mpatches.RegularPolygon(
                (pos[0], pos[1]),
                numVertices=3,
                radius=0.165,
                orientation=0.0,
                facecolor=color,
                edgecolor=t.pill_bg,
                linewidth=1.1,
                zorder=13,
            )
        else:  # PHOSPHATE diamond
            patch = mpatches.RegularPolygon(
                (pos[0], pos[1]),
                numVertices=4,
                radius=0.155,
                orientation=0.0,
                facecolor=color,
                edgecolor=t.pill_bg,
                linewidth=1.1,
                zorder=13,
            )
        ax.add_patch(patch)

    def _draw_distance_pill(
        self,
        ax: matplotlib.axes.Axes,
        x: float,
        y: float,
        text: str,
        color: str,
        fontsize: float = 5.2,
        bold: bool = False,
    ) -> None:
        """Render crisp Nature-spec 5.2 pt borderless paper-masked distance text."""
        t = self.theme
        ax.text(
            x,
            y,
            text,
            fontsize=min(fontsize, 5.5),
            fontweight="bold" if bold else "medium",
            color=color,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.07,rounding_size=0.12",
                facecolor=t.panel_bg,
                edgecolor="none",
                alpha=0.90,
            ),
            zorder=14,
        )

    def _draw_nucleotide_tile(
        self,
        ax: matplotlib.axes.Axes,
        nt: Nucleotide,
        nd: NodeLayout,
        active_moieties: set[NucleotideMoiety],
        show_chain: bool,
    ) -> None:
        """Render the publication-grade 3-Part Nucleotide Tile (5-7 pt Nature typography)."""
        t = self.theme
        bc = nt.base_code
        fc = t.base_fill.get(bc, t.base_fill["N"])
        ec = t.base_stroke.get(bc, t.base_stroke["N"])
        tc = t.base_text.get(bc, t.base_text["N"])

        x0 = nd.x - nd.width * 0.5
        y0 = nd.y - nd.height * 0.5

        # 1. Main Base Tile (flat crisp vector print, thin 0.85 pt charcoal ink border)
        pill = mpatches.FancyBboxPatch(
            (x0, y0),
            nd.width,
            nd.height,
            boxstyle="round,pad=0.02,rounding_size=0.20",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            zorder=16,
        )
        ax.add_patch(pill)

        # Base label (Courier monospace for nucleotide identifiers per Nature_Figure_SKILL §4)
        if show_chain:
            ax.text(
                nd.x - 0.04,
                nd.y + 0.09,
                nt.short_label,
                fontsize=6.4,
                fontfamily="Courier",
                fontweight="bold",
                color=tc,
                ha="center",
                va="center",
                zorder=18,
            )
            ax.text(
                nd.x - 0.04,
                nd.y - 0.23,
                f"Chain {nt.chain_id}",
                fontsize=5.0,
                color=t.text_muted,
                ha="center",
                va="center",
                zorder=18,
            )
        else:
            ax.text(
                nd.x - 0.03,
                nd.y + 0.01,
                nt.short_label,
                fontsize=6.8,
                fontfamily="Courier",
                fontweight="bold",
                color=tc,
                ha="center",
                va="center",
                zorder=18,
            )

        # 2. Ribose / Deoxyribose Pentagon Badge (bottom-right corner)
        sx = nd.x + nd.width * 0.44
        sy = nd.y - nd.height * 0.38
        is_2oh_active = NucleotideMoiety.SUGAR_2OH in active_moieties
        is_sugar_active = is_2oh_active or (NucleotideMoiety.SUGAR_RING in active_moieties)

        if nt.has_o2_prime:
            s_fc = t.sugar_2oh_active_fill if is_2oh_active else t.sugar_2oh_passive_fill
            s_ec = t.sugar_2oh_active_stroke if is_2oh_active else t.sugar_2oh_passive_stroke
            s_tc = "#FFFFFF" if is_2oh_active else t.text_secondary
            s_lbl = "2'" if is_2oh_active else "OH"
            s_rad = 0.31 if is_2oh_active else 0.28
        else:
            s_fc = t.sugar_2h_fill
            s_ec = ec if is_sugar_active else t.sugar_2h_stroke
            s_tc = t.text_primary if is_sugar_active else t.text_muted
            s_lbl = "O4'" if is_sugar_active else "dR"
            s_rad = 0.30 if is_sugar_active else 0.27

        pent = mpatches.RegularPolygon(
            (sx, sy),
            numVertices=5,
            radius=s_rad,
            orientation=math.pi / 2,
            facecolor=s_fc,
            edgecolor=s_ec,
            linewidth=0.75 if is_2oh_active else 0.6,
            zorder=19,
        )
        ax.add_patch(pent)
        ax.text(
            sx,
            sy - 0.01,
            s_lbl,
            fontsize=5.0,
            fontweight="bold" if is_2oh_active else "medium",
            color=s_tc,
            ha="center",
            va="center",
            zorder=20,
        )

        # 3. Backbone Phosphate (PO4-) Dot Badge (top-left corner)
        px = nd.x - nd.width * 0.44
        py = nd.y + nd.height * 0.39
        is_po4_active = NucleotideMoiety.PHOSPHATE in active_moieties
        p_fc = t.phosphate_active_fill if is_po4_active else t.phosphate_passive_fill
        p_ec = t.phosphate_active_stroke if is_po4_active else t.phosphate_passive_stroke
        p_tc = "#FFFFFF" if is_po4_active else t.text_muted
        p_rad = 0.23 if is_po4_active else 0.20

        p_dot = mpatches.Circle(
            (px, py),
            radius=p_rad,
            facecolor=p_fc,
            edgecolor=p_ec,
            linewidth=0.75 if is_po4_active else 0.55,
            zorder=19,
        )
        ax.add_patch(p_dot)
        ax.text(
            px,
            py,
            "P",
            fontsize=5.0,
            fontweight="bold" if is_po4_active else "medium",
            color=p_tc,
            ha="center",
            va="center",
            zorder=20,
        )

        # 4. Thymine C5-Methyl (CH3) Badge when C7 interacts (top-right corner)
        if NucleotideMoiety.C5_METHYL in active_moieties:
            mx = nd.x + nd.width * 0.42
            my = nd.y + nd.height * 0.42
            ax.text(
                mx,
                my,
                r"$\mathrm{CH_3}$",
                fontsize=5.0,
                fontweight="bold",
                color=t.text_primary,
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.10,rounding_size=0.12",
                    facecolor=t.c5_methyl_fill,
                    edgecolor=t.c5_methyl_stroke,
                    linewidth=0.65,
                ),
                zorder=21,
            )

        # 5. Chemical modification badge (2'-OMe, 2'-F, LNA, PS, etc.) if modified
        if nt.is_modified and nt.modification_tag:
            ax.text(
                nd.x - nd.width * 0.32,
                nd.y - nd.height * 0.46,
                nt.modification_tag,
                fontsize=5.0,
                fontweight="bold",
                color=t.text_primary,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.08", facecolor=t.pill_bg, edgecolor=ec, lw=0.6),
                zorder=21,
            )

    def _draw_metal_hexagon(
        self,
        ax: matplotlib.axes.Axes,
        metal: MetalIon,
        nd: NodeLayout,
    ) -> None:
        """Render octahedral / square-antiprism metal ion as a crisp double-bordered hexagon."""
        t = self.theme
        fc, ec = t.metal_colors.get(metal.element, ("#F2ECEE", "#3D1B24"))
        rad = 0.68
        outer = mpatches.RegularPolygon(
            (nd.x, nd.y),
            numVertices=6,
            radius=rad,
            orientation=math.pi / 6,
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.05,
            zorder=17,
        )
        ax.add_patch(outer)
        inner = mpatches.RegularPolygon(
            (nd.x, nd.y),
            numVertices=6,
            radius=rad * 0.82,
            orientation=math.pi / 6,
            facecolor="none",
            edgecolor=ec,
            linewidth=0.55,
            alpha=0.45,
            zorder=18,
        )
        ax.add_patch(inner)
        ion_math = {
            "MG": r"$\mathrm{Mg^{2+}}$",
            "K": r"$\mathrm{K^+}$",
            "NA": r"$\mathrm{Na^+}$",
            "PT": r"$\mathrm{Pt^{2+}}$",
            "ZN": r"$\mathrm{Zn^{2+}}$",
            "MN": r"$\mathrm{Mn^{2+}}$",
            "CA": r"$\mathrm{Ca^{2+}}$",
        }.get(metal.element, metal.charge_label)
        ax.text(
            nd.x,
            nd.y + 0.12,
            ion_math,
            fontsize=5.4,
            fontweight="bold",
            color=ec,
            ha="center",
            va="center",
            zorder=19,
        )
        ax.text(
            nd.x,
            nd.y - 0.24,
            str(metal.atom.resseq),
            fontsize=5.0,
            color=t.text_muted,
            ha="center",
            va="center",
            zorder=19,
        )

    def _draw_water_node(
        self,
        ax: matplotlib.axes.Axes,
        wm: WaterMolecule,
        nd: NodeLayout,
    ) -> None:
        """Render a direct bridging crystallographic water molecule."""
        t = self.theme
        circ = mpatches.Circle(
            (nd.x, nd.y),
            radius=0.44,
            facecolor=t.water_fill,
            edgecolor=t.water_stroke,
            linewidth=0.85,
            zorder=17,
        )
        ax.add_patch(circ)
        ax.text(
            nd.x,
            nd.y,
            f"W{wm.atom.resseq}",
            fontsize=5.0,
            fontweight="bold",
            color=t.water_stroke,
            ha="center",
            va="center",
            zorder=18,
        )

    def _draw_legend_bar(
        self,
        ax: matplotlib.axes.Axes,
        result: AnalysisResult,
    ) -> None:
        """Render a clean, isotropic, borderless horizontal publication legend strip."""
        t = self.theme
        ax.set_facecolor(t.canvas_bg)
        fig = ax.get_figure()
        pos = ax.get_position()
        box_aspect = (pos.width * fig.get_figwidth()) / max(pos.height * fig.get_figheight(), 1e-4)
        h_span = 100.0 / max(box_aspect, 1.0)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, h_span)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        # No outer border — just one ultra-subtle editorial top rule separating legend from figure!
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.plot([0.0, 100.0], [h_span * 0.96, h_span * 0.96], color=t.panel_border, lw=0.75)

        y_hdr = h_span * 0.77
        y_mid = h_span * 0.36
        y_top_row = h_span * 0.48
        y_bot_row = h_span * 0.21
        r_sym = min(h_span * 0.115, 0.68)

        # Section 1: 3-Part Tile Key (left, Nature 5–5.5 pt legend typography)
        ax.text(0.8, y_hdr, "3-PART TILE", fontsize=5.2, fontweight="bold", color=t.text_muted, va="center")
        tw, th = 3.8, h_span * 0.34
        tx0, ty0 = 1.0, h_span * 0.18
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (tx0, ty0), tw, th, boxstyle="round,pad=0.06,rounding_size=0.45",
                facecolor=t.base_fill["G"], edgecolor=t.base_stroke["G"], lw=0.8,
            )
        )
        ax.text(tx0 + tw * 0.5, ty0 + th * 0.5, "G40", fontsize=5.2, fontfamily="Courier", fontweight="bold", color=t.base_text["G"], ha="center", va="center")
        ax.add_patch(mpatches.Circle((tx0, ty0 + th), radius=r_sym * 1.05, facecolor=t.phosphate_active_fill, edgecolor=t.phosphate_active_stroke, lw=0.65))
        ax.text(tx0, ty0 + th, "P", fontsize=5.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")
        ax.add_patch(mpatches.RegularPolygon((tx0 + tw, ty0), 5, radius=r_sym * 1.25, orientation=math.pi / 2, facecolor=t.sugar_2oh_active_fill, edgecolor=t.sugar_2oh_active_stroke, lw=0.65))
        ax.text(tx0 + tw, ty0, "2'" if result.na_type.value != "DNA" else "dR", fontsize=5.0, fontweight="bold", color="#FFFFFF", ha="center", va="center")
        ax.text(6.4, y_top_row, r"$\mathrm{PO_4^-}$ Backbone", fontsize=5.3, color=t.text_secondary, va="center")
        sugar_txt = "2'-OH Ribose (RNA)" if result.na_type.value != "DNA" else "Deoxyribose (dR / O4')"
        ax.text(6.4, y_bot_row, sugar_txt, fontsize=5.3, color=t.text_secondary, va="center")

        ax.plot([20.6, 20.6], [h_span * 0.12, h_span * 0.84], color=t.panel_border, lw=0.6)

        # Section 2: Leontis–Westhof Edge Glyphs
        ax.text(22.0, y_hdr, "LEONTIS–WESTHOF EDGES", fontsize=5.2, fontweight="bold", color=t.text_muted, va="center")
        lw_items = [
            (22.6, "circle", "Watson–Crick", t.hbond_color),
            (32.0, "square", "Hoogsteen", t.metal_inner_color),
            (40.2, "triangle", "Sugar / 2'-OH", t.sugar_2oh_active_fill),
            (49.8, "diamond", "Phosphate", t.phosphate_active_fill),
        ]
        for x, shape, lbl, col in lw_items:
            if shape == "circle":
                ax.add_patch(mpatches.Circle((x, y_mid), radius=r_sym, facecolor=col, edgecolor=t.pill_bg, lw=0.7))
            elif shape == "square":
                ax.add_patch(mpatches.RegularPolygon((x, y_mid), 4, radius=r_sym * 1.18, orientation=math.pi / 4, facecolor=col, edgecolor=t.pill_bg, lw=0.7))
            elif shape == "triangle":
                ax.add_patch(mpatches.RegularPolygon((x, y_mid), 3, radius=r_sym * 1.25, orientation=0.0, facecolor=col, edgecolor=t.pill_bg, lw=0.7))
            else:
                ax.add_patch(mpatches.RegularPolygon((x, y_mid), 4, radius=r_sym * 1.18, orientation=0.0, facecolor=col, edgecolor=t.pill_bg, lw=0.7))
            ax.text(x + r_sym + 0.65, y_mid, lbl, fontsize=5.3, color=t.text_secondary, va="center")

        ax.plot([58.0, 58.0], [h_span * 0.12, h_span * 0.84], color=t.panel_border, lw=0.6)

        # Section 3: Interaction Vectors (Helvetica-safe mathtext!)
        ax.text(59.4, y_hdr, "INTERACTIONS", fontsize=5.2, fontweight="bold", color=t.text_muted, va="center")
        vec_items = [
            (59.5, y_top_row, t.hbond_color, (0, (3.2, 1.8)), 1.2, "H-Bond"),
            (67.6, y_top_row, t.stacking_above_color, "-", 1.3, r"$\pi$ Above ($\blacktriangle$)"),
            (78.2, y_top_row, t.stacking_below_color, (0, (3.5, 2.0)), 1.25, r"$\pi$ Below ($\blacktriangledown$)"),
            (88.6, y_top_row, t.metal_inner_color, "-", 1.3, "Metal Inner"),
            (59.5, y_bot_row, t.water_bridge_color, (0, (2.2, 1.8)), 1.15, "Water Bridge"),
            (69.6, y_bot_row, t.electrostatic_color, (0, (1.4, 1.8)), 1.15, r"Salt / $\mathrm{PO_4^-}$"),
            (78.8, y_bot_row, t.hydrophobic_color, (0, (1.1, 1.8)), 1.1, "C5-Me / vdW"),
            (88.6, y_bot_row, t.backbone_arc, "-", 1.0, r"5'$\rightarrow$3' Arc"),
        ]
        for x, y, col, ls, lw, lbl in vec_items:
            ax.plot([x, x + 2.1], [y, y], color=col, linestyle=ls, linewidth=lw)
            ax.text(x + 2.6, y, lbl, fontsize=5.2, color=t.text_secondary, va="center")

    @staticmethod
    def _collect_active_moieties(result: AnalysisResult) -> dict[str, set[NucleotideMoiety]]:
        active: dict[str, set[NucleotideMoiety]] = defaultdict(set)
        for ix in result.interactions:
            active[ix.nt_uid].add(ix.moiety)
        return active

    @staticmethod
    def _clip_to_box(
        p_from: np.ndarray,
        box_center: np.ndarray,
        half_w: float,
        half_h: float,
    ) -> np.ndarray:
        """Return exact intersection point of segment (p_from -> box_center) with node box boundary."""
        v = box_center - p_from
        dx, dy = float(v[0]), float(v[1])
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return box_center
        tx = half_w / abs(dx) if abs(dx) > 1e-6 else 1e9
        ty = half_h / abs(dy) if abs(dy) > 1e-6 else 1e9
        t_back = min(tx, ty)
        return box_center - v * min(t_back, 0.95)


def render_complex(
    result: AnalysisResult,
    output_path: str | pathlib.Path | None = None,
    theme: str = "default",
    diagrams: str = "both",
    dpi: int = 300,
    title: str | None = None,
) -> matplotlib.figure.Figure:
    """Convenience functional API to render a RiboMap AnalysisResult."""
    return RiboMapRenderer(theme=theme).render(
        result=result,
        output_path=output_path,
        diagrams=diagrams,
        dpi=dpi,
        title=title,
    )


def render_dna_g4_sheet(
    results: list[AnalysisResult],
    output_path: str | pathlib.Path | None = None,
    theme: str = "publication",
    dpi: int = 300,
) -> matplotlib.figure.Figure:
    """Render a Nature Double-Column (183 mm) 3-row × 2-column DNA & G-Quadruplex comparison sheet.

    Directly corresponds to `docs/dna_g4_maps_showcase.html` Tab 4 ("All 3 Side-by-Side"):
    Row 1 (a, b): G-Quadruplex (3CE5 · BRACO-19)
    Row 2 (c, d): B-DNA Minor Groove (264D · Hoechst 33258)
    Row 3 (e, f): B-DNA Intercalation (1D12 · Doxorubicin)
    """
    renderer = RiboMapRenderer(theme=theme)
    t = renderer.theme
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

    n_rows = len(results)
    fig = plt.figure(figsize=(7.20, 3.10 * n_rows + 0.55), facecolor=t.canvas_bg)
    gs = fig.add_gridspec(
        n_rows + 1,
        2,
        height_ratios=[1.0] * n_rows + [0.16],
        width_ratios=[1.46, 1.0],
        left=0.015,
        right=0.985,
        top=0.985,
        bottom=0.015,
        wspace=0.05,
        hspace=0.10,
    )
    letters = "abcdefghijklmnopqrstuvwxyz"
    for row_idx, res in enumerate(results):
        ax_p = fig.add_subplot(gs[row_idx, 0])
        ax_f = fig.add_subplot(gs[row_idx, 1])
        layout = compute_pocket_layout(res)
        renderer._draw_pocket_map(
            ax=ax_p,
            result=res,
            layout=layout,
            show_backbone_arcs=True,
            show_pocket_contour=True,
            show_distances=True,
            panel_prefix=letters[2 * row_idx],
            compact=True,
        )
        render_fold_context(
            ax_f,
            res,
            t,
            panel_letter=letters[2 * row_idx + 1],
            compact=True,
        )

    ax_leg = fig.add_subplot(gs[n_rows, :])
    renderer._draw_legend_bar(ax_leg, results[0])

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
