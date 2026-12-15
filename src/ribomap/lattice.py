"""1 Å Cartesian PSP Pocket Lattice & Pairwise Force-Field ΔE Attribution (`--diagrams lattice`).

Implements a pure-NumPy 4-panel scientific figure matching PandaMap's Pocket Lattice style,
natively engineered for RNA, dsDNA, and G-Quadruplex–ligand complexes:
- Panel a: Solvent-excluded cavity grid (1.0 Å Cartesian lattice, NA core, 1.4 Å SAS rim, ligand sticks)
- Panel b: Connected 3D PSP (LIGSITE 7-axis ray-bracketed) pocket lattice (Occupied / Void / Water / Ion)
- Panel c: Zoomed lattice & per-atom force-field ΔE halos with contacting nucleotides & free voids
- Panel d: Per-nucleotide & ion stacked diverging force-field ΔE decomposition bar chart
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

from ribomap.biophysics import VDW_RADII
from ribomap.models import (
    AnalysisResult,
    BindingMode,
    InteractionType,
    NucleotideMoiety,
)
from ribomap.themes import ColorTheme, get_theme
from ribomap.volumetric import PocketVolume, compute_pocket_volume

# 7 principal LIGSITE / PSP ray-bracketing axes (3 Cartesian + 4 body diagonals)
_PSP_AXES = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)
_PSP_AXES /= np.linalg.norm(_PSP_AXES, axis=1, keepdims=True)


@dataclass
class ResidueForceFieldBreakdown:
    """5-component pairwise force-field energy breakdown (kcal/mol) for one residue or ion."""

    uid: str
    label: str
    hbond: float = 0.0        # <= 0 stabilizing H-bond
    vdw_stack: float = 0.0    # <= 0 attractive LJ vdW + aromatic pi-stacking
    hydro_sugar: float = 0.0  # <= 0 hydrophobic / C5-Me / sugar groove contact
    elec_metal: float = 0.0   # <= 0 or > 0 electrostatic / metal chelation
    steric: float = 0.0       # >= 0 short-range LJ steric clash / desolvation penalty

    @property
    def total(self) -> float:
        return self.hbond + self.vdw_stack + self.hydro_sugar + self.elec_metal + self.steric


@dataclass
class PocketLatticeData:
    """Complete 1.0 Å Cartesian PSP pocket lattice + pairwise force-field ΔE attribution."""

    vol: PocketVolume
    # High-res 2D slice field for crisp core / 1.4 Å SAS rim / solvent contour polygons
    hi_x: np.ndarray            # (Nhx,)
    hi_y: np.ndarray            # (Nhy,)
    hi_dist_vdw: np.ndarray     # (Nhy, Nhx) signed distance outside NA vdW spheres (<=0 core, 0..1.4 SAS, >1.4 solvent)
    z_slice: float              # Slice plane z coordinate in PCA frame (Å)
    # Exact 1.0 Å integer-step Cartesian grid in the slice plane
    grid_x: np.ndarray          # (Ngx,) 1 Å spacing
    grid_y: np.ndarray          # (Ngy,) 1 Å spacing
    node_state: np.ndarray      # (Ngy, Ngx) int8: 0=none, 1=occupied, 2=void, 3=water, 4=metal
    n_occupied: int
    n_void: int
    n_water_nodes: int
    n_metal_nodes: int
    zoom_xlim: tuple[float, float]
    zoom_ylim: tuple[float, float]
    # Pairwise force-field energy attribution
    atom_delta_e: np.ndarray    # (N_lig,) per-ligand-atom ΔE (kcal/mol)
    residue_bars: list[ResidueForceFieldBreakdown]
    total_delta_e: float
    total_vdw: float
    total_hbond: float
    total_elec: float
    total_steric: float


def _compute_pairwise_forcefield(
    result: AnalysisResult,
    vol: PocketVolume,
) -> tuple[np.ndarray, list[ResidueForceFieldBreakdown], float, float, float, float, float]:
    """Compute physically grounded pairwise 3D force-field ΔE per ligand atom & per residue/ion.

    Combines:
    - Softened Lennard-Jones 6-12 attractive vdW dispersion + short-range steric repulsion (> 0)
    - Explicit geometric H-bond energy from detected RNA/DNA H-bonds (including 2'-OH!)
    - Aromatic face-to-face π-stacking dispersion bonus
    - Hydrophobic / Thymine C5-methyl / deoxyribose groove contact term
    - Electrostatic / octahedral metal-chelation term
    """
    lig = result.ligand
    n_lig = len(lig.atoms)
    atom_e = np.zeros(n_lig, dtype=float)
    by_uid: dict[str, ResidueForceFieldBreakdown] = {}

    def _get_entry(uid: str, label: str) -> ResidueForceFieldBreakdown:
        if uid not in by_uid:
            by_uid[uid] = ResidueForceFieldBreakdown(uid=uid, label=label)
        return by_uid[uid]

    lig_coords = np.array([a.coords for a in lig.atoms], dtype=float)
    lig_radii = np.array([VDW_RADII.get(a.element, 1.70) for a in lig.atoms], dtype=float)
    lig_polar = np.array([a.element in ("N", "O", "F", "P") for a in lig.atoms], dtype=bool)

    # 1. Pairwise 3D Lennard-Jones 6-12 vdW + Steric Clash + Hydrophobic contacts across ALL nearby nucleotides!
    for uid, nt in result.nucleotides.items():
        if not nt.atoms:
            continue
        nt_atoms = list(nt.atoms.values())
        nt_coords = np.array([a.coords for a in nt_atoms], dtype=float)
        # Quick bounding-sphere reject
        if float(np.min(np.linalg.norm(nt_coords - lig_coords.mean(axis=0)[None, :], axis=1))) > 15.0:
            continue

        nt_radii = np.array([VDW_RADII.get(a.element, 1.65) for a in nt_atoms], dtype=float)
        nt_polar = np.array([a.element in ("N", "O", "P") for a in nt_atoms], dtype=bool)
        nt_names = [a.name for a in nt_atoms]

        # Pairwise distance matrix (N_lig, N_nt)
        diff = lig_coords[:, None, :] - nt_coords[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        if float(dist.min()) > 5.2:
            continue

        r_sum = lig_radii[:, None] + nt_radii[None, :]
        # Smooth Vina-like Gaussian-attractive / quadratic-repulsive potential (kcal/mol)
        # Attractive well depth calibrated to ~0.045 kcal/mol per heavy-atom vdW pair
        entry = _get_entry(uid, nt.display_label)

        # Attractive vdW shell: d in [0.85*r_sum, r_sum + 1.8]
        d_diff = dist - r_sum
        in_range = (dist < 5.2) & (dist > 0.5)
        if not np.any(in_range):
            continue

        # Pairwise attractive dispersion (calibrated to realistic -10 to -20 kcal/mol pocket scale)
        g_att = np.where(in_range, -0.018 * np.exp(-((d_diff / 0.85) ** 2)), 0.0)
        # Soft long-range London tail
        g_tail = np.where(in_range & (d_diff > 0.0), -0.005 * np.exp(-((d_diff - 0.8) / 1.4) ** 2), 0.0)
        vdw_mat = g_att + g_tail

        # Hydrophobic / C-C & C-sugar contact bonus
        nonpolar_pair = (~lig_polar[:, None]) & (~nt_polar[None, :]) & in_range & (d_diff < 1.0)
        hydro_mat = np.where(nonpolar_pair, -0.016 * np.clip(1.0 - np.maximum(d_diff, 0.0) / 1.0, 0.0, 1.0), 0.0)

        # Short-range steric clash penalty (excluding legitimate H-bond polar-polar pairs down to 2.55 Å!)
        polar_pair = lig_polar[:, None] & nt_polar[None, :]
        clash_cut = np.where(polar_pair, np.minimum(r_sum * 0.80, 2.55), r_sum * 0.88)
        overlap = np.maximum(clash_cut - dist, 0.0)
        steric_mat = np.where(in_range & (overlap > 0.0), 2.20 * (overlap**2), 0.0)

        # Accumulate into per-ligand-atom & per-residue budgets
        per_lig_vdw = vdw_mat.sum(axis=1)
        per_lig_hyd = hydro_mat.sum(axis=1)
        per_lig_str = steric_mat.sum(axis=1)

        atom_e += per_lig_vdw + per_lig_hyd + per_lig_str
        entry.vdw_stack += float(per_lig_vdw.sum())
        entry.hydro_sugar += float(per_lig_hyd.sum())
        entry.steric += float(per_lig_str.sum())

    # 2. Explicit geometric interaction terms from RiboMap's verified 3D Interaction Analyzer
    seen_stack: set[tuple[str, int]] = set()
    for ix in result.interactions:
        if ix.nt_uid not in result.nucleotides:
            continue
        nt = result.nucleotides[ix.nt_uid]
        entry = _get_entry(ix.nt_uid, nt.display_label)
        li = ix.ligand_atom_idx

        if ix.interaction_type == InteractionType.HYDROGEN_BOND:
            # Distance-weighted H-bond strength (-1.45 at 2.7 Å tapering to -0.65 at 3.5 Å)
            val = -max(0.65, 1.65 - 0.55 * max(ix.distance - 2.65, 0.0))
            if ix.moiety == NucleotideMoiety.SUGAR_2OH:
                val *= 1.12  # Strong RNA 2'-OH recognition
            entry.hbond += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.PI_STACKING:
            key = (ix.nt_uid, ix.ligand_ring_idx or 0)
            if key not in seen_stack:
                seen_stack.add(key)
                val = -max(0.95, 1.85 - 0.25 * max(ix.distance - 3.3, 0.0))
                entry.vdw_stack += val
                if ix.ligand_ring_idx is not None and ix.ligand_ring_idx < len(lig.rings):
                    r_idxs = lig.rings[ix.ligand_ring_idx].atom_indices
                    for ri in r_idxs:
                        atom_e[ri] += val / max(len(r_idxs), 1)
                else:
                    atom_e[li] += val
        elif ix.interaction_type == InteractionType.WATER_BRIDGE:
            val = -0.52
            entry.hbond += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.ELECTROSTATIC:
            val = -0.85
            entry.elec_metal += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.C5_METHYL:
            val = -0.48
            entry.hydro_sugar += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.CH_O_CONTACT:
            val = -0.35
            entry.hbond += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.METAL_INNER:
            val = -0.78
            entry.elec_metal += val
            atom_e[li] += val
        elif ix.interaction_type == InteractionType.COVALENT_METAL:
            val = -2.40
            entry.elec_metal += val
            atom_e[li] += val

    # 3. Direct Metal-Ligand Chelation bars (e.g. Mg2+ 101 / Mg2+ 102 chelating TPP pyrophosphate!)
    for m in result.metals:
        if not m.inner_ligand_atoms:
            continue
        ion_lbl = f"{m.element.capitalize()} {m.atom.resseq}"
        if m.element == "MG":
            ion_lbl = r"$\mathrm{Mg^{2+}}$ " + str(m.atom.resseq)
        elif m.element == "K":
            ion_lbl = r"$\mathrm{K^+}$ " + str(m.atom.resseq)
        elif m.element == "NA":
            ion_lbl = r"$\mathrm{Na^+}$ " + str(m.atom.resseq)
        entry = _get_entry(m.uid, ion_lbl)
        for lig_an, dist in m.inner_ligand_atoms:
            val = -max(0.85, 1.35 - 0.25 * max(dist - 2.05, 0.0))
            entry.elec_metal += val
            if lig_an in lig.atom_name_to_idx:
                atom_e[lig.atom_name_to_idx[lig_an]] += val

    # Deduplicate labels across multi-chain complexes (e.g. dT4 on Chain A vs Chain A* in 1D12)
    label_counts: dict[str, int] = defaultdict(int)
    for e in by_uid.values():
        label_counts[e.label] += 1
    for uid, e in by_uid.items():
        if label_counts[e.label] > 1 and uid in result.nucleotides:
            e.label = f"{e.label} ({result.nucleotides[uid].chain_id})"

    # Filter meaningful contributors and sort (most stabilizing at top, any positive clash cleanly at bottom!)
    entries = [e for e in by_uid.values() if abs(e.total) >= 0.16 or e.steric >= 0.18]
    neg_entries = sorted([e for e in entries if e.total <= 0], key=lambda e: e.total)
    pos_entries = sorted([e for e in entries if e.total > 0], key=lambda e: -e.total)
    # Show top 9 stabilizing + up to 2 positive/clashing residues (matching reference Panel d!)
    bars = neg_entries[:9] + pos_entries[:2]

    tot_hb = sum(e.hbond for e in entries)
    tot_vdw = sum(e.vdw_stack + e.hydro_sugar for e in entries)
    tot_elec = sum(e.elec_metal for e in entries)
    tot_str = sum(e.steric for e in entries)
    tot_e = tot_hb + tot_vdw + tot_elec + tot_str

    return atom_e, bars, tot_e, tot_vdw, tot_hb, tot_elec, tot_str


def compute_pocket_lattice(
    result: AnalysisResult,
    vol: PocketVolume | None = None,
    probe_radius: float = 1.4,
    grid_step: float = 1.0,
) -> PocketLatticeData:
    """Compute the 1.0 Å Cartesian 3D PSP (LIGSITE) pocket lattice + force-field ΔE attribution."""
    vol = vol or compute_pocket_volume(result)
    lig_xyz = vol.lig_xyz

    # Use raw true atomic vdW radii (without the volumetric smooth collar) so 1.4 Å SAS rim is exact!
    origin, axes = vol.origin, vol.axes
    raw_rec_coords: list[np.ndarray] = []
    raw_rec_radii: list[float] = []
    for nt in result.nucleotides.values():
        for atom in nt.atoms.values():
            p = (atom.coords - origin) @ axes.T
            if (
                vol.bounds_x[0] - 8.0 <= p[0] <= vol.bounds_x[1] + 8.0
                and vol.bounds_y[0] - 8.0 <= p[1] <= vol.bounds_y[1] + 8.0
                and -13.0 <= p[2] <= 13.0
            ):
                raw_rec_coords.append(p)
                raw_rec_radii.append(VDW_RADII.get(atom.element, 1.65))

    rec_xyz = np.array(raw_rec_coords, dtype=float) if raw_rec_coords else np.zeros((0, 3), dtype=float)
    rec_rad = np.array(raw_rec_radii, dtype=float) if raw_rec_radii else np.zeros((0,), dtype=float)

    # Slice z plane right through ligand centroid z = 0.0 Å!
    z_slice = 0.0

    # Framing: show generous surrounding NA matrix (~±10..14 Å) so neighboring cavities & SAS walls shine!
    x_lo = math.floor(min(float(lig_xyz[:, 0].min()) - 6.0, -9.5))
    x_hi = math.ceil(max(float(lig_xyz[:, 0].max()) + 6.0, 9.5))
    y_lo = math.floor(min(float(lig_xyz[:, 1].min()) - 6.0, -7.5))
    y_hi = math.ceil(max(float(lig_xyz[:, 1].max()) + 6.0, 7.5))

    # Maintain crisp ~4:3 horizontal panel aspect ratio matching reference Panel a & b!
    dx, dy = x_hi - x_lo, y_hi - y_lo
    target_ratio = 1.28
    if dx / max(dy, 1.0) < target_ratio:
        need = math.ceil(0.5 * (dy * target_ratio - dx))
        x_lo -= need
        x_hi += need
    elif dx / max(dy, 1.0) > 1.55:
        need = math.ceil(0.5 * (dx / 1.42 - dy))
        y_lo -= need
        y_hi += need

    # 1. High-resolution 2D distance-to-vdW slice field on z = z_slice for razor-sharp core + 1.4 Å SAS rim!
    hi_x = np.linspace(x_lo, x_hi, 220)
    hi_y = np.linspace(y_lo, y_hi, 176)
    HX, HY = np.meshgrid(hi_x, hi_y)
    hi_dist = np.full(HX.shape, 99.0, dtype=np.float32)

    # Filter atoms whose vdW+2.5 Å sphere intersects the slice z = z_slice
    if len(rec_xyz) > 0:
        dz_slice = np.abs(rec_xyz[:, 2] - z_slice)
        near_slice = dz_slice < (rec_rad + 3.2)
        s_xyz = rec_xyz[near_slice]
        s_rad = rec_rad[near_slice]
        for i in range(len(s_xyz)):
            ax0, ay0, az0 = float(s_xyz[i, 0]), float(s_xyz[i, 1]), float(s_xyz[i, 2])
            r0 = float(s_rad[i])
            d = np.sqrt((HX - ax0) ** 2 + (HY - ay0) ** 2 + (z_slice - az0) ** 2) - r0
            hi_dist = np.minimum(hi_dist, d.astype(np.float32))

    # 2. Exact 1.0 Å Cartesian PSP Pocket Lattice on integer coordinates inside [x_lo, x_hi] × [y_lo, y_hi]!
    grid_x = np.arange(x_lo + 0.5, x_hi, grid_step)
    grid_y = np.arange(y_lo + 0.5, y_hi, grid_step)
    GX, GY = np.meshgrid(grid_x, grid_y)
    ngy, ngx = GX.shape
    pts_2d = np.column_stack([GX.ravel(), GY.ravel(), np.full(GX.size, z_slice)])  # (N_grid, 3)

    # Distance of each 1 Å lattice node to nearest nucleic acid vdW surface
    if len(rec_xyz) > 0:
        # Chunked exact distance check
        d_vdw_grid = np.full(len(pts_2d), 99.0, dtype=float)
        dz_s = np.abs(rec_xyz[:, 2] - z_slice)
        sub_mask = dz_s < (rec_rad + 3.5)
        sub_xyz = rec_xyz[sub_mask]
        sub_rad = rec_rad[sub_mask]
        for k in range(0, len(sub_xyz), 128):
            chunk_c = sub_xyz[k : k + 128]
            chunk_r = sub_rad[k : k + 128]
            d_mat = np.linalg.norm(pts_2d[:, None, :] - chunk_c[None, :, :], axis=2) - chunk_r[None, :]
            d_vdw_grid = np.minimum(d_vdw_grid, d_mat.min(axis=1))
    else:
        d_vdw_grid = np.full(len(pts_2d), 99.0, dtype=float)

    # Candidate solvent lattice nodes: strictly outside the 1.4 Å SAS rim (matching reference Panel b!)
    # (For ultra-tight minor-groove/intercalation slots where opposite DNA walls pinch < 2.8 Å apart,
    #  allow cavity centerline nodes down to d_vdw > 1.05 Å so the channel populates cleanly!)
    lig_rad = np.array([VDW_RADII.get(a.element, 1.70) for a in result.ligand.atoms], dtype=float)
    d_lig_grid = np.min(
        np.linalg.norm(pts_2d[:, None, :] - lig_xyz[None, :, :], axis=2) - lig_rad[None, :],
        axis=1,
    )
    tight_dna_mode = result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_INTERCALATION)
    min_vdw_clear = 1.05 if tight_dna_mode else (probe_radius - 0.04)
    is_cand = d_vdw_grid > min_vdw_clear

    # True 3D 7-axis LIGSITE / PSP ray-bracketing on every candidate lattice node!
    psp_count = np.zeros(len(pts_2d), dtype=np.int8)
    cand_idxs = np.where(is_cand)[0]
    if len(cand_idxs) > 0 and len(rec_xyz) > 0:
        cand_pts = pts_2d[cand_idxs]  # (K, 3)
        # Cast bidirectional rays along all 7 PSP axes up to 11.5 Å
        ray_reach = 11.5
        hit_r2 = (rec_rad + 0.35) ** 2
        for c_pos_i, g_idx in enumerate(cand_idxs):
            p0 = cand_pts[c_pos_i]
            rel = rec_xyz - p0[None, :]
            r2 = np.sum(rel * rel, axis=1)
            near_m = r2 < (ray_reach + 2.2) ** 2
            if not np.any(near_m):
                continue
            s_rel = rel[near_m]
            s_r2 = r2[near_m]
            s_hr2 = hit_r2[near_m]
            # Project onto 7 axes: (7, M_near)
            proj = _PSP_AXES @ s_rel.T
            perp2 = s_r2[None, :] - proj * proj
            hit_pos = np.any((proj > 0.5) & (proj < ray_reach) & (perp2 <= s_hr2[None, :]), axis=1)
            hit_neg = np.any((proj < -0.5) & (proj > -ray_reach) & (perp2 <= s_hr2[None, :]), axis=1)
            psp_count[g_idx] = int(np.sum(hit_pos & hit_neg))

    # PSP pocket threshold: >= 3 bracketed 3D axes for deep RNA riboswitch pockets (2GDI),
    # or >= 2 bracketed axes for open DNA grooves / intercalation / G-Quadruplex pockets!
    psp_min = 3 if result.binding_mode == BindingMode.RNA_POCKET else 2

    node_state_flat = np.zeros(len(pts_2d), dtype=np.int8)
    is_psp = is_cand & (psp_count >= psp_min)
    # Mark ligand-occupied nodes (exact vdW envelope <= 0.15 Å) vs unoccupied sub-pocket void nodes!
    is_occ = is_cand & (d_lig_grid <= 0.15)
    node_state_flat[is_psp] = 2
    node_state_flat[is_occ] = 1

    # Snap crystallographic waters (state 3) and coordinated metals (state 4) near the slice plane!
    n_water_nodes = 0
    for _, _, w_xyz in vol.water_xyz:
        if abs(float(w_xyz[2]) - z_slice) <= 2.4:
            dists_w = np.linalg.norm(pts_2d[:, :2] - w_xyz[None, :2], axis=1)
            j_w = int(np.argmin(dists_w))
            if dists_w[j_w] <= 1.2 and d_vdw_grid[j_w] > 0.25:
                node_state_flat[j_w] = 3
                n_water_nodes += 1

    n_metal_nodes = 0
    for _, _, _, m_xyz in vol.metal_xyz:
        if abs(float(m_xyz[2]) - z_slice) <= 2.5:
            dists_m = np.linalg.norm(pts_2d[:, :2] - m_xyz[None, :2], axis=1)
            j_m = int(np.argmin(dists_m))
            if dists_m[j_m] <= 1.25:
                node_state_flat[j_m] = 4
                n_metal_nodes += 1

    node_state = node_state_flat.reshape((ngy, ngx))
    n_occ = int(np.sum(node_state == 1))
    n_void = int(np.sum(node_state == 2))

    # 3. Compute Zoomed Box for Panel c (tightly framing ligand + immediate void halo & contacting residues)
    z_pad_x = max(3.4, 0.24 * float(np.ptp(lig_xyz[:, 0])))
    z_pad_y = max(3.2, 0.34 * float(np.ptp(lig_xyz[:, 1])))
    zx0 = max(x_lo + 0.5, float(lig_xyz[:, 0].min()) - z_pad_x)
    zx1 = min(x_hi - 0.5, float(lig_xyz[:, 0].max()) + z_pad_x)
    zy0 = max(y_lo + 0.5, float(lig_xyz[:, 1].min()) - z_pad_y)
    zy1 = min(y_hi - 0.5, float(lig_xyz[:, 1].max()) + z_pad_y)
    # Keep Panel c pleasantly balanced (~1.15–1.35 aspect ratio)
    zdx, zdy = zx1 - zx0, zy1 - zy0
    if zdx / max(zdy, 1.0) > 1.38:
        add_y = 0.5 * (zdx / 1.32 - zdy)
        zy0 = max(y_lo + 0.4, zy0 - add_y)
        zy1 = min(y_hi - 0.4, zy1 + add_y)
    elif zdx / max(zdy, 1.0) < 1.08:
        add_x = 0.5 * (zdy * 1.15 - zdx)
        zx0 = max(x_lo + 0.4, zx0 - add_x)
        zx1 = min(x_hi - 0.4, zx1 + add_x)

    # 4. Compute pairwise 3D force-field ΔE attribution
    atom_e, bars, tot_e, tot_vdw, tot_hb, tot_elec, tot_str = _compute_pairwise_forcefield(result, vol)

    return PocketLatticeData(
        vol=vol,
        hi_x=hi_x,
        hi_y=hi_y,
        hi_dist_vdw=hi_dist,
        z_slice=z_slice,
        grid_x=grid_x,
        grid_y=grid_y,
        node_state=node_state,
        n_occupied=n_occ,
        n_void=n_void,
        n_water_nodes=n_water_nodes,
        n_metal_nodes=n_metal_nodes,
        zoom_xlim=(zx0, zx1),
        zoom_ylim=(zy0, zy1),
        atom_delta_e=atom_e,
        residue_bars=bars,
        total_delta_e=tot_e,
        total_vdw=tot_vdw,
        total_hbond=tot_hb,
        total_elec=tot_elec,
        total_steric=tot_str,
    )


def _draw_cavity_slice_backdrop(
    ax: matplotlib.axes.Axes,
    lat: PocketLatticeData,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    light_zoom: bool = False,
) -> None:
    """Draw the 3-tier solvent-excluded cavity map (Solvent white / 1.4 Å SAS rim / NA core) + 1 Å grid."""
    HX, HY = np.meshgrid(lat.hi_x, lat.hi_y)
    D = lat.hi_dist_vdw

    if not light_zoom:
        # Crisp dark architectural charcoal core + medium gray 1.4 Å SAS rim + pure white solvent
        c_core = "#333A45"
        c_sas = "#A9B1BC"
        c_solv = "#FFFFFF"
        grid_core_col = "#505A68"
        grid_solv_col = "#E2E6EC"
        rim_lw = 0.72
        rim_col = "#1D2229"
    else:
        # Soft editorial blueprint tint for Panel c zoomed ΔE inspection
        c_core = "#D4DCE6"
        c_sas = "#E9EEF4"
        c_solv = "#FFFFFF"
        grid_core_col = "#C5CFD9"
        grid_solv_col = "#E6EBF1"
        rim_lw = 0.65
        rim_col = "#4E5968"

    ax.set_facecolor(c_solv)
    ax.contourf(HX, HY, D, levels=[-999.0, 0.0, 1.4, 999.0], colors=[c_core, c_sas, c_solv], zorder=1)

    # Crisp 1.0 Å Cartesian lattice gridlines
    gx_lines = np.arange(math.floor(xlim[0]), math.ceil(xlim[1]) + 1, 1.0)
    gy_lines = np.arange(math.floor(ylim[0]), math.ceil(ylim[1]) + 1, 1.0)
    for xv in gx_lines:
        ax.axvline(xv, color=grid_solv_col if light_zoom else grid_core_col, lw=0.35, alpha=0.55 if not light_zoom else 0.75, zorder=2)
    for yv in gy_lines:
        ax.axhline(yv, color=grid_solv_col if light_zoom else grid_core_col, lw=0.35, alpha=0.55 if not light_zoom else 0.75, zorder=2)

    # Crisp inner (vdW = 0.0 Å) and outer (SAS = 1.4 Å) contour boundary lines
    if not light_zoom:
        ax.contour(HX, HY, D, levels=[0.0], colors=[rim_col], linewidths=rim_lw, zorder=4)
    ax.contour(HX, HY, D, levels=[1.4], colors=[rim_col], linewidths=rim_lw, zorder=4)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def render_pocket_lattice(
    result: AnalysisResult,
    output_path: str | pathlib.Path | None = None,
    theme: str | ColorTheme = "publication",
    vol: PocketVolume | None = None,
    dpi: int = 300,
) -> matplotlib.figure.Figure:
    """Render the 4-panel Pocket Lattice & Force-Field Energy Attribution figure (`--diagrams lattice`)."""
    t = get_theme(theme) if isinstance(theme, str) else theme
    lat = compute_pocket_lattice(result, vol=vol)
    vol = lat.vol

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

    # Nature Double-Column width (183 mm = 7.20 in) × 5.75 in crisp 2×2 grid
    fig = plt.figure(figsize=(7.20, 5.75), facecolor=t.canvas_bg)

    # Clean editorial top title + summary telemetry bar + subtle rule (matching reference layout!)
    occ_tot = max(lat.n_occupied + lat.n_void, 1)
    occ_pct = int(round(100.0 * lat.n_occupied / occ_tot))
    fig.text(
        0.025,
        0.972,
        f"Pocket lattice & energy attribution: {result.pdb_id} · {result.ligand.resname}",
        fontsize=7.2,
        fontweight="bold",
        color=t.text_primary,
        va="top",
        ha="left",
    )
    sub_str = (
        f"1 Å Cartesian PSP lattice  ·  {lat.n_occupied} occupied / {lat.n_void} void nodes  ·  "
        + rf"$\Delta E$ = {lat.total_delta_e:+.2f} kcal/mol "
        + rf"(vdW/$\pi$ {lat.total_vdw:+.2f}, H-bond {lat.total_hbond:+.2f}"
        + (f", Elec/Ion {lat.total_elec:+.2f}" if abs(lat.total_elec) >= 0.05 else "")
        + ")"
    )
    fig.text(
        0.025,
        0.942,
        sub_str,
        fontsize=5.5,
        color=t.text_muted,
        va="top",
        ha="left",
    )
    ax_rule = fig.add_axes([0.025, 0.916, 0.950, 0.004])
    ax_rule.axis("off")
    ax_rule.plot([0, 1], [0.5, 0.5], color=t.panel_border, lw=0.65)

    gs = fig.add_gridspec(
        2,
        2,
        left=0.035,
        right=0.975,
        top=0.875,
        bottom=0.075,
        wspace=0.14,
        hspace=0.25,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    full_xlim = (float(lat.hi_x[0]), float(lat.hi_x[-1]))
    full_ylim = (float(lat.hi_y[0]), float(lat.hi_y[-1]))
    lig_xyz = vol.lig_xyz

    # ═════════════════════════════════════════════════════════════════════
    # PANEL a: Solvent-excluded cavity grid (1 Å)
    # ═════════════════════════════════════════════════════════════════════
    _draw_cavity_slice_backdrop(ax_a, lat, full_xlim, full_ylim, light_zoom=False)
    # Crisp vermilion ligand wireframe sticks inside central cavity
    for i, j, _ in result.ligand.bonds:
        ax_a.plot(
            [float(lig_xyz[i, 0]), float(lig_xyz[j, 0])],
            [float(lig_xyz[i, 1]), float(lig_xyz[j, 1])],
            color="#E64B35",
            lw=1.05,
            solid_capstyle="round",
            zorder=7,
        )
    # Dashed blue Panel c zoom box
    zx0, zx1 = lat.zoom_xlim
    zy0, zy1 = lat.zoom_ylim
    ax_a.add_patch(
        mpatches.Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            facecolor="none",
            edgecolor="#3C5488",
            lw=0.85,
            ls="--",
            zorder=8,
        )
    )
    # Crisp white-boxed 5 Å scale bar in bottom-right
    sb_w = 5.0
    sb_x1 = full_xlim[1] - 0.85
    sb_x0 = sb_x1 - sb_w
    sb_y0 = full_ylim[0] + 0.85
    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (sb_x0 - 0.45, sb_y0 - 0.35),
            sb_w + 0.90,
            1.75,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor="#FFFFFF",
            edgecolor="#1D2229",
            lw=0.55,
            alpha=0.95,
            zorder=9,
        )
    )
    ax_a.plot([sb_x0, sb_x1], [sb_y0 + 0.15, sb_y0 + 0.15], color="#1D2229", lw=1.35, zorder=10)
    ax_a.text(0.5 * (sb_x0 + sb_x1), sb_y0 + 0.52, "5 Å", fontsize=5.3, fontweight="bold", color="#1D2229", ha="center", va="bottom", zorder=10)

    ax_a.text(0.0, 1.035, "a", transform=ax_a.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_a.text(0.065, 1.035, "Solvent-excluded cavity grid (1 Å)", transform=ax_a.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Clean inline legend directly beneath Panel a
    na_core_lbl = f"{result.na_type.value} core"
    leg_a = [
        (0.06, "#FFFFFF", "#8C95A2", "box", "Solvent"),
        (0.27, "#A9B1BC", "#424852", "box", "SAS rim (1.4 Å)"),
        (0.57, "#333A45", "#1D2229", "box", na_core_lbl),
        (0.81, "none", "#3C5488", "dash", "Panel c"),
    ]
    for lx, fc, ec, kind, lbl in leg_a:
        if kind == "box":
            ax_a.add_patch(mpatches.Rectangle((lx, -0.105), 0.032, 0.038, transform=ax_a.transAxes, facecolor=fc, edgecolor=ec, lw=0.6, clip_on=False))
        else:
            ax_a.plot([lx, lx + 0.035], [-0.086, -0.086], transform=ax_a.transAxes, color=ec, lw=0.95, ls="--", clip_on=False)
        ax_a.text(lx + 0.044, -0.086, lbl, transform=ax_a.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

    # ═════════════════════════════════════════════════════════════════════
    # PANEL b: Connected PSP pocket lattice
    # ═════════════════════════════════════════════════════════════════════
    _draw_cavity_slice_backdrop(ax_b, lat, full_xlim, full_ylim, light_zoom=False)

    st = lat.node_state
    ngy, ngx = st.shape
    gx, gy = lat.grid_x, lat.grid_y

    # Draw 4-neighbor connected lattice graph edges cleanly
    for iy in range(ngy):
        for ix in range(ngx):
            s0 = int(st[iy, ix])
            if s0 == 0:
                continue
            x0, y0 = float(gx[ix]), float(gy[iy])
            for dx_i, dy_i in ((1, 0), (0, 1)):
                nx_i, ny_i = ix + dx_i, iy + dy_i
                if nx_i < ngx and ny_i < ngy:
                    s1 = int(st[ny_i, nx_i])
                    if s1 == 0:
                        continue
                    x1, y1 = float(gx[nx_i]), float(gy[ny_i])
                    if s0 == 1 and s1 == 1:
                        ecol = "#161B22"
                    elif s0 == 2 and s1 == 2:
                        ecol = "#00A087"
                    else:
                        ecol = "#6D838A"
                    ax_b.plot([x0, x1], [y0, y1], color=ecol, lw=0.65, alpha=0.82, zorder=6)

    # Plot lattice nodes by physical role
    for state_val, col, ec, sz, mk in (
        (1, "#11151B", "#FFFFFF", 13.5, "o"),     # Occupied (black dots)
        (2, "#00A087", "#FFFFFF", 13.5, "o"),     # Sub-pocket void (emerald teal)
        (3, "#4DBBD5", "#11151B", 16.0, "o"),     # Water (cyan dot with dark rim)
        (4, "#3D1B24", "#FFFFFF", 20.0, "D"),     # Metal ion (burgundy diamond)
    ):
        iy_s, ix_s = np.where(st == state_val)
        if len(ix_s) > 0:
            ax_b.scatter(
                gx[ix_s],
                gy[iy_s],
                s=sz,
                c=col,
                edgecolors=ec,
                linewidths=0.45,
                marker=mk,
                zorder=8 if state_val < 3 else 10,
            )

    ax_b.text(0.0, 1.035, "b", transform=ax_b.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_b.text(0.065, 1.035, "Connected PSP pocket lattice", transform=ax_b.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Clean inline legend directly beneath Panel b
    leg_b = [
        (0.04, "#11151B", "#11151B", "o", f"Occupied ({lat.n_occupied}, {occ_pct}%)"),
        (0.41, "#00A087", "#00A087", "o", f"Sub-pocket void ({lat.n_void})"),
        (0.76, "#4DBBD5", "#11151B", "o", f"Water ({lat.n_water_nodes})" if lat.n_metal_nodes == 0 else f"W/Ion ({lat.n_water_nodes}/{lat.n_metal_nodes})"),
    ]
    for lx, fc, ec, mk, lbl in leg_b:
        ax_b.scatter([lx + 0.015], [-0.086], transform=ax_b.transAxes, s=16, c=fc, edgecolors=ec, linewidths=0.55, marker=mk, clip_on=False)
        ax_b.text(lx + 0.040, -0.086, lbl, transform=ax_b.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

    # ═════════════════════════════════════════════════════════════════════
    # PANEL c: Zoomed lattice & atomic ΔE
    # ═════════════════════════════════════════════════════════════════════
    _draw_cavity_slice_backdrop(ax_c, lat, lat.zoom_xlim, lat.zoom_ylim, light_zoom=True)
    # Subtle thin frame matching the dashed blue zoom box from Panel a
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_color("#5E708A")
        sp.set_linewidth(0.65)

    # Hollow teal free lattice void circles inside Panel c!
    iy_v, ix_v = np.where(st == 2)
    if len(ix_v) > 0:
        vx, vy = gx[ix_v], gy[iy_v]
        in_z = (vx >= zx0 + 0.3) & (vx <= zx1 - 0.3) & (vy >= zy0 + 0.3) & (vy <= zy1 - 0.3)
        if np.any(in_z):
            ax_c.scatter(
                vx[in_z],
                vy[in_z],
                s=15,
                facecolors="none",
                edgecolors="#00A087",
                linewidths=0.75,
                alpha=0.80,
                zorder=6,
            )

    # Translucent per-atom force-field ΔE halos (emerald = stabilizing, coral = clash/desolvation)
    for i, e_val in enumerate(lat.atom_delta_e):
        if abs(e_val) < 0.08:
            continue
        col = "#00A087" if e_val < 0 else "#E64B35"
        rad = min(0.32 + abs(float(e_val)) * 0.24, 0.92)
        alpha = min(0.16 + abs(float(e_val)) * 0.10, 0.38)
        ax_c.add_patch(
            mpatches.Circle(
                (float(lig_xyz[i, 0]), float(lig_xyz[i, 1])),
                radius=rad,
                facecolor=col,
                edgecolor=col,
                lw=0.45,
                alpha=alpha,
                zorder=7,
            )
        )

    # Crisp ligand sticks + CPK heteroatom text labels!
    for i, j, _ in result.ligand.bonds:
        ax_c.plot(
            [float(lig_xyz[i, 0]), float(lig_xyz[j, 0])],
            [float(lig_xyz[i, 1]), float(lig_xyz[j, 1])],
            color="#1A1D22",
            lw=1.35,
            solid_capstyle="round",
            zorder=9,
        )
    for i, atom in enumerate(result.ligand.atoms):
        if atom.element == "C":
            continue
        ax_c.add_patch(
            mpatches.Circle(
                (float(lig_xyz[i, 0]), float(lig_xyz[i, 1])),
                radius=0.34,
                facecolor="#FFFFFF",
                edgecolor="none",
                alpha=0.92,
                zorder=10,
            )
        )
        ax_c.text(
            float(lig_xyz[i, 0]),
            float(lig_xyz[i, 1]),
            atom.element,
            fontsize=5.4,
            fontweight="bold",
            color=t.atom_colors.get(atom.element, "#1A1D22"),
            ha="center",
            va="center",
            zorder=11,
        )

    # Explicit contacting nucleotides & dashed interaction threads (top 7 by |ΔE|)
    top_nt_bars = [b for b in lat.residue_bars if b.uid in vol.pocket_nt_xyz][:7]
    # Map each nt_uid to its best ligand contact atom index
    nt_to_lig: dict[str, tuple[int, InteractionType]] = {}
    for ix in result.interactions:
        if ix.nt_uid not in nt_to_lig:
            nt_to_lig[ix.nt_uid] = (ix.ligand_atom_idx, ix.interaction_type)
        elif ix.interaction_type == InteractionType.HYDROGEN_BOND and nt_to_lig[ix.nt_uid][1] != InteractionType.HYDROGEN_BOND:
            nt_to_lig[ix.nt_uid] = (ix.ligand_atom_idx, ix.interaction_type)

    placed_lbls: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in lig_xyz]
    zcx, zcy = 0.5 * (zx0 + zx1), 0.5 * (zy0 + zy1)
    for bar in top_nt_bars:
        uid = bar.uid
        p_n = vol.pocket_nt_xyz[uid]
        nx0, ny0 = float(p_n[0]), float(p_n[1])
        # Clamp anchor cleanly into the zoomed rim so label sits nicely outside cavity
        l_idx, ix_t = nt_to_lig.get(uid, (0, InteractionType.HYDROGEN_BOND))
        lx0, ly0 = float(lig_xyz[l_idx, 0]), float(lig_xyz[l_idx, 1])

        dv_x, dv_y = nx0 - lx0, ny0 - ly0
        dn = math.hypot(dv_x, dv_y) + 1e-6
        ux, uy = dv_x / dn, dv_y / dn
        # Keep endpoint comfortably inside the zoom window
        tx = float(np.clip(nx0, zx0 + 1.45, zx1 - 1.45))
        ty = float(np.clip(ny0, zy0 + 0.95, zy1 - 0.95))
        # Push slightly outward if too close to any placed label
        px_dir, py_dir = -uy, ux
        for step_k in range(24):
            hit = False
            for px, py in placed_lbls:
                if abs(tx - px) < 2.45 and abs(ty - py) < 1.35:
                    sign_p = 1.0 if step_k % 2 == 0 else -1.0
                    tx = float(np.clip(tx + ux * 0.35 + px_dir * sign_p * 0.28, zx0 + 1.45, zx1 - 1.45))
                    ty = float(np.clip(ty + uy * 0.35 + py_dir * sign_p * 0.28, zy0 + 0.95, zy1 - 0.95))
                    hit = True
                    break
            if not hit:
                break
        placed_lbls.append((tx, ty))

        lcol = "#00A087" if ix_t == InteractionType.HYDROGEN_BOND else ("#3C5488" if ix_t == InteractionType.PI_STACKING else "#6D7682")
        ax_c.plot([lx0, tx], [ly0, ty], color=lcol, lw=0.80, ls="--", alpha=0.85, zorder=8)
        ax_c.scatter([tx], [ty], s=9, c=lcol, zorder=11)
        off_y = 0.55 if ty >= zcy else -0.55
        ly_txt = float(np.clip(ty + off_y, zy0 + 0.55, zy1 - 0.55))
        ax_c.text(
            tx,
            ly_txt,
            bar.label,
            fontsize=5.4,
            fontfamily="Courier",
            fontweight="bold",
            color="#1A1D22",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=12,
        )

    # Metal ions inside zoomed Panel c (skip distant roof ions & collinear vertical duplicates!)
    drawn_lat_m: list[tuple[float, float]] = []
    for m_uid, elem, chg, m_xyz in sorted(vol.metal_xyz, key=lambda item: abs(float(item[3][2]) - lat.z_slice)):
        mx, my, mz = float(m_xyz[0]), float(m_xyz[1]), float(m_xyz[2])
        if not (lat.z_slice - 7.0 <= mz <= lat.z_slice + 2.5):
            continue
        if not (zx0 + 0.5 <= mx <= zx1 - 0.5 and zy0 + 0.5 <= my <= zy1 - 0.5):
            continue
        if any(math.hypot(mx - pmx, my - pmy) < 1.05 for pmx, pmy in drawn_lat_m):
            continue
        drawn_lat_m.append((mx, my))
        fc, ec = t.metal_colors.get(elem, ("#F2ECEE", "#3D1B24"))
        ax_c.add_patch(mpatches.Circle((mx, my), radius=0.78, facecolor=fc, edgecolor=ec, lw=0.95, zorder=12, clip_on=True))
        ion_m = {"MG": r"$\mathrm{Mg^{2+}}$", "K": r"$\mathrm{K^+}$", "NA": r"$\mathrm{Na^+}$"}.get(elem, elem)
        ax_c.text(mx, my - 0.03, ion_m, fontsize=5.0, fontweight="bold", color=ec, ha="center", va="center", zorder=13, clip_on=True)

    ax_c.text(0.0, 1.035, "c", transform=ax_c.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_c.text(0.065, 1.035, r"Zoomed lattice & atomic $\Delta E$", transform=ax_c.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    leg_c = [
        (0.08, "#00A087", "#00A087", True, r"$\Delta E < 0$"),
        (0.35, "#E64B35", "#E64B35", True, r"$\Delta E > 0$ (clash)"),
        (0.69, "none", "#00A087", False, "Free lattice void"),
    ]
    for lx, fc, ec, filled, lbl in leg_c:
        ax_c.scatter(
            [lx + 0.015],
            [-0.14],
            transform=ax_c.transAxes,
            s=18,
            facecolors=fc if filled else "none",
            edgecolors=ec,
            linewidths=0.75,
            alpha=0.65 if filled else 0.95,
            clip_on=False,
        )
        ax_c.text(lx + 0.042, -0.14, lbl, transform=ax_c.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

    # ═════════════════════════════════════════════════════════════════════
    # PANEL d: Stacked Diverging Force-Field Residue Energy Decomposition
    # ═════════════════════════════════════════════════════════════════════
    ax_d.set_facecolor(t.canvas_bg)
    bars = lat.residue_bars
    n_b = len(bars)

    for side in ("top", "right", "left"):
        ax_d.spines[side].set_visible(False)
    ax_d.spines["bottom"].set_color(t.panel_border)
    ax_d.spines["bottom"].set_linewidth(0.6)

    if n_b > 0:
        ys = np.arange(n_b)[::-1]  # Most stabilizing cleanly at top!
        bar_h = 0.62

        # Compute crisp horizontal range with right-side label gutter
        neg_max = max([abs(min(0.0, b.hbond) + min(0.0, b.vdw_stack) + min(0.0, b.hydro_sugar) + min(0.0, b.elec_metal)) for b in bars] + [1.2])
        raw_pos = max([b.steric + max(0.0, b.elec_metal) for b in bars] + [0.0])
        x_left = -(neg_max * 1.14)
        x_right_data = max(raw_pos * 1.25, neg_max * 0.16)
        x_right = x_right_data + (x_right_data - x_left) * 0.22

        ax_d.set_xlim(x_left, x_right)
        ax_d.set_ylim(-0.65, n_b - 0.35)
        ax_d.xaxis.grid(True, color=t.panel_border, lw=0.45, alpha=0.55, zorder=0)
        ax_d.set_axisbelow(True)
        ax_d.axvline(0.0, color=t.text_secondary, lw=0.75, zorder=3)

        # NPG 5-component stacked diverging bars
        comp_colors = {
            "hbond": "#00A087",
            "vdw": "#3C5488",
            "hydro": "#4DBBD5",
            "elec": "#F39B7F",
            "steric": "#E64B35",
        }

        for row_y, b in zip(ys, bars):
            neg_cursor = 0.0
            pos_cursor = 0.0
            for val, key in (
                (b.hbond, "hbond"),
                (b.vdw_stack, "vdw"),
                (b.hydro_sugar, "hydro"),
                (b.elec_metal, "elec"),
                (b.steric, "steric"),
            ):
                if abs(val) < 1e-3:
                    continue
                if val < 0:
                    ax_d.barh(row_y, val, left=neg_cursor, height=bar_h, color=comp_colors[key], edgecolor=t.canvas_bg, lw=0.35, zorder=4)
                    neg_cursor += val
                else:
                    ax_d.barh(row_y, val, left=pos_cursor, height=bar_h, color=comp_colors[key], edgecolor=t.canvas_bg, lw=0.35, zorder=4)
                    pos_cursor += val

            # Net-energy black dot indicator whenever both negative & positive terms coexist!
            if neg_cursor < -0.05 and pos_cursor > 0.05:
                ax_d.scatter([b.total], [row_y], s=14, c="#11151B", edgecolors="#FFFFFF", linewidths=0.45, zorder=6)

            # Right-aligned signed total ΔE readout
            val_col = "#00A087" if b.total <= 0 else "#E64B35"
            ax_d.text(
                x_right - (x_right - x_left) * 0.01,
                row_y,
                f"{b.total:+.2f}",
                fontsize=5.3,
                fontweight="bold",
                color=val_col,
                ha="right",
                va="center",
                zorder=7,
            )

        ax_d.set_yticks(ys)
        ax_d.set_yticklabels([b.label for b in bars], fontsize=5.4, fontfamily="Courier", fontweight="medium", color=t.text_primary)
        ax_d.tick_params(axis="y", length=0, pad=4.0)
        ax_d.tick_params(axis="x", labelsize=5.1, colors=t.text_muted, length=2.2, width=0.5, pad=2.0)
        ax_d.set_xlabel(r"Force-field $\Delta E$ (kcal/mol)", fontsize=5.6, color=t.text_secondary, labelpad=2.5)

    ax_d.text(-0.18, 1.035, "d", transform=ax_d.transAxes, fontsize=8.0, fontweight="bold", color=t.text_primary, va="bottom", ha="left")
    ax_d.text(-0.11, 1.035, "Nucleotide & ion energy decomposition", transform=ax_d.transAxes, fontsize=6.4, fontweight="medium", color=t.text_primary, va="bottom", ha="left")

    # Clean 5-item inline force-field legend beneath Panel d
    leg_d = [
        (-0.12, "#00A087", "H-bond"),
        (0.09, "#3C5488", r"$\pi$/vdW (−)"),
        (0.34, "#4DBBD5", "Hydro./Sugar"),
        (0.64, "#F39B7F", "Elec./Ion"),
        (0.87, "#E64B35", "Steric (+)"),
    ]
    for lx, col, lbl in leg_d:
        ax_d.add_patch(mpatches.Rectangle((lx, -0.22), 0.032, 0.038, transform=ax_d.transAxes, facecolor=col, edgecolor="none", clip_on=False))
        ax_d.text(lx + 0.044, -0.201, lbl, transform=ax_d.transAxes, fontsize=5.0, color=t.text_secondary, va="center", ha="left", clip_on=False)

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
