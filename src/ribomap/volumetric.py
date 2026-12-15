"""Pure-NumPy 3D volumetric pocket geometry, PCA frame, bathymetric projection & telemetry.

Powers both:
- `atlas.py`: 3-View Orthographic Pocket Atlas (`--diagrams atlas`)
- `section.py`: Tomographic 3D Pocket Cross-Section (`--diagrams section`)

Zero external ray-tracers (no PyMOL, Blender, or ChimeraX required).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ribomap.biophysics import VDW_RADII, _fibonacci_sphere
from ribomap.chemistry import classify_moiety
from ribomap.models import (
    AnalysisResult,
    BindingMode,
    InteractionType,
    NucleotideMoiety,
)

# Chemical surface compartment IDs for nucleic-acid architectural tinting
CHEM_BASE = 0      # Nucleobase wall (aromatic / H-bonding faces)
CHEM_SUGAR = 1     # Ribose / 2'-OH (or deoxyribose) wall
CHEM_PHOSPHATE = 2  # Anionic PO4- sugar-phosphate backbone ridge


@dataclass
class PocketTelemetry:
    """Quantitative 3D geometric and chemical telemetry for a nucleic acid binding pocket."""

    solid_angle_enclosure_pct: float
    floor_enclosure_pct: float
    roof_enclosure_pct: float
    floor_share_pct: float
    roof_share_pct: float
    base_lining_pct: float
    sugar_lining_pct: float
    phosphate_lining_pct: float
    cavity_length_a: float
    cavity_width_a: float
    cavity_depth_a: float
    mean_buriedness_pct: float
    n_pocket_nt: int
    n_metals: int
    n_waters: int
    contact_counts: dict[str, int]
    intercalation_rise_a: float | None = None
    n_tetrads: int = 0


@dataclass
class OrthoProjection:
    """Orthographic height-field, cut-wall mask, chemistry ID, AO & hillshade for one 2D view."""

    u_grid: np.ndarray        # (Nu,) coordinates along horizontal axis (Å)
    v_grid: np.ndarray        # (Nv,) coordinates along vertical axis (Å)
    depth_map: np.ndarray     # (Nv, Nu) height along depth axis w (NaN where empty sky/solvent)
    cut_mask: np.ndarray      # (Nv, Nu) bool where receptor intersects cut plane w = w_cut
    roof_mask: np.ndarray     # (Nv, Nu) bool where receptor forms ceiling/lid above w_cut
    chem_map: np.ndarray      # (Nv, Nu) int8 in {0=Base, 1=Sugar/2'-OH, 2=PO4-}
    ao_map: np.ndarray        # (Nv, Nu) float in [0, 1] multi-scale ambient occlusion
    hillshade: np.ndarray     # (Nv, Nu) float in [0, 1] subtle directional shading
    w_cut: float              # Depth coordinate of the slicing plane (Å)
    w_min: float              # Minimum depth coordinate of the volume (Å)
    w_max: float              # Maximum depth coordinate of the volume (Å)


@dataclass
class PocketVolume:
    """Complete PCA-aligned 3D pocket coordinates, volumetric SDF, projections, and telemetry."""

    origin: np.ndarray           # (3,) 3D centroid of ligand in original PDB frame
    axes: np.ndarray             # (3, 3) rows are unit vectors [e_x, e_y, e_z]
    lig_xyz: np.ndarray          # (N_lig, 3) ligand atoms in PCA frame (Å)
    rec_xyz: np.ndarray          # (M_rec, 3) nearby NA atoms in PCA frame (Å)
    rec_radii: np.ndarray        # (M_rec,) vdW radii (Å)
    rec_chem: np.ndarray         # (M_rec,) int8 compartment {0,1,2}
    rec_nt_uids: list[str]       # (M_rec,) nucleotide UID for each receptor atom
    all_na_xyz: dict[str, np.ndarray]  # chain_id -> (L, 3) P/C4' backbone trace in PCA frame
    pocket_nt_xyz: dict[str, np.ndarray]  # nt_uid -> (3,) representative contact coord in PCA frame
    metal_xyz: list[tuple[str, str, str, np.ndarray]]  # (uid, elem, label, xyz)
    water_xyz: list[tuple[str, str, np.ndarray]]       # (uid, label, xyz)
    bounds_x: tuple[float, float]
    bounds_y: tuple[float, float]
    bounds_z: tuple[float, float]
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray
    sdf: np.ndarray              # (Nx, Ny, Nz) smooth molecular surface SDF (<= 0 inside NA)
    chem_grid: np.ndarray        # (Nx, Ny, Nz) int8 nearest NA atom chemical compartment
    proj_xy: OrthoProjection     # Plan view looking down -Z (X horiz, Y vert)
    proj_yz: OrthoProjection     # Transverse elevation looking along -X (Z horiz, Y vert)
    proj_xz: OrthoProjection     # Longitudinal elevation looking along -Y (X horiz, Z vert)
    telemetry: PocketTelemetry


def _compute_pca_frame(result: AnalysisResult) -> tuple[np.ndarray, np.ndarray]:
    """Compute a deterministic, biologically oriented orthonormal frame (X, Y, Z) around the ligand.

    - X: Longitudinal principal axis of the ligand
    - Y: Transverse in-plane axis
    - Z: Depth normal pointing toward the MORE OPEN (solvent-exposed / roof-lid) hemisphere
         so z < 0 is the pocket floor and z > 0 is the roof / solvent opening!
    """
    lig_coords = np.array([a.coords for a in result.ligand.atoms], dtype=float)
    origin = lig_coords.mean(axis=0)
    centered = lig_coords - origin

    if len(centered) >= 3:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        ex, ey, ez = vt[0], vt[1], vt[2]
    else:
        ex, ey, ez = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    # Mode-specific biological alignment refinements:
    # 1) G-Quadruplex: lock Z strictly to the closest G-tetrad stacking normal pointing TOWARD the ligand!
    #    Using the closest tetrad (rather than mean of all tetrads) keeps the primary end-stacked G4
    #    as the pocket floor (z < 0) and any symmetry-mate capping G4 as the roof (z > 0).
    if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
        closest_tet = min(result.g_tetrads, key=lambda t: float(np.linalg.norm(t.centroid - origin)))
        n_tet = closest_tet.normal.astype(float)
        n_tet = n_tet / (float(np.linalg.norm(n_tet)) + 1e-8)
        if float(np.dot(origin - closest_tet.centroid, n_tet)) < 0:
            n_tet = -n_tet
        ez = n_tet
        # Project principal ligand axis orthogonal to tetrad normal -> ex
        ex_proj = ex - float(np.dot(ex, ez)) * ez
        if float(np.linalg.norm(ex_proj)) > 1e-4:
            ex = ex_proj / float(np.linalg.norm(ex_proj))
        else:
            ey_proj = ey - float(np.dot(ey, ez)) * ez
            ex = ey_proj / (float(np.linalg.norm(ey_proj)) + 1e-8)
        ey = np.cross(ez, ex)
        ey = ey / (float(np.linalg.norm(ey)) + 1e-8)

    # 2) B-DNA Intercalation: lock Z strictly to the intercalation base-pair step normal!
    elif result.binding_mode == BindingMode.DNA_INTERCALATION and result.intercalation_sites:
        site = result.intercalation_sites[0]
        u_pts = [result.nucleotides[u].base_centroid for u in site.upper_pair if u in result.nucleotides and result.nucleotides[u].base_centroid is not None]
        l_pts = [result.nucleotides[u].base_centroid for u in site.lower_pair if u in result.nucleotides and result.nucleotides[u].base_centroid is not None]
        if u_pts and l_pts:
            axis_v = np.mean(u_pts, axis=0) - np.mean(l_pts, axis=0)
            if float(np.linalg.norm(axis_v)) > 1.0:
                ez = axis_v / float(np.linalg.norm(axis_v))
                ex_proj = ex - float(np.dot(ex, ez)) * ez
                if float(np.linalg.norm(ex_proj)) > 1e-4:
                    ex = ex_proj / float(np.linalg.norm(ex_proj))
                ey = np.cross(ez, ex)
                ey = ey / (float(np.linalg.norm(ey)) + 1e-8)

    # 3) B-DNA Minor/Major Groove: lock +Z radially OUTWARD from the helix axis through the ligand
    #    so XY looks directly into the open groove canyon and YZ reveals the U-shaped groove cross-section!
    elif result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_MAJOR_GROOVE):
        base_pts = [
            nt.base_centroid
            for uid, nt in result.nucleotides.items()
            if uid in set(result.pocket_nt_uids) and nt.base_centroid is not None
        ]
        if base_pts:
            helix_c = np.mean(base_pts, axis=0)
            out_v = origin - helix_c
            # Orthogonalize outward groove vector against ligand long axis ex
            out_v = out_v - float(np.dot(out_v, ex)) * ex
            if float(np.linalg.norm(out_v)) > 0.3:
                ez = out_v / float(np.linalg.norm(out_v))
                ey = np.cross(ez, ex)
                ey = ey / (float(np.linalg.norm(ey)) + 1e-8)

    else:
        # Ensure right-handed frame
        if float(np.dot(np.cross(ex, ey), ez)) < 0:
            ez = -ez
        # Orient +Z toward the MORE OPEN (less occupied) side of the binding pocket!
        rec_pts = np.array(
            [a.coords for nt in result.nucleotides.values() for a in nt.atoms.values()],
            dtype=float,
        )
        if len(rec_pts) > 0:
            rel = rec_pts - origin
            dists = np.linalg.norm(rel, axis=1)
            near = rel[dists < 9.5]
            if len(near) > 0:
                z_vals = near @ ez
                # Fewer atoms in +Z -> +Z is the open ceiling/solvent opening; more in -Z -> solid pocket floor!
                if int(np.sum(z_vals > 0.5)) > int(np.sum(z_vals < -0.5)):
                    ez = -ez
                    ey = -ey  # Preserve right-handedness!

    # Deterministic X orientation: place higher-atomic-number / heavier end on the right (+X)
    # (e.g., TPP pyrophosphate P atoms on +X, HMP ring on -X — matches 2D chemistry conventions!)
    weights = np.array([15.0 if a.element == "P" else (8.0 if a.element == "O" else 1.0) for a in result.ligand.atoms])
    if float(np.sum((centered @ ex) * weights)) < 0:
        ex = -ex
        ey = -ey  # Preserve right-handedness and keep +Z intact!

    axes = np.vstack([ex, ey, ez])
    return origin, axes


def _atom_chem_class(nt, atom_name: str) -> int:
    moiety = classify_moiety(nt, atom_name)
    if moiety == NucleotideMoiety.PHOSPHATE:
        return CHEM_PHOSPHATE
    if moiety in (NucleotideMoiety.SUGAR_2OH, NucleotideMoiety.SUGAR_RING):
        return CHEM_SUGAR
    return CHEM_BASE


def _compute_solid_angle_telemetry(
    result: AnalysisResult,
    lig_xyz: np.ndarray,
    rec_xyz: np.ndarray,
    rec_radii: np.ndarray,
    rec_chem: np.ndarray,
    bounds_x: tuple[float, float],
    bounds_y: tuple[float, float],
    bounds_z: tuple[float, float],
) -> PocketTelemetry:
    """Cast Fibonacci sphere rays from ligand heavy atoms to quantify 3D enclosure, balance & chemistry."""
    dirs = _fibonacci_sphere(180)  # (180, 3)
    ray_max = 8.2

    # Sample up to 16 evenly spread ligand atoms (fast & captures elongated grooves accurately)
    n_lig = len(lig_xyz)
    sample_idxs = np.linspace(0, n_lig - 1, min(n_lig, 16), dtype=int) if n_lig > 0 else np.array([], dtype=int)

    total_hits = 0
    total_rays = 0
    floor_hits = 0
    floor_rays = 0
    roof_hits = 0
    roof_rays = 0
    chem_hits = np.zeros(3, dtype=int)

    if len(rec_xyz) > 0 and len(sample_idxs) > 0:
        eff_r2 = (rec_radii + 0.95) ** 2
        for l_i in sample_idxs:
            p0 = lig_xyz[l_i]
            rel = rec_xyz - p0[None, :]  # (M, 3)
            r2 = np.sum(rel * rel, axis=1)
            mask_near = r2 < (ray_max + 2.8) ** 2
            if not np.any(mask_near):
                total_rays += len(dirs)
                floor_rays += int(np.sum(dirs[:, 2] < 0))
                roof_rays += int(np.sum(dirs[:, 2] >= 0))
                continue

            sub_rel = rel[mask_near]       # (K, 3)
            sub_r2 = r2[mask_near]         # (K,)
            sub_er2 = eff_r2[mask_near]    # (K,)
            sub_chem = rec_chem[mask_near]  # (K,)

            # Projection of each atom onto each ray direction: t = rel @ d -> (180, K)
            proj = dirs @ sub_rel.T
            # Perpendicular squared distance from ray line to atom center: perp2 = r2 - proj^2
            perp2 = sub_r2[None, :] - proj * proj
            hit_mat = (proj > 0.2) & (proj < ray_max) & (perp2 <= sub_er2[None, :])

            # Find closest hit atom along each ray
            ray_has_hit = np.any(hit_mat, axis=1)
            total_rays += len(dirs)
            total_hits += int(np.sum(ray_has_hit))

            is_floor = dirs[:, 2] < 0.0
            floor_rays += int(np.sum(is_floor))
            roof_rays += int(np.sum(~is_floor))
            floor_hits += int(np.sum(ray_has_hit & is_floor))
            roof_hits += int(np.sum(ray_has_hit & (~is_floor)))

            if np.any(ray_has_hit):
                proj_masked = np.where(hit_mat, proj, 1e9)
                nearest_k = np.argmin(proj_masked[ray_has_hit], axis=1)
                hit_chems = sub_chem[nearest_k]
                for c_id in (CHEM_BASE, CHEM_SUGAR, CHEM_PHOSPHATE):
                    chem_hits[c_id] += int(np.sum(hit_chems == c_id))

    encl_pct = 100.0 * total_hits / max(total_rays, 1)
    floor_pct = 100.0 * floor_hits / max(floor_rays, 1)
    roof_pct = 100.0 * roof_hits / max(roof_rays, 1)
    hit_sum = max(floor_hits + roof_hits, 1)
    floor_share = 100.0 * floor_hits / hit_sum
    roof_share = 100.0 * roof_hits / hit_sum

    chem_sum = max(int(chem_hits.sum()), 1)
    base_pct = 100.0 * float(chem_hits[CHEM_BASE]) / chem_sum
    sugar_pct = 100.0 * float(chem_hits[CHEM_SUGAR]) / chem_sum
    phos_pct = 100.0 * float(chem_hits[CHEM_PHOSPHATE]) / chem_sum

    lig_span = np.ptp(lig_xyz, axis=0) if len(lig_xyz) > 1 else np.array([4.0, 3.0, 2.0])
    cav_len = float(lig_span[0]) + 3.2
    cav_wid = float(lig_span[1]) + 3.2
    cav_dep = float(lig_span[2]) + 3.4

    # Fast approximate mean buriedness matching enclosure for consistent telemetry
    from ribomap.biophysics import compute_ligand_buriedness
    bur = compute_ligand_buriedness(result)
    mean_bur = float(np.mean(bur) * 100.0) if len(bur) > 0 else encl_pct

    rise_val = result.intercalation_sites[0].step_rise if result.intercalation_sites else None

    return PocketTelemetry(
        solid_angle_enclosure_pct=encl_pct,
        floor_enclosure_pct=floor_pct,
        roof_enclosure_pct=roof_pct,
        floor_share_pct=floor_share,
        roof_share_pct=roof_share,
        base_lining_pct=base_pct,
        sugar_lining_pct=sugar_pct,
        phosphate_lining_pct=phos_pct,
        cavity_length_a=cav_len,
        cavity_width_a=cav_wid,
        cavity_depth_a=cav_dep,
        mean_buriedness_pct=mean_bur,
        n_pocket_nt=len(result.pocket_nt_uids),
        n_metals=len(result.metals),
        n_waters=len(result.waters),
        contact_counts=result.summary_counts(),
        intercalation_rise_a=rise_val,
        n_tetrads=len(result.g_tetrads),
    )


def _extract_ortho_projection(
    sdf: np.ndarray,
    chem_grid: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    w_grid: np.ndarray,
    axis_order: tuple[int, int, int],
    w_cut: float,
    look_from_positive: bool = True,
) -> OrthoProjection:
    """Slice 3D SDF along `(u, v, w)` to produce bathymetric height map, cut wall, roof mask, AO & hillshade.

    `axis_order = (u_ax, v_ax, w_ax)` permutes `(X, Y, Z)` into `(u, v, w)`.
    Output arrays have shape `(len(v_grid), len(u_grid))` matching Matplotlib `imshow(..., origin='lower')`.
    """
    # Reorder volume to (Nv, Nu, Nw) so axis 0 = v (rows), axis 1 = u (cols), axis 2 = w (depth)
    perm = (axis_order[1], axis_order[0], axis_order[2])
    vol = np.transpose(sdf, perm)
    cvol = np.transpose(chem_grid, perm)
    nv, nu, nw = vol.shape

    # Index closest to cut plane w = w_cut
    k_cut = int(np.argmin(np.abs(w_grid - w_cut)))
    if not look_from_positive:
        # Flip w so index increases toward viewer
        vol = vol[:, :, ::-1]
        cvol = cvol[:, :, ::-1]
        w_eff = -w_grid[::-1]
        k_cut = nw - 1 - k_cut
        w_cut_eff = -w_cut
    else:
        w_eff = w_grid
        w_cut_eff = w_cut

    # Solid receptor occupancy (<= 0 inside nucleic acid molecular surface)
    solid = vol <= 0.0
    cut_mask = solid[:, :, k_cut]

    # Roof / front lid exists anywhere strictly IN FRONT of the cut plane (w > w_cut_eff + 0.5 Å)
    k_roof_start = min(k_cut + 2, nw)
    roof_mask = np.any(solid[:, :, k_roof_start:], axis=2) if k_roof_start < nw else np.zeros((nv, nu), dtype=bool)

    # Back-hemisphere bathymetric floor: highest w <= w_cut_eff where solid is True!
    back_solid = solid[:, :, : k_cut + 1]
    has_floor = np.any(back_solid, axis=2)

    # Find highest index k <= k_cut with back_solid == True
    rev_solid = back_solid[:, :, ::-1]
    first_from_top = np.argmax(rev_solid, axis=2)
    k_top = k_cut - first_from_top

    # Sub-voxel linear interpolation along w for silky-smooth topographic contours (zero stair-stepping!)
    depth_map = np.full((nv, nu), np.nan, dtype=float)
    chem_map = np.zeros((nv, nu), dtype=np.int8)

    iv, iu = np.where(has_floor)
    kt = k_top[iv, iu]
    w_hit = w_eff[kt].copy()
    # Refine between kt (inside, vol <= 0) and kt+1 (outside, vol > 0) when kt < k_cut
    can_interp = kt < k_cut
    iv_i = iv[can_interp]
    iu_i = iu[can_interp]
    kt_i = kt[can_interp]
    v_in = vol[iv_i, iu_i, kt_i]
    v_out = vol[iv_i, iu_i, kt_i + 1]
    denom = v_out - v_in
    frac = np.where(np.abs(denom) > 1e-5, np.clip(-v_in / np.where(np.abs(denom) > 1e-5, denom, 1.0), 0.0, 1.0), 0.0)
    dw = float(w_eff[1] - w_eff[0]) if nw > 1 else 0.3
    w_hit[can_interp] = w_eff[kt_i] + frac * dw

    depth_map[iv, iu] = w_hit if look_from_positive else -w_hit
    chem_map[iv, iu] = cvol[iv, iu, kt]

    # Multi-scale Ambient Occlusion (compare pixel elevation to smoothed local neighborhood height)
    # Deep crevices & pockets where neighbors rise higher above the pixel get darker architectural AO!
    filled = np.where(np.isnan(depth_map), float(w_grid[0]) - 2.0, depth_map if look_from_positive else -depth_map)
    ao = np.ones((nv, nu), dtype=float)

    def _box_blur_2d(img: np.ndarray, radius: int) -> np.ndarray:
        # Separable 1D box filter via cumulative sum (pure NumPy, ~1 ms)
        k = 2 * radius + 1
        p1 = np.pad(img, ((radius, radius), (0, 0)), mode="edge")
        c1 = np.cumsum(np.pad(p1, ((1, 0), (0, 0)), mode="constant"), axis=0)
        b1 = (c1[k:] - c1[:-k]) / k
        p2 = np.pad(b1, ((0, 0), (radius, radius)), mode="edge")
        c2 = np.cumsum(np.pad(p2, ((0, 0), (1, 0)), mode="constant"), axis=1)
        return (c2[:, k:] - c2[:, :-k]) / k

    # 3 spatial scales of cavity occlusion (fine ~1.2 Å, medium ~2.8 Å, wide ~5.5 Å)
    occ = np.zeros((nv, nu), dtype=float)
    for rad, weight in ((2, 0.35), (5, 0.40), (10, 0.25)):
        neigh_h = _box_blur_2d(filled, rad)
        diff = np.maximum(neigh_h - filled, 0.0)
        occ += weight * np.tanh(diff / 2.2)
    ao = np.clip(1.0 - 0.58 * occ, 0.38, 1.0)
    # Extra crisp ambient rim along cut-plane edges
    ao = np.where(cut_mask, 0.96, ao)

    # Subtle directional hillshade (top-left architectural drafting lamp at azimuth 315°, altitude 55°)
    du = float(u_grid[1] - u_grid[0]) if nu > 1 else 0.3
    dv = float(v_grid[1] - v_grid[0]) if nv > 1 else 0.3
    grad_v, grad_u = np.gradient(filled, dv, du)
    # Smooth gradient gently to avoid high-frequency noise
    grad_u = _box_blur_2d(grad_u, 1)
    grad_v = _box_blur_2d(grad_v, 1)
    nx = -grad_u
    ny = -grad_v
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    light = np.array([-0.42, 0.48, 0.77])
    light /= float(np.linalg.norm(light))
    hs = np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / nlen, 0.0, 1.0)
    hs = 0.62 + 0.38 * hs  # Keep shading architectural & light (never muddy black)

    return OrthoProjection(
        u_grid=u_grid,
        v_grid=v_grid,
        depth_map=depth_map,
        cut_mask=cut_mask,
        roof_mask=roof_mask,
        chem_map=chem_map,
        ao_map=ao,
        hillshade=hs,
        w_cut=w_cut,
        w_min=float(w_grid[0]),
        w_max=float(w_grid[-1]),
    )


def compute_pocket_volume(
    result: AnalysisResult,
    voxel_step: float = 0.24,
    pad_xy: float = 6.2,
    pad_z: float = 6.4,
    probe_smooth: float = 0.58,
) -> PocketVolume:
    """Build the complete PCA-aligned 3D pocket volume, orthographic height-maps, and telemetry."""
    origin, axes = _compute_pca_frame(result)

    def _to_pca(pts: np.ndarray) -> np.ndarray:
        return (pts - origin) @ axes.T

    lig_raw = np.array([a.coords for a in result.ligand.atoms], dtype=float)
    lig_xyz = _to_pca(lig_raw)

    # Bounding box tightly enclosing ligand + generous architectural pocket walls
    x_lo = float(lig_xyz[:, 0].min()) - pad_xy
    x_hi = float(lig_xyz[:, 0].max()) + pad_xy
    y_lo = float(lig_xyz[:, 1].min()) - pad_xy
    y_hi = float(lig_xyz[:, 1].max()) + pad_xy
    z_lo = float(lig_xyz[:, 2].min()) - pad_z
    z_hi = float(lig_xyz[:, 2].max()) + pad_z

    # For G-Quadruplex, extend z_lo to include the primary floor G-tetrads and cap z_hi cleanly
    # around any symmetry-mate capping roof without over-stretching the voxel box across a full dimer!
    if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
        tet_z = [float(_to_pca(t.centroid.reshape(1, 3))[0, 2]) for t in result.g_tetrads]
        floor_tz = [tz for tz in tet_z if -12.5 <= tz <= 0.5]
        roof_tz = [tz for tz in tet_z if 0.5 < tz <= 12.5]
        if floor_tz:
            z_lo = min(z_lo, float(min(floor_tz)) - 2.8)
        else:
            z_lo = min(z_lo, float(min(tet_z)) - 2.8)
        if roof_tz:
            z_hi = max(z_hi, min(float(min(roof_tz)) + 2.8, 11.2))
        else:
            z_hi = max(z_hi, float(lig_xyz[:, 2].max()) + 4.0)
    elif result.binding_mode == BindingMode.DNA_INTERCALATION and result.intercalation_sites:
        # Ensure both flanking ceiling & floor base pairs sit cleanly inside Z window!
        z_lo = min(z_lo, -6.8)
        z_hi = max(z_hi, 6.8)

    # Ensure comfortable minimum span along each axis for crisp orthographic proportions
    def _ensure_min_span(lo: float, hi: float, min_span: float) -> tuple[float, float]:
        if hi - lo < min_span:
            mid = 0.5 * (lo + hi)
            return mid - 0.5 * min_span, mid + 0.5 * min_span
        return lo, hi

    x_lo, x_hi = _ensure_min_span(x_lo, x_hi, 15.0)
    y_lo, y_hi = _ensure_min_span(y_lo, y_hi, 13.0)
    z_lo, z_hi = _ensure_min_span(z_lo, z_hi, 12.0)

    # Collect nearby nucleic acid receptor atoms (within bounding box + 3.0 Å margin)
    rec_coords_list: list[np.ndarray] = []
    rec_radii_list: list[float] = []
    rec_chem_list: list[int] = []
    rec_uids: list[str] = []

    for uid, nt in result.nucleotides.items():
        for aname, atom in nt.atoms.items():
            p = _to_pca(atom.coords.reshape(1, 3))[0]
            if (
                x_lo - 3.2 <= p[0] <= x_hi + 3.2
                and y_lo - 3.2 <= p[1] <= y_hi + 3.2
                and z_lo - 3.2 <= p[2] <= z_hi + 3.2
            ):
                rec_coords_list.append(p)
                rec_radii_list.append(VDW_RADII.get(atom.element, 1.65) + probe_smooth)
                rec_chem_list.append(_atom_chem_class(nt, aname))
                rec_uids.append(uid)

    rec_xyz = np.array(rec_coords_list, dtype=float) if rec_coords_list else np.zeros((0, 3), dtype=float)
    rec_radii = np.array(rec_radii_list, dtype=float) if rec_radii_list else np.zeros((0,), dtype=float)
    rec_chem = np.array(rec_chem_list, dtype=np.int8) if rec_chem_list else np.zeros((0,), dtype=np.int8)

    # Whole-nucleic-acid backbone trace (for Section Panel A orientation overview!)
    all_na_xyz: dict[str, np.ndarray] = {}
    for ch, uids in result.chain_order.items():
        pts_ch = []
        for uid in uids:
            nt = result.nucleotides[uid]
            anchor = nt.phosphate_coord
            if anchor is None:
                anchor = nt.sugar_centroid
            if anchor is None:
                anchor = nt.base_centroid
            if anchor is not None:
                pts_ch.append(_to_pca(anchor.reshape(1, 3))[0])
        if pts_ch:
            all_na_xyz[ch] = np.array(pts_ch, dtype=float)

    # Representative 3D anchor coordinate per interacting pocket nucleotide (prioritizing interacting atom!)
    pocket_nt_xyz: dict[str, np.ndarray] = {}
    for ix in result.interactions:
        if ix.nt_uid not in pocket_nt_xyz and ix.nt_uid in result.nucleotides:
            nt = result.nucleotides[ix.nt_uid]
            if ix.nt_atom in nt.atoms:
                pocket_nt_xyz[ix.nt_uid] = _to_pca(nt.atoms[ix.nt_atom].coords.reshape(1, 3))[0]
    for uid in result.pocket_nt_uids:
        if uid not in pocket_nt_xyz and uid in result.nucleotides:
            nt = result.nucleotides[uid]
            c = nt.base_centroid if nt.base_centroid is not None else next(iter(nt.atoms.values())).coords
            pocket_nt_xyz[uid] = _to_pca(c.reshape(1, 3))[0]

    # Metals & bridging waters in PCA frame
    metal_xyz = [
        (m.uid, m.element, m.charge_label, _to_pca(m.atom.coords.reshape(1, 3))[0])
        for m in result.metals
    ]
    water_xyz = [
        (w.uid, w.short_label, _to_pca(w.atom.coords.reshape(1, 3))[0])
        for w in result.waters
    ]

    # Build adaptive 3D voxel grid (capped cleanly at ~118 voxels/axis for ultra-crisp <0.15s contours!)
    nx = int(np.clip(round((x_hi - x_lo) / voxel_step), 68, 118))
    ny = int(np.clip(round((y_hi - y_lo) / voxel_step), 60, 102))
    nz = int(np.clip(round((z_hi - z_lo) / voxel_step), 54, 92))
    xs = np.linspace(x_lo, x_hi, nx)
    ys = np.linspace(y_lo, y_hi, ny)
    zs = np.linspace(z_lo, z_hi, nz)

    # Vectorized exact signed distance field (sphere union with smooth polynomial blend near boundaries)
    sdf = np.full((nx, ny, nz), 1e3, dtype=np.float32)
    chem_grid = np.zeros((nx, ny, nz), dtype=np.int8)

    # Pre-index bounds per atom so we only evaluate each atom inside its local 4.5 Å sub-cube (10x faster!)
    dx_g = float(xs[1] - xs[0])
    dy_g = float(ys[1] - ys[0])
    dz_g = float(zs[1] - zs[0])

    for a_i in range(len(rec_xyz)):
        ax0, ay0, az0 = float(rec_xyz[a_i, 0]), float(rec_xyz[a_i, 1]), float(rec_xyz[a_i, 2])
        rad = float(rec_radii[a_i])
        reach = rad + 1.15  # Only need exact SDF inside surface + 1.15 Å collar for smooth interpolation!
        ix0 = max(0, int(math.floor((ax0 - reach - x_lo) / dx_g)))
        ix1 = min(nx, int(math.ceil((ax0 + reach - x_lo) / dx_g)) + 1)
        iy0 = max(0, int(math.floor((ay0 - reach - y_lo) / dy_g)))
        iy1 = min(ny, int(math.ceil((ay0 + reach - y_lo) / dy_g)) + 1)
        iz0 = max(0, int(math.floor((az0 - reach - z_lo) / dz_g)))
        iz1 = min(nz, int(math.ceil((az0 + reach - z_lo) / dz_g)) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue

        gx = (xs[ix0:ix1] - ax0).astype(np.float32)
        gy = (ys[iy0:iy1] - ay0).astype(np.float32)
        gz = (zs[iz0:iz1] - az0).astype(np.float32)
        dist = np.sqrt(gx[:, None, None] ** 2 + gy[None, :, None] ** 2 + gz[None, None, :] ** 2) - np.float32(rad)

        sub_sdf = sdf[ix0:ix1, iy0:iy1, iz0:iz1]
        closer = dist < sub_sdf
        # Smooth union (k = 0.55 Å) welds adjacent nucleotide atoms into a sleek continuous Connolly surface!
        k_smooth = np.float32(0.55)
        h = np.maximum(k_smooth - np.abs(sub_sdf - dist), np.float32(0.0)) / k_smooth
        blended = np.minimum(sub_sdf, dist) - h * h * k_smooth * np.float32(0.25)
        sdf[ix0:ix1, iy0:iy1, iz0:iz1] = blended
        sub_chem = chem_grid[ix0:ix1, iy0:iy1, iz0:iz1]
        sub_chem[closer] = rec_chem[a_i]

    # Cut plane positions:
    # - XY plan slices at z_cut = +0.55 Å (cleanly exposes pocket floor + ligand + lifts front lid!)
    # - YZ transverse slices at x_cut = 0.0 Å (transverse canyon / G4 stack / intercalation sandwich!)
    # - XZ longitudinal slices at y_cut = 0.0 Å (longitudinal tunnel / groove floor!)
    z_cut = 0.55
    x_cut = 0.0
    y_cut = 0.0

    proj_xy = _extract_ortho_projection(
        sdf, chem_grid, xs, ys, zs, axis_order=(0, 1, 2), w_cut=z_cut, look_from_positive=True
    )
    proj_yz = _extract_ortho_projection(
        sdf, chem_grid, zs, ys, xs, axis_order=(2, 1, 0), w_cut=x_cut, look_from_positive=True
    )
    proj_xz = _extract_ortho_projection(
        sdf, chem_grid, xs, zs, ys, axis_order=(0, 2, 1), w_cut=y_cut, look_from_positive=True
    )

    telemetry = _compute_solid_angle_telemetry(
        result=result,
        lig_xyz=lig_xyz,
        rec_xyz=rec_xyz,
        rec_radii=rec_radii - probe_smooth,
        rec_chem=rec_chem,
        bounds_x=(x_lo, x_hi),
        bounds_y=(y_lo, y_hi),
        bounds_z=(z_lo, z_hi),
    )

    return PocketVolume(
        origin=origin,
        axes=axes,
        lig_xyz=lig_xyz,
        rec_xyz=rec_xyz,
        rec_radii=rec_radii,
        rec_chem=rec_chem,
        rec_nt_uids=rec_uids,
        all_na_xyz=all_na_xyz,
        pocket_nt_xyz=pocket_nt_xyz,
        metal_xyz=metal_xyz,
        water_xyz=water_xyz,
        bounds_x=(x_lo, x_hi),
        bounds_y=(y_lo, y_hi),
        bounds_z=(z_lo, z_hi),
        xs=xs,
        ys=ys,
        zs=zs,
        sdf=sdf,
        chem_grid=chem_grid,
        proj_xy=proj_xy,
        proj_yz=proj_yz,
        proj_xz=proj_xz,
        telemetry=telemetry,
    )
