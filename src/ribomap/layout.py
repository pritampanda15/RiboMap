"""Mode-aware, collision-free 2D force-directed radial layout for RiboMap pocket maps."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ribomap.models import (
    AnalysisResult,
    BindingMode,
    Interaction,
    InteractionType,
    StackingFace,
)


@dataclass
class NodeLayout:
    """2D placement and bounding box for a nucleotide tile, metal hexagon, or water node."""

    uid: str
    kind: str  # "nucleotide" | "metal" | "water"
    x: float
    y: float
    width: float
    height: float
    anchor_x: float
    anchor_y: float
    fixed: bool = False


@dataclass
class PocketLayout:
    """Complete 2D coordinate layout for the Pocket Contact Map panel."""

    ligand_coords: np.ndarray  # shape (N, 2) scaled & centered around (0, 0)
    ring_centroids_2d: list[np.ndarray]
    nodes: dict[str, NodeLayout]
    xlim: tuple[float, float]
    ylim: tuple[float, float]


def _scale_ligand_2d(raw_2d: np.ndarray, target_span: float = 6.8) -> np.ndarray:
    """Center ligand 2D coordinates at origin and normalize scale for crisp bond spacing."""
    pts = raw_2d.astype(float).copy()
    pts -= pts.mean(axis=0)
    span_x = float(pts[:, 0].max() - pts[:, 0].min()) if len(pts) > 1 else 1.0
    span_y = float(pts[:, 1].max() - pts[:, 1].min()) if len(pts) > 1 else 1.0
    max_span = max(span_x, span_y, 1e-4)
    scale = target_span / max_span
    pts *= scale
    # Prevent compact small ligands from blowing up too huge
    if len(pts) <= 12:
        pts *= 0.72
    elif len(pts) >= 38:
        pts *= 1.12
    return pts


def _project_3d_dir_to_2d(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    point_3d: np.ndarray,
    anchor_idx: int,
) -> np.ndarray:
    """Map a 3D direction (point_3d - anchor_3d) into the 2D ligand plane via least-squares fit."""
    lig_3d = np.array([a.coords for a in result.ligand.atoms], dtype=float)
    if len(lig_3d) < 3:
        return np.array([0.0, 1.0])
    c3 = lig_3d - lig_3d.mean(axis=0)
    c2 = lig_2d - lig_2d.mean(axis=0)
    # Solve c3 @ M ≈ c2 (3x2 linear projection from 3D pocket space to 2D canvas)
    mat, _, _, _ = np.linalg.lstsq(c3, c2, rcond=None)
    anchor_3d = lig_3d[anchor_idx]
    vec_3d = point_3d - anchor_3d
    vec_2d = vec_3d @ mat
    norm = float(np.linalg.norm(vec_2d))
    if norm < 1e-4:
        # Fallback: radial outward from ligand 2D centroid
        radial = lig_2d[anchor_idx]
        rn = float(np.linalg.norm(radial))
        return radial / rn if rn > 1e-4 else np.array([0.0, 1.0])
    return vec_2d / norm


def _anchor_for_nt(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    ring_c2d: list[np.ndarray],
    nt_uid: str,
) -> tuple[np.ndarray, int]:
    """Find the best 2D ligand anchor position & atom index for a nucleotide."""
    ixs = [ix for ix in result.interactions if ix.nt_uid == nt_uid]
    if not ixs:
        return np.array([0.0, 0.0]), 0

    # Priority: H-bond > Metal inner > Pi-stacking > Covalent > Water > Metal outer > other
    prio = {
        InteractionType.HYDROGEN_BOND: 0,
        InteractionType.COVALENT_METAL: 1,
        InteractionType.METAL_INNER: 2,
        InteractionType.PI_STACKING: 3,
        InteractionType.ELECTROSTATIC: 4,
        InteractionType.WATER_BRIDGE: 5,
        InteractionType.METAL_OUTER: 6,
        InteractionType.C5_METHYL: 7,
        InteractionType.CH_O_CONTACT: 8,
        InteractionType.HYDROPHOBIC: 9,
        InteractionType.HALOGEN_BOND: 2,
    }
    ixs.sort(key=lambda x: (prio.get(x.interaction_type, 10), x.distance))
    best = ixs[0]
    if best.interaction_type == InteractionType.PI_STACKING and best.ligand_ring_idx is not None:
        if best.ligand_ring_idx < len(ring_c2d):
            return ring_c2d[best.ligand_ring_idx].copy(), best.ligand_atom_idx
    return lig_2d[best.ligand_atom_idx].copy(), best.ligand_atom_idx


def compute_pocket_layout(result: AnalysisResult) -> PocketLayout:
    """Compute a crisp, collision-free, mode-aware 2D pocket contact map layout."""
    raw_2d = result.ligand.coords_2d
    if raw_2d is None:
        raw_2d = np.array([a.coords[:2] for a in result.ligand.atoms], dtype=float)

    lig_2d = _scale_ligand_2d(raw_2d, target_span=7.0)
    ring_c2d = [
        lig_2d[ring.atom_indices].mean(axis=0) for ring in result.ligand.rings
    ]

    # Standard node dimensions in data units (generously sized for >= 5 pt Nature typography)
    nt_w, nt_h = 1.92, 1.02
    metal_w, metal_h = 1.48, 1.32
    water_w, water_h = 1.04, 1.04

    nodes: dict[str, NodeLayout] = {}

    # ------------------------------------------------------------------
    # 1. Mode-specialized seed placement (gives iconic structural geometry)
    # ------------------------------------------------------------------
    if result.binding_mode == BindingMode.G_QUADRUPLEX and result.g_tetrads:
        _seed_g4_layout(result, lig_2d, ring_c2d, nodes, nt_w, nt_h, metal_w, metal_h, water_w, water_h)
    elif result.binding_mode == BindingMode.DNA_INTERCALATION and result.intercalation_sites:
        _seed_intercalation_layout(result, lig_2d, ring_c2d, nodes, nt_w, nt_h, metal_w, metal_h, water_w, water_h)
    elif result.binding_mode in (BindingMode.DNA_MINOR_GROOVE, BindingMode.DNA_MAJOR_GROOVE) and len(result.chain_order) >= 2:
        _seed_dna_groove_layout(result, lig_2d, ring_c2d, nodes, nt_w, nt_h, metal_w, metal_h, water_w, water_h)
    else:
        _seed_radial_pocket_layout(result, lig_2d, ring_c2d, nodes, nt_w, nt_h, metal_w, metal_h, water_w, water_h)

    # ------------------------------------------------------------------
    # 2. Deterministic force-directed collision & clearance relaxation
    # ------------------------------------------------------------------
    _relax_layout(result, lig_2d, nodes)

    # ------------------------------------------------------------------
    # 3. Compute tight balanced bounding box (with generous top header headroom)
    # ------------------------------------------------------------------
    xs = list(lig_2d[:, 0])
    ys = list(lig_2d[:, 1])
    for nd in nodes.values():
        xs.extend([nd.x - nd.width * 0.72, nd.x + nd.width * 0.72])
        ys.extend([nd.y - nd.height * 0.72, nd.y + nd.height * 0.72])

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    span_x = max(xmax - xmin, 6.0)
    span_y = max(ymax - ymin, 5.0)
    pad_x = max(1.25, span_x * 0.085)
    pad_bot = max(1.05, span_y * 0.085)
    pad_top = max(2.15, span_y * 0.19)  # Clear room for Panel A title + subtitle

    return PocketLayout(
        ligand_coords=lig_2d,
        ring_centroids_2d=ring_c2d,
        nodes=nodes,
        xlim=(xmin - pad_x, xmax + pad_x),
        ylim=(ymin - pad_bot, ymax + pad_top),
    )


def _seed_radial_pocket_layout(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    ring_c2d: list[np.ndarray],
    nodes: dict[str, NodeLayout],
    nt_w: float,
    nt_h: float,
    metal_w: float,
    metal_h: float,
    water_w: float,
    water_h: float,
) -> None:
    """Seed RNA riboswitch / general pocket layout radially around interacting ligand atoms."""
    # Map metal-mediated nucleotides so they fan cleanly outside their metal hexagon
    nt_only_via_metal: dict[str, str] = {}
    nt_direct_types: dict[str, set[InteractionType]] = defaultdict(set)
    for ix in result.interactions:
        nt_direct_types[ix.nt_uid].add(ix.interaction_type)
    for ix in result.interactions:
        if ix.interaction_type in (InteractionType.METAL_INNER, InteractionType.METAL_OUTER) and ix.mediator_uid:
            # If nucleotide has no direct non-metal contact, attach it radially beyond the metal
            direct_non_metal = nt_direct_types[ix.nt_uid] - {
                InteractionType.METAL_INNER,
                InteractionType.METAL_OUTER,
            }
            if not direct_non_metal and ix.nt_uid not in nt_only_via_metal:
                nt_only_via_metal[ix.nt_uid] = ix.mediator_uid

    # 1. Place metals close to their chelated ligand atoms
    lig_center = lig_2d.mean(axis=0)
    for m_idx, metal in enumerate(result.metals):
        if metal.inner_ligand_atoms:
            idxs = [result.ligand.atom_name_to_idx[a] for a, _ in metal.inner_ligand_atoms if a in result.ligand.atom_name_to_idx]
            anchor = lig_2d[idxs].mean(axis=0) if idxs else lig_center
            a_idx = idxs[0] if idxs else 0
        else:
            anchor = lig_center
            a_idx = 0

        # Push outward from ligand center along the 3D->2D direction
        d2 = _project_3d_dir_to_2d(result, lig_2d, metal.atom.coords, a_idx)
        outward = anchor - lig_center
        if float(np.linalg.norm(outward)) > 0.4:
            outward = outward / float(np.linalg.norm(outward))
            # Blend outward and 3D direction; separate multiple metals slightly in angle
            dir_v = 0.55 * outward + 0.45 * d2
        else:
            dir_v = d2
        if float(np.linalg.norm(dir_v)) < 1e-4:
            dir_v = np.array([1.0, 0.35 if m_idx % 2 == 0 else -0.35])
        dir_v = dir_v / float(np.linalg.norm(dir_v))
        # Separate twin metals (e.g. MG101 / MG102 on TPP pyrophosphate) cleanly top vs bottom
        if len(result.metals) >= 2:
            ang = math.atan2(dir_v[1], dir_v[0])
            ang += 0.55 if m_idx % 2 == 0 else -0.55
            dir_v = np.array([math.cos(ang), math.sin(ang)])

        pos = anchor + dir_v * 2.55
        nodes[metal.uid] = NodeLayout(
            uid=metal.uid,
            kind="metal",
            x=float(pos[0]),
            y=float(pos[1]),
            width=metal_w,
            height=metal_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # 2. Place stacking sandwiches cleanly ABOVE (+y) and BELOW (-y) their stacked ligand ring
    sandwich_placed: set[str] = set()
    for sw in result.sandwiches:
        rc = ring_c2d[sw.ligand_ring_idx] if sw.ligand_ring_idx < len(ring_c2d) else lig_center
        for k, uid in enumerate(sw.above_nts):
            dx = (k - 0.5 * (len(sw.above_nts) - 1)) * 2.35
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(rc[0] + dx),
                y=float(rc[1] + 3.15),
                width=nt_w,
                height=nt_h,
                anchor_x=float(rc[0]),
                anchor_y=float(rc[1]),
            )
            sandwich_placed.add(uid)
        for k, uid in enumerate(sw.below_nts):
            dx = (k - 0.5 * (len(sw.below_nts) - 1)) * 2.35
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(rc[0] + dx),
                y=float(rc[1] - 3.15),
                width=nt_w,
                height=nt_h,
                anchor_x=float(rc[0]),
                anchor_y=float(rc[1]),
            )
            sandwich_placed.add(uid)

    # 3. Place remaining direct nucleotides radially outward from their anchor ligand atom
    metal_fan_buckets: dict[str, list[str]] = defaultdict(list)
    for uid in result.pocket_nt_uids:
        if uid in sandwich_placed:
            continue
        if uid in nt_only_via_metal and nt_only_via_metal[uid] in nodes:
            metal_fan_buckets[nt_only_via_metal[uid]].append(uid)
            continue

        nt = result.nucleotides[uid]
        anchor, a_idx = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
        pt3 = nt.base_centroid if nt.base_centroid is not None else next(iter(nt.atoms.values())).coords
        d2 = _project_3d_dir_to_2d(result, lig_2d, pt3, a_idx)
        outward = anchor - lig_center
        if float(np.linalg.norm(outward)) > 0.5:
            outward = outward / float(np.linalg.norm(outward))
            dir_v = 0.60 * outward + 0.40 * d2
        else:
            dir_v = d2
        if float(np.linalg.norm(dir_v)) < 1e-4:
            dir_v = np.array([0.0, 1.0])
        dir_v = dir_v / float(np.linalg.norm(dir_v))

        pos = anchor + dir_v * 3.35
        nodes[uid] = NodeLayout(
            uid=uid,
            kind="nucleotide",
            x=float(pos[0]),
            y=float(pos[1]),
            width=nt_w,
            height=nt_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # 4. Fan metal-only outer/inner-sphere nucleotides cleanly in an arc outside each metal
    for m_uid, nt_uids in metal_fan_buckets.items():
        m_nd = nodes[m_uid]
        m_pos = np.array([m_nd.x, m_nd.y])
        base_dir = m_pos - np.array([m_nd.anchor_x, m_nd.anchor_y])
        base_ang = math.atan2(base_dir[1], base_dir[0])
        spread = min(1.75, 0.52 * max(len(nt_uids) - 1, 1))
        for k, uid in enumerate(nt_uids):
            frac = 0.0 if len(nt_uids) == 1 else (k / (len(nt_uids) - 1) - 0.5)
            ang = base_ang + frac * spread
            pos = m_pos + np.array([math.cos(ang), math.sin(ang)]) * 2.95
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(pos[0]),
                y=float(pos[1]),
                width=nt_w,
                height=nt_h,
                anchor_x=float(m_pos[0]),
                anchor_y=float(m_pos[1]),
            )

    # 5. Place direct bridging waters cleanly halfway between ligand atom and target nucleotide
    for wm in result.waters:
        if not wm.ligand_contacts or not wm.na_contacts:
            continue
        l_name = wm.ligand_contacts[0][0]
        l_idx = result.ligand.atom_name_to_idx.get(l_name, 0)
        l_pos = lig_2d[l_idx]
        t_uid = wm.na_contacts[0][0]
        if t_uid in nodes:
            t_pos = np.array([nodes[t_uid].x, nodes[t_uid].y])
            mid = 0.52 * l_pos + 0.48 * t_pos
            # Tiny perpendicular nudge so water doesn't sit right on top of a direct H-bond
            seg = t_pos - l_pos
            sn = float(np.linalg.norm(seg))
            if sn > 1e-4:
                perp = np.array([-seg[1], seg[0]]) / sn
                mid = mid + perp * 0.55
        else:
            mid = l_pos + np.array([0.0, 1.8])
        nodes[wm.uid] = NodeLayout(
            uid=wm.uid,
            kind="water",
            x=float(mid[0]),
            y=float(mid[1]),
            width=water_w,
            height=water_h,
            anchor_x=float(l_pos[0]),
            anchor_y=float(l_pos[1]),
        )


def _seed_g4_layout(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    ring_c2d: list[np.ndarray],
    nodes: dict[str, NodeLayout],
    nt_w: float,
    nt_h: float,
    metal_w: float,
    metal_h: float,
    water_w: float,
    water_h: float,
) -> None:
    """Seed G-Quadruplex layout: cyclic 4-G quartet frame + central K+ + flanking loops."""
    lig_c3 = result.ligand.centroid
    top_tetrad = min(result.g_tetrads, key=lambda t: float(np.linalg.norm(t.centroid - lig_c3)))
    tetrad_uids = list(top_tetrad.nucleotide_uids)

    # Place the 4 tetrad guanines symmetrically around the ligand at the 4 diagonal corners
    # matching their 3D->2D cyclic orientation!
    span_x = max(float(lig_2d[:, 0].max() - lig_2d[:, 0].min()) * 0.5, 2.8)
    span_y = max(float(lig_2d[:, 1].max() - lig_2d[:, 1].min()) * 0.5, 2.4)
    rx = span_x + 1.85
    ry = span_y + 2.05

    # Compute 3D->2D angles for each tetrad G to assign closest corner cleanly
    corners = [
        (math.radians(40), np.array([rx, ry])),
        (math.radians(140), np.array([-rx, ry])),
        (math.radians(220), np.array([-rx, -ry])),
        (math.radians(320), np.array([rx, -ry])),
    ]
    # Preserve cyclic order around the quartet!
    g0_nt = result.nucleotides[tetrad_uids[0]]
    d0 = _project_3d_dir_to_2d(result, lig_2d, g0_nt.base_centroid, 0) if g0_nt.base_centroid is not None else np.array([1.0, 1.0])
    ang0 = math.atan2(d0[1], d0[0])
    # Pick starting corner closest to ang0
    start_c = min(range(4), key=lambda k: abs(math.atan2(math.sin(corners[k][0] - ang0), math.cos(corners[k][0] - ang0))))

    for k, uid in enumerate(tetrad_uids):
        c_pos = corners[(start_c + k) % 4][1]
        anchor, _ = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
        nodes[uid] = NodeLayout(
            uid=uid,
            kind="nucleotide",
            x=float(c_pos[0]),
            y=float(c_pos[1]),
            width=nt_w,
            height=nt_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # Place central K+ channel ion closest to the active tetrad in an open spot inside/beside quartet
    if result.metals:
        top_ion = min(result.metals, key=lambda m: float(np.linalg.norm(m.atom.coords - top_tetrad.centroid)))
        # Put K+ nicely at bottom-center or top-center gap of the quartet frame
        nodes[top_ion.uid] = NodeLayout(
            uid=top_ion.uid,
            kind="metal",
            x=0.0,
            y=float(-ry - 0.15),
            width=metal_w,
            height=metal_h,
            anchor_x=0.0,
            anchor_y=0.0,
        )

    # Place non-tetrad loop nucleotides (e.g. dT6, dT12, dT24) radially outside their contact atoms
    for uid in result.pocket_nt_uids:
        if uid in nodes:
            continue
        nt = result.nucleotides[uid]
        anchor, a_idx = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
        pt3 = nt.base_centroid if nt.base_centroid is not None else next(iter(nt.atoms.values())).coords
        d2 = _project_3d_dir_to_2d(result, lig_2d, pt3, a_idx)
        out = anchor
        if float(np.linalg.norm(out)) > 0.6:
            out = out / float(np.linalg.norm(out))
            dv = 0.65 * out + 0.35 * d2
        else:
            dv = d2
        dv = dv / (float(np.linalg.norm(dv)) + 1e-6)
        pos = anchor + dv * 3.1
        nodes[uid] = NodeLayout(
            uid=uid,
            kind="nucleotide",
            x=float(pos[0]),
            y=float(pos[1]),
            width=nt_w,
            height=nt_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # Direct bridging waters
    for wm in result.waters:
        if not wm.ligand_contacts or not wm.na_contacts:
            continue
        l_idx = result.ligand.atom_name_to_idx.get(wm.ligand_contacts[0][0], 0)
        l_pos = lig_2d[l_idx]
        t_uid = wm.na_contacts[0][0]
        if t_uid in nodes:
            t_pos = np.array([nodes[t_uid].x, nodes[t_uid].y])
            mid = 0.48 * l_pos + 0.52 * t_pos
            seg = t_pos - l_pos
            sn = float(np.linalg.norm(seg))
            if sn > 1e-4:
                mid = mid + np.array([-seg[1], seg[0]]) / sn * 0.65
        else:
            mid = l_pos + np.array([0.0, 2.0])
        nodes[wm.uid] = NodeLayout(
            uid=wm.uid,
            kind="water",
            x=float(mid[0]),
            y=float(mid[1]),
            width=water_w,
            height=water_h,
            anchor_x=float(l_pos[0]),
            anchor_y=float(l_pos[1]),
        )


def _seed_intercalation_layout(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    ring_c2d: list[np.ndarray],
    nodes: dict[str, NodeLayout],
    nt_w: float,
    nt_h: float,
    metal_w: float,
    metal_h: float,
    water_w: float,
    water_h: float,
) -> None:
    """Seed B-DNA Intercalation Sandwich: upper BP above planar rings, lower BP below, groove flanking."""
    site = result.intercalation_sites[0]
    upper_pair = list(site.upper_pair)
    lower_pair = list(site.lower_pair)

    # Determine which pair has positive vs negative stacking face so ABOVE sits at +y and BELOW at -y
    stack_face_by_nt = {
        ix.nt_uid: ix.stacking_face
        for ix in result.interactions
        if ix.interaction_type == InteractionType.PI_STACKING
    }
    upper_below = sum(1 for u in upper_pair if stack_face_by_nt.get(u) == StackingFace.BELOW)
    lower_above = sum(1 for u in lower_pair if stack_face_by_nt.get(u) == StackingFace.ABOVE)
    if upper_below > lower_above:
        upper_pair, lower_pair = lower_pair, upper_pair

    ring_cx = float(ring_c2d[site.ligand_ring_idx][0]) if site.ligand_ring_idx < len(ring_c2d) else 0.0
    ymax_lig = float(lig_2d[:, 1].max())
    ymin_lig = float(lig_2d[:, 1].min())

    # Sort each base pair left-to-right by their 2D ligand anchor x so interaction lines don't cross!
    def _sort_pair(pair: list[str]) -> list[str]:
        return sorted(pair, key=lambda u: float(_anchor_for_nt(result, lig_2d, ring_c2d, u)[0][0]))

    for row_y, pair in [(ymax_lig + 2.35, _sort_pair(upper_pair)), (ymin_lig - 2.35, _sort_pair(lower_pair))]:
        for k, uid in enumerate(pair):
            anchor, _ = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
            x_pos = ring_cx + (-1.65 if k == 0 else 1.65)
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(x_pos),
                y=float(row_y),
                width=nt_w,
                height=nt_h,
                anchor_x=float(anchor[0]),
                anchor_y=float(anchor[1]),
            )

    # Remaining groove-contacting nucleotides (e.g., dT4, dA3* around daunosamine sugar)
    for uid in result.pocket_nt_uids:
        if uid in nodes:
            continue
        anchor, a_idx = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
        nt = result.nucleotides[uid]
        pt3 = nt.base_centroid if nt.base_centroid is not None else next(iter(nt.atoms.values())).coords
        d2 = _project_3d_dir_to_2d(result, lig_2d, pt3, a_idx)
        out = anchor / (float(np.linalg.norm(anchor)) + 1e-6) if float(np.linalg.norm(anchor)) > 0.5 else d2
        dv = 0.65 * out + 0.35 * d2
        dv = dv / (float(np.linalg.norm(dv)) + 1e-6)
        pos = anchor + dv * 2.9
        nodes[uid] = NodeLayout(
            uid=uid,
            kind="nucleotide",
            x=float(pos[0]),
            y=float(pos[1]),
            width=nt_w,
            height=nt_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # Metals (e.g. Na+ 9)
    for metal in result.metals:
        if metal.inner_ligand_atoms:
            idxs = [result.ligand.atom_name_to_idx[a] for a, _ in metal.inner_ligand_atoms if a in result.ligand.atom_name_to_idx]
            anchor = lig_2d[idxs].mean(axis=0) if idxs else np.zeros(2)
        else:
            anchor = np.zeros(2)
        out = anchor / (float(np.linalg.norm(anchor)) + 1e-6) if float(np.linalg.norm(anchor)) > 0.5 else np.array([-1.0, 0.0])
        pos = anchor + out * 2.4
        nodes[metal.uid] = NodeLayout(
            uid=metal.uid,
            kind="metal",
            x=float(pos[0]),
            y=float(pos[1]),
            width=metal_w,
            height=metal_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )

    # Waters
    for wm in result.waters:
        if not wm.ligand_contacts or not wm.na_contacts:
            continue
        l_idx = result.ligand.atom_name_to_idx.get(wm.ligand_contacts[0][0], 0)
        l_pos = lig_2d[l_idx]
        t_uid = wm.na_contacts[0][0]
        if t_uid in nodes:
            t_pos = np.array([nodes[t_uid].x, nodes[t_uid].y])
            mid = 0.45 * l_pos + 0.55 * t_pos
            seg = t_pos - l_pos
            sn = float(np.linalg.norm(seg))
            if sn > 1e-4:
                mid = mid + np.array([-seg[1], seg[0]]) / sn * 0.6
        else:
            mid = l_pos + np.array([0.0, -2.0])
        nodes[wm.uid] = NodeLayout(
            uid=wm.uid,
            kind="water",
            x=float(mid[0]),
            y=float(mid[1]),
            width=water_w,
            height=water_h,
            anchor_x=float(l_pos[0]),
            anchor_y=float(l_pos[1]),
        )


def _seed_dna_groove_layout(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    ring_c2d: list[np.ndarray],
    nodes: dict[str, NodeLayout],
    nt_w: float,
    nt_h: float,
    metal_w: float,
    metal_h: float,
    water_w: float,
    water_h: float,
) -> None:
    """Seed unrolled antiparallel DNA groove corridor: Strand A along upper wall, Strand B along lower wall."""
    chains = list(result.chain_order.keys())[:2]
    strand_a = [u for u in result.chain_order[chains[0]] if u in set(result.pocket_nt_uids)]
    strand_b = [u for u in result.chain_order[chains[1]] if u in set(result.pocket_nt_uids)]

    # Check whether Strand A's anchor x-coordinates increase or decrease along 5'->3'
    if len(strand_a) >= 2:
        ax_first = float(_anchor_for_nt(result, lig_2d, ring_c2d, strand_a[0])[0][0])
        ax_last = float(_anchor_for_nt(result, lig_2d, ring_c2d, strand_a[-1])[0][0])
        a_dir = 1 if ax_last >= ax_first else -1
    else:
        a_dir = 1

    # Antiparallel ordering: if Strand A runs left->right, Strand B runs right->left!
    ordered_a = strand_a if a_dir >= 0 else list(reversed(strand_a))
    ordered_b = list(reversed(strand_b)) if a_dir >= 0 else strand_b

    ymax_lig = float(lig_2d[:, 1].max())
    ymin_lig = float(lig_2d[:, 1].min())
    xmin_lig = float(lig_2d[:, 0].min())
    xmax_lig = float(lig_2d[:, 0].max())

    def _place_wall(ordered: list[str], y_wall: float) -> None:
        n = len(ordered)
        if n == 0:
            return
        # Blend exact anchor-x with uniform horizontal spacing to guarantee zero crowding
        span = max(xmax_lig - xmin_lig + 1.8, (n - 1) * 2.15)
        xs_unif = np.linspace(-0.5 * span, 0.5 * span, n) if n > 1 else np.array([0.0])
        for k, uid in enumerate(ordered):
            anchor, _ = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
            x_blend = 0.65 * float(xs_unif[k]) + 0.35 * float(anchor[0])
            # Gentle arch along the groove corridor so it feels organic and keeps edges clean
            arch = 0.45 * (1.0 - ((2.0 * k / max(n - 1, 1)) - 1.0) ** 2) if n > 2 else 0.0
            y_pos = y_wall + (arch if y_wall > 0 else -arch)
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(x_blend),
                y=float(y_pos),
                width=nt_w,
                height=nt_h,
                anchor_x=float(anchor[0]),
                anchor_y=float(anchor[1]),
            )

    _place_wall(ordered_a, ymax_lig + 2.35)
    _place_wall(ordered_b, ymin_lig - 2.35)

    # Any extra nucleotides / metals / waters
    for uid in result.pocket_nt_uids:
        if uid not in nodes:
            anchor, _ = _anchor_for_nt(result, lig_2d, ring_c2d, uid)
            nodes[uid] = NodeLayout(
                uid=uid,
                kind="nucleotide",
                x=float(anchor[0]),
                y=float(ymax_lig + 3.8),
                width=nt_w,
                height=nt_h,
                anchor_x=float(anchor[0]),
                anchor_y=float(anchor[1]),
            )
    for metal in result.metals:
        anchor = np.zeros(2)
        nodes[metal.uid] = NodeLayout(
            uid=metal.uid,
            kind="metal",
            x=float(xmax_lig + 2.2),
            y=0.0,
            width=metal_w,
            height=metal_h,
            anchor_x=float(anchor[0]),
            anchor_y=float(anchor[1]),
        )
    for wm in result.waters:
        if not wm.ligand_contacts or not wm.na_contacts:
            continue
        l_idx = result.ligand.atom_name_to_idx.get(wm.ligand_contacts[0][0], 0)
        l_pos = lig_2d[l_idx]
        t_uid = wm.na_contacts[0][0]
        t_pos = np.array([nodes[t_uid].x, nodes[t_uid].y]) if t_uid in nodes else l_pos + np.array([0.0, 1.8])
        mid = 0.5 * l_pos + 0.5 * t_pos
        nodes[wm.uid] = NodeLayout(
            uid=wm.uid,
            kind="water",
            x=float(mid[0]),
            y=float(mid[1]),
            width=water_w,
            height=water_h,
            anchor_x=float(l_pos[0]),
            anchor_y=float(l_pos[1]),
        )


def _relax_layout(
    result: AnalysisResult,
    lig_2d: np.ndarray,
    nodes: dict[str, NodeLayout],
) -> None:
    """Deterministic bounding-box repulsion + ligand clearance + gentle spring relaxation."""
    uids = list(nodes.keys())
    if not uids:
        return

    # Save initial ideal positions for gentle anchoring
    home = {u: np.array([nodes[u].x, nodes[u].y], dtype=float) for u in uids}
    pos = {u: home[u].copy() for u in uids}

    for step in range(220):
        forces = {u: np.zeros(2, dtype=float) for u in uids}
        decay = 1.0 - 0.65 * (step / 220.0)

        # 1. Gentle tether toward mode-seeded home + anchor attraction
        for u in uids:
            nd = nodes[u]
            anchor = np.array([nd.anchor_x, nd.anchor_y], dtype=float)
            # Soft pull toward home preserves biological symmetry (G4 corners, groove walls, sandwiches)
            forces[u] += (home[u] - pos[u]) * 0.08
            # Mild tether so no tile drifts too far from its interacting anchor
            diff_a = pos[u] - anchor
            da = float(np.linalg.norm(diff_a))
            ideal_d = 1.55 if nd.kind == "water" else (2.15 if nd.kind == "metal" else 2.85)
            if da > ideal_d + 1.4:
                forces[u] -= (diff_a / da) * (da - (ideal_d + 1.4)) * 0.14

        # 2. Hard bounding-box clearance between every pair of placed nodes
        for i in range(len(uids)):
            u = uids[i]
            nu = nodes[u]
            for j in range(i + 1, len(uids)):
                v = uids[j]
                nv = nodes[v]
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                # Generous padding for 2'-OH pentagon, PO4 dot, distance labels, and breathing whitespace
                pad = 0.78 if ("nucleotide" in (nu.kind, nv.kind)) else 0.56
                min_x = 0.5 * (nu.width + nv.width) + pad
                min_y = 0.5 * (nu.height + nv.height) + pad
                ox = min_x - abs(dx)
                oy = min_y - abs(dy)
                if ox > 0 and oy > 0:
                    # Push apart primarily along the axis of least overlap, plus diagonal safety
                    if ox < oy:
                        sx = 1.0 if dx >= 0 else -1.0
                        if abs(dx) < 1e-4:
                            sx = 1.0 if (i % 2 == 0) else -1.0
                        push = np.array([sx * ox * 0.58, (0.08 if dy >= 0 else -0.08) * oy])
                    else:
                        sy = 1.0 if dy >= 0 else -1.0
                        if abs(dy) < 1e-4:
                            sy = 1.0 if (i % 2 == 0) else -1.0
                        push = np.array([(0.08 if dx >= 0 else -0.08) * ox, sy * oy * 0.58])
                    forces[u] += push
                    forces[v] -= push

        # 3. Strict clearance from EVERY ligand heavy atom (never overlap chemical bonds!)
        for u in uids:
            nd = nodes[u]
            # Water circles can sit slightly closer to ligand atoms than large nucleotide tiles
            clear_x = nd.width * 0.5 + (0.76 if nd.kind == "water" else 1.18)
            clear_y = nd.height * 0.5 + (0.76 if nd.kind == "water" else 1.18)
            diffs = pos[u][None, :] - lig_2d  # (N, 2)
            ox = clear_x - np.abs(diffs[:, 0])
            oy = clear_y - np.abs(diffs[:, 1])
            hit = (ox > 0) & (oy > 0)
            if np.any(hit):
                for idx in np.where(hit)[0]:
                    dx, dy = float(diffs[idx, 0]), float(diffs[idx, 1])
                    d = math.hypot(dx, dy)
                    if d < 1e-4:
                        push_dir = pos[u] / (float(np.linalg.norm(pos[u])) + 1e-4)
                    else:
                        push_dir = np.array([dx / d, dy / d])
                    mag = min(float(ox[idx]), float(oy[idx])) * 0.72
                    forces[u] += push_dir * mag

        # Apply clamped step
        for u in uids:
            f = forces[u]
            fn = float(np.linalg.norm(f))
            if fn > 0.65:
                f = f * (0.65 / fn)
            pos[u] += f * decay

    for u in uids:
        nodes[u].x = float(pos[u][0])
        nodes[u].y = float(pos[u][1])
