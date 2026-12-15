"""Biophysical calculations for RiboMap: 3D SASA buriedness, ligand moieties, and ΔE attribution."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ribomap.models import (
    AnalysisResult,
    InteractionType,
    NucleotideMoiety,
)

# Standard van der Waals radii (Å) for Shrake–Rupley SASA
VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
    "F": 1.47,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "MG": 1.73,
    "K": 2.75,
    "NA": 2.27,
    "PT": 1.75,
}


@dataclass
class LigandMoiety:
    """Chemically coherent substructure/fragment of the bound ligand (e.g., HMP Ring, Pyrophosphate)."""

    name: str
    atom_indices: list[int]
    kind: str  # "aromatic" | "phosphate" | "cationic" | "sugar" | "linker"
    mean_buriedness: float = 0.0  # 0.0 = fully solvent-exposed, 1.0 = completely buried
    delta_e: float = 0.0


@dataclass
class EnergyDecomposition:
    """Per-atom and per-nucleotide empirical binding energy attribution (kcal/mol)."""

    atom_energies: np.ndarray  # shape (N_lig_atoms,), negative = stabilizing, positive = penalty
    group_bars: list[tuple[str, float, str]]  # (label, kcal/mol, category)
    moiety_energies: dict[str, float]
    total_delta_e: float


@dataclass
class BiophysicalProfile:
    """Computed biophysical attributes for Contour, Pharmacophore, Chord, and Energy diagrams."""

    atom_buriedness: np.ndarray  # shape (N_lig_atoms,) in [0, 1]
    moieties: list[LigandMoiety]
    energy: EnergyDecomposition
    hbd_atoms: list[tuple[int, list[str]]] = field(default_factory=list)  # (lig_idx, [nt_labels])
    hba_atoms: list[tuple[int, list[str]]] = field(default_factory=list)  # (lig_idx, [nt_labels])
    cationic_atoms: list[int] = field(default_factory=list)
    anionic_atoms: list[int] = field(default_factory=list)


def _fibonacci_sphere(n_points: int = 92) -> np.ndarray:
    """Deterministic unit-sphere Fibonacci lattice for fast Shrake–Rupley SASA."""
    indices = np.arange(n_points, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_points)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * indices
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def compute_ligand_buriedness(result: AnalysisResult, probe_radius: float = 1.4) -> np.ndarray:
    """Compute per-atom buried surface fraction (0=exposed, 1=buried) via 3D Shrake–Rupley."""
    lig = result.ligand
    n_lig = len(lig.atoms)
    if n_lig == 0:
        return np.array([], dtype=float)

    sphere = _fibonacci_sphere(92)

    # Receptor atoms = all nucleic acid atoms + coordinated metals (waters excluded so clefts stay exposed!)
    rec_coords_list = [a.coords for nt in result.nucleotides.values() for a in nt.atoms.values()]
    rec_radii_list = [VDW_RADII.get(a.element, 1.70) + probe_radius for nt in result.nucleotides.values() for a in nt.atoms.values()]
    for m in result.metals:
        rec_coords_list.append(m.atom.coords)
        rec_radii_list.append(VDW_RADII.get(m.element, 1.80) + probe_radius)

    if not rec_coords_list:
        return np.zeros(n_lig, dtype=float)

    rec_coords = np.array(rec_coords_list, dtype=float)
    rec_r2 = np.array(rec_radii_list, dtype=float) ** 2

    lig_coords = np.array([a.coords for a in lig.atoms], dtype=float)
    lig_radii = np.array([VDW_RADII.get(a.element, 1.70) + probe_radius for a in lig.atoms], dtype=float)

    buried = np.zeros(n_lig, dtype=float)
    for i in range(n_lig):
        r_i = lig_radii[i]
        pts = lig_coords[i][None, :] + r_i * sphere  # (92, 3)

        # Free-ligand self-occlusion (excluding atom i itself)
        if n_lig > 1:
            other_lig = np.delete(lig_coords, i, axis=0)
            other_r2 = np.delete(lig_radii, i) ** 2
            d2_self = np.sum((pts[:, None, :] - other_lig[None, :, :]) ** 2, axis=2)
            free_exposed = ~np.any(d2_self < other_r2[None, :], axis=1)
        else:
            free_exposed = np.ones(len(sphere), dtype=bool)

        n_free = int(free_exposed.sum())
        if n_free == 0:
            buried[i] = 0.5
            continue

        # Pre-filter nearby receptor atoms within (r_i + max_rec_r)
        d_rec = np.linalg.norm(rec_coords - lig_coords[i], axis=1)
        near = np.where(d_rec < (r_i + 4.4))[0]
        if len(near) == 0:
            buried[i] = 0.0
            continue

        pts_free = pts[free_exposed]
        d2_rec = np.sum((pts_free[:, None, :] - rec_coords[near][None, :, :]) ** 2, axis=2)
        occluded = np.any(d2_rec < rec_r2[near][None, :], axis=1)
        buried[i] = float(occluded.sum()) / float(n_free)

    return np.clip(buried, 0.0, 1.0)


def partition_ligand_moieties(
    result: AnalysisResult,
    atom_buriedness: np.ndarray,
) -> list[LigandMoiety]:
    """Partition ligand heavy atoms into chemically meaningful moieties for Chord/Contour/Energy views."""
    lig = result.ligand
    n = len(lig.atoms)
    if n == 0:
        return []

    adj: dict[int, set[int]] = defaultdict(set)
    for i, j, _ in lig.bonds:
        adj[i].add(j)
        adj[j].add(i)

    assigned: dict[int, int] = {}
    moieties: list[LigandMoiety] = []

    # 1. Phosphate / Pyrophosphate cluster (all P + bonded O atoms)
    p_idxs = [i for i, a in enumerate(lig.atoms) if a.element == "P"]
    if p_idxs:
        p_group: set[int] = set(p_idxs)
        for p_i in p_idxs:
            for nb in adj[p_i]:
                if lig.atoms[nb].element == "O":
                    p_group.add(nb)
        label = "Pyrophosphate" if len(p_idxs) >= 2 else "Phosphate"
        m_idx = len(moieties)
        moieties.append(LigandMoiety(name=label, atom_indices=sorted(p_group), kind="phosphate"))
        for idx in p_group:
            assigned[idx] = m_idx

    # 2. Fused aromatic ring systems (each connected component of rings sharing atoms)
    ring_visited: set[int] = set()
    for r_i, ring in enumerate(lig.rings):
        if r_i in ring_visited:
            continue
        comp_rings = [r_i]
        ring_visited.add(r_i)
        queue = [r_i]
        while queue:
            cur = queue.pop()
            s_cur = set(lig.rings[cur].atom_indices)
            for r_j, ring_j in enumerate(lig.rings):
                if r_j not in ring_visited and (s_cur & set(ring_j.atom_indices)):
                    ring_visited.add(r_j)
                    comp_rings.append(r_j)
                    queue.append(r_j)

        atom_set: set[int] = set()
        for r_k in comp_rings:
            atom_set.update(lig.rings[r_k].atom_indices)
        # Include immediate degree-1 exocyclic substituents (e.g. -NH2, -CH3, =O, -OH)
        exo: set[int] = set()
        for idx in list(atom_set):
            for nb in adj[idx]:
                if nb not in assigned and nb not in atom_set and len(adj[nb]) == 1:
                    exo.add(nb)
        atom_set.update(exo)
        atom_set = {x for x in atom_set if x not in assigned}
        if not atom_set:
            continue

        # Meaningful chemical name
        r_labels = [lig.rings[k].label for k in comp_rings]
        if len(comp_rings) >= 3:
            if lig.resname.upper() == "BRA":
                name = "Acridine Core"
            elif lig.resname.upper() in ("DM2", "DM1"):
                name = "Anthraquinone"
            else:
                name = "Polycyclic Core"
        elif "HMP" in r_labels:
            name = "HMP Ring"
        elif "Thiazolium" in r_labels:
            name = "Thiazolium"
        elif "Benzimidazole" in r_labels:
            b_cnt = sum(1 for m in moieties if m.name.startswith("Benzimid"))
            name = f"Benzimid-{b_cnt + 1}"
        elif any(lig.atoms[x].element == "O" for x in exo) and len(comp_rings) == 1:
            name = "Phenol Ring"
        else:
            name = r_labels[0]

        m_idx = len(moieties)
        moieties.append(LigandMoiety(name=name, atom_indices=sorted(atom_set), kind="aromatic"))
        for idx in atom_set:
            assigned[idx] = m_idx

    # 3. Remaining non-aromatic connected fragments (e.g., daunosamine sugar, piperazine, sidechains, linkers)
    rem = [i for i in range(n) if i not in assigned]
    seen_rem: set[int] = set()
    for start in rem:
        if start in seen_rem:
            continue
        comp: list[int] = []
        stack = [start]
        seen_rem.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in assigned and nb not in seen_rem:
                    seen_rem.add(nb)
                    stack.append(nb)

        elems = [lig.atoms[x].element for x in comp]
        if len(comp) <= 2:
            # Absorb tiny 1-2 atom bridge into the closest neighboring moiety
            nbr_moieties = [assigned[nb] for x in comp for nb in adj[x] if nb in assigned]
            if nbr_moieties:
                target = nbr_moieties[0]
                moieties[target].atom_indices = sorted(set(moieties[target].atom_indices) | set(comp))
                for x in comp:
                    assigned[x] = target
                continue

        # Check if fragment actually contains an O-heterocycle pyranose/furanose sugar ring
        has_o_ring = any(
            lig.atoms[x].element == "O" and len(adj[x]) == 2 and all(lig.atoms[nb].element == "C" for nb in adj[x])
            for x in comp
        ) and elems.count("O") >= 3
        if has_o_ring and "N" in elems:
            name, kind = "Amino Sugar", "sugar"
        elif has_o_ring:
            name, kind = "Sugar Ring", "sugar"
        elif elems.count("N") >= 2 and len(comp) >= 5 and "O" not in elems:
            name, kind = "Piperazine", "cationic"
        elif "N" in elems:
            s_cnt = sum(1 for m in moieties if m.kind == "cationic")
            name, kind = (f"Groove Arm {s_cnt + 1}", "cationic")
        else:
            name, kind = "Linker / Tail", "linker"

        m_idx = len(moieties)
        moieties.append(LigandMoiety(name=name, atom_indices=sorted(comp), kind=kind))
        for idx in comp:
            assigned[idx] = m_idx

    for m in moieties:
        if m.atom_indices:
            m.mean_buriedness = float(np.mean(atom_buriedness[m.atom_indices]))

    return moieties


def compute_energy_attribution(
    result: AnalysisResult,
    atom_buriedness: np.ndarray,
    moieties: list[LigandMoiety],
) -> EnergyDecomposition:
    """Compute transparent empirical per-atom & per-residue ΔE (kcal/mol) attribution."""
    lig = result.ligand
    n = len(lig.atoms)
    atom_e = np.zeros(n, dtype=float)
    res_e: dict[str, float] = defaultdict(float)
    res_cat: dict[str, str] = {}

    # Track which polar ligand atoms make stabilizing polar/metal contacts
    satisfied_polar: set[int] = set()

    # 1. Direct metal-ligand chelation (strongest enthalpic driver in riboswitches!)
    for metal in result.metals:
        if not metal.inner_ligand_atoms:
            continue
        m_tot = 0.0
        # Calibrated empirical scoring weights (realistic -7 to -15 kcal/mol range)
        for lig_an, dist in metal.inner_ligand_atoms:
            idx = lig.atom_name_to_idx.get(lig_an)
            if idx is None:
                continue
            base_w = -1.65 if metal.element in ("MG", "MN", "ZN", "CO", "CA", "PT") else -0.85
            e_val = base_w * max(0.55, 1.0 - max(0.0, dist - 2.05) * 0.25)
            atom_e[idx] += e_val
            m_tot += e_val
            satisfied_polar.add(idx)
        m_tot += -0.35 * len(metal.inner_na_atoms)
        res_e[f"{metal.charge_label} {metal.atom.resseq} (chelation)"] += m_tot
        res_cat[f"{metal.charge_label} {metal.atom.resseq} (chelation)"] = "metal"

    # 2. All pairwise ligand-nucleotide interactions
    for ix in result.interactions:
        nt = result.nucleotides.get(ix.nt_uid)
        nt_lbl = nt.display_label if nt else ix.nt_uid
        idx = ix.ligand_atom_idx

        if ix.interaction_type == InteractionType.HYDROGEN_BOND:
            e_val = -1.15 * max(0.45, 1.0 - max(0.0, ix.distance - 2.65) * 0.45)
            if ix.moiety == NucleotideMoiety.SUGAR_2OH:
                tag = f"{nt_lbl} (2'-OH H-bond)"
                cat = "sugar"
            else:
                tag = f"{nt_lbl} (H-bond)"
                cat = "hbond"
            atom_e[idx] += e_val
            res_e[tag] += e_val
            res_cat.setdefault(tag, cat)
            satisfied_polar.add(idx)

        elif ix.interaction_type == InteractionType.PI_STACKING:
            ang_f = max(0.45, math.cos(math.radians(ix.stacking_angle or 10.0)))
            e_val = -1.75 * ang_f * max(0.50, 1.0 - abs(ix.distance - 3.4) * 0.25)
            if ix.ligand_ring_idx is not None and ix.ligand_ring_idx < len(lig.rings):
                r_atoms = lig.rings[ix.ligand_ring_idx].atom_indices
                for r_a in r_atoms:
                    atom_e[r_a] += e_val / max(len(r_atoms), 1)
            else:
                atom_e[idx] += e_val
            face_s = "top" if ix.stacking_face.value == "above" else "bot"
            tag = f"{nt_lbl} (π-stack {face_s})"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "stack")

        elif ix.interaction_type == InteractionType.WATER_BRIDGE:
            e_val = -0.45
            atom_e[idx] += e_val
            tag = f"{nt_lbl} (H₂O bridge)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "water")
            satisfied_polar.add(idx)

        elif ix.interaction_type == InteractionType.METAL_OUTER:
            e_val = -0.30
            tag = f"{nt_lbl} (Mg outer)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "metal")

        elif ix.interaction_type == InteractionType.COVALENT_METAL:
            e_val = -3.20
            atom_e[idx] += e_val
            tag = f"{nt_lbl} (Pt covalent)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "metal")
            satisfied_polar.add(idx)

        elif ix.interaction_type == InteractionType.ELECTROSTATIC:
            e_val = -0.75 * max(0.4, 1.0 - max(0.0, ix.distance - 3.2) * 0.35)
            atom_e[idx] += e_val
            tag = f"{nt_lbl} (PO₄⁻ salt)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "electrostatic")
            satisfied_polar.add(idx)

        elif ix.interaction_type in (InteractionType.C5_METHYL, InteractionType.HYDROPHOBIC):
            e_val = -0.45
            atom_e[idx] += e_val
            tag = f"{nt_lbl} (C5-Me vdW)" if ix.interaction_type == InteractionType.C5_METHYL else f"{nt_lbl} (vdW)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "hydrophobic")

        elif ix.interaction_type == InteractionType.CH_O_CONTACT:
            e_val = -0.35
            atom_e[idx] += e_val
            tag = f"{nt_lbl} (groove C–H···O)"
            res_e[tag] += e_val
            res_cat.setdefault(tag, "cho")

    # 3. Buried unsatisfied polar/charged desolvation penalty (+ΔE!)
    desolv_total = 0.0
    for idx, atom in enumerate(lig.atoms):
        if atom.element in ("N", "O", "S") and idx not in satisfied_polar:
            bur = float(atom_buriedness[idx])
            if bur > 0.45 or lig.formal_charges.get(idx, 0) != 0:
                pen = 0.55 * max(bur, 0.5) + (0.45 if lig.formal_charges.get(idx, 0) > 0 else 0.0)
                atom_e[idx] += pen
                desolv_total += pen
    if desolv_total >= 0.35:
        res_e["Desolvation / buried polar"] = round(desolv_total, 2)
        res_cat["Desolvation / buried polar"] = "penalty"

    # Compute per-moiety totals
    moiety_e: dict[str, float] = {}
    for m in moieties:
        m.delta_e = float(np.sum(atom_e[m.atom_indices])) if m.atom_indices else 0.0
        moiety_e[m.name] = m.delta_e

    # Top ranked bars (strongest stabilizing first, plus positive penalty bar at bottom)
    stabilizing = [(k, v, res_cat.get(k, "hbond")) for k, v in res_e.items() if v < -0.25]
    stabilizing.sort(key=lambda x: x[1])
    penalties = [(k, v, "penalty") for k, v in res_e.items() if v > 0.25]
    bars = stabilizing[:6] + penalties[:1]
    total_de = float(np.sum(atom_e))

    return EnergyDecomposition(
        atom_energies=atom_e,
        group_bars=bars,
        moiety_energies=moiety_e,
        total_delta_e=total_de,
    )


def compute_biophysical_profile(result: AnalysisResult) -> BiophysicalProfile:
    """Compute SASA buriedness, moieties, pharmacophore features, and ΔE energy decomposition."""
    buried = compute_ligand_buriedness(result)
    moieties = partition_ligand_moieties(result, buried)
    energy = compute_energy_attribution(result, buried, moieties)

    # Identify ligand H-bond donors vs acceptors from detected H-bonds
    lig = result.ligand
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for i, j, order in lig.bonds:
        adj[i].append((j, order))
        adj[j].append((i, order))

    from ribomap.chemistry import NA_DONOR_ATOMS

    hbd_map: dict[int, list[str]] = defaultdict(list)
    hba_map: dict[int, list[str]] = defaultdict(list)
    for ix in result.interactions:
        if ix.interaction_type != InteractionType.HYDROGEN_BOND:
            continue
        idx = ix.ligand_atom_idx
        atom = lig.atoms[idx]
        nt = result.nucleotides.get(ix.nt_uid)
        lbl = f"{nt.display_label} ({ix.nt_atom})" if nt else ix.nt_uid
        nbs = adj[idx]

        # Tautomer-proof HBD vs HBA classification: if the nucleic acid atom is a pure acceptor
        # (e.g. O2, N3, O4', O6, N7, OP1/OP2), the ligand atom MUST be donating the hydrogen!
        na_can_donate = nt is not None and ix.nt_atom in NA_DONOR_ATOMS.get(nt.base_code, set())
        is_donor = False
        if not na_can_donate:
            is_donor = True
        elif atom.element == "N" and (len(nbs) == 1 or (len(nbs) == 2 and all(o < 1.8 for _, o in nbs))):
            is_donor = True
        elif atom.element == "O" and len(nbs) == 1 and lig.formal_charges.get(idx, 0) == 0:
            if nbs[0][1] == 1.0 and lig.atoms[nbs[0][0]].element != "P":
                is_donor = True

        if is_donor:
            hbd_map[idx].append(lbl)
        else:
            hba_map[idx].append(lbl)

    cationic = [
        idx
        for idx, a in enumerate(lig.atoms)
        if lig.formal_charges.get(idx, 0) > 0
        or (a.element == "N" and len(adj[idx]) == 1 and not any(idx in r.atom_indices for r in lig.rings) and lig.atoms[adj[idx][0][0]].element == "C")
    ]
    anionic = [
        idx
        for idx, a in enumerate(lig.atoms)
        if lig.formal_charges.get(idx, 0) < 0 or a.element == "P"
    ]

    return BiophysicalProfile(
        atom_buriedness=buried,
        moieties=moieties,
        energy=energy,
        hbd_atoms=sorted(hbd_map.items()),
        hba_atoms=sorted(hba_map.items()),
        cationic_atoms=cationic,
        anionic_atoms=anionic,
    )
