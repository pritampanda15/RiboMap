"""Nucleic acid chemistry: Leontis–Westhof edges, moieties, rings, and 2D ligand layout."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ribomap.models import Atom, Ligand, LWEdge, Nucleotide, NucleotideMoiety, Ring
from ribomap.parser import DNA_RESNAMES, MODIFIED_NUCLEOTIDES, RNA_RESNAMES

# Exact base-ring heavy atoms for purines and pyrimidines
PURINE_RING_ATOMS = ("N9", "C8", "N7", "C5", "C4", "N3", "C2", "N1", "C6")
PURINE_SIX_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")
PURINE_FIVE_ATOMS = ("N9", "C8", "N7", "C5", "C4")
PYRIMIDINE_RING_ATOMS = ("N1", "C2", "N3", "C4", "C5", "C6")

PHOSPHATE_ATOMS = {"P", "OP1", "OP2", "O1P", "O2P", "OP3", "O3P", "O5'", "O3'", "O5*", "O3*", "S1P", "SP1", "S2P"}
SUGAR_RING_ATOMS = {"C1'", "C2'", "C3'", "C4'", "C5'", "O4'", "C1*", "C2*", "C3*", "C4*", "C5*", "O4*"}
SUGAR_2OH_ATOMS = {"O2'", "O2*", "CM2", "F2'"}

# Polar heavy atoms on nucleobases that can participate in H-bonds
NA_DONOR_ATOMS: dict[str, set[str]] = {
    "A": {"N6", "O2'", "O3'", "O5'"},
    "G": {"N1", "N2", "O2'", "O3'", "O5'"},
    "C": {"N4", "O2'", "O3'", "O5'"},
    "U": {"N3", "O2'", "O3'", "O5'"},
    "T": {"N3", "O2'", "O3'", "O5'"},
}

NA_ACCEPTOR_ATOMS: dict[str, set[str]] = {
    "A": {"N1", "N3", "N7", "O2'", "O4'", "O3'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "G": {"N3", "N7", "O6", "O2'", "O4'", "O3'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "C": {"N3", "O2", "O2'", "O4'", "O3'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "U": {"O2", "O4", "O2'", "O4'", "O3'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "T": {"O2", "O4", "O2'", "O4'", "O3'", "O5'", "OP1", "OP2", "O1P", "O2P"},
}

# Covalent radii (Å) for heavy-atom bond perception
COVALENT_RADII: dict[str, float] = {
    "C": 0.77, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07,
    "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84,
    "SI": 1.11, "SE": 1.20, "PT": 1.36, "RU": 1.46,
}

# Curated CCD SMILES templates for crisp Kekulé/charge rendering on iconic nucleic acid ligands
# (Automatically matched by atom-graph isomorphism; arbitrary unknown ligands use 3D bond perception)
CURATED_LIGAND_SMILES: dict[str, str] = {
    # Thiamine pyrophosphate (2GDI)
    "TPP": "Cc1ncc(C[n+]2csc(CCOP(=O)([O-])OP(=O)([O-])[O-])c2C)c(N)n1",
    # BRACO-19 (3CE5)
    "BRA": "CN(C)c1ccc(Nc2c3ccc(NC(=O)CCN4CCCC4)cc3nc3cc(NC(=O)CCN4CCCC4)ccc23)cc1",
    # Doxorubicin / Adriamycin (1D12)
    "DM2": "COc1cccc2C(=O)c3c(O)c4c(c(O)c3C(=O)c12)C[C@@](O)(C(=O)CO)C[C@@H]4O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1",
    # Daunomycin (1D11)
    "DM1": "COc1cccc2C(=O)c3c(O)c4c(c(O)c3C(=O)c12)C[C@@](O)(C(=O)C)C[C@@H]4O[C@H]1C[C@H](N)[C@H](O)[C@H](C)O1",
    # Hoechst 33258 (264D)
    "HT": "CN1CCN(c2ccc3[nH]c(-c4ccc5[nH]c(-c6ccc(O)cc6)nc5c4)nc3c2)CC1",
    "HT1": "CN1CCN(c2ccc3[nH]c(-c4ccc5[nH]c(-c6ccc(O)cc6)nc5c4)nc3c2)CC1",
    # Guanine (4FE5)
    "GUN": "Nc1nc2[nH]cnc2c(=O)[nH]1",
    # Adenine
    "ADE": "Nc1ncnc2[nH]cnc12",
    # FMN
    "FMN": "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)([O-])[O-])c2cc1C",
    # S-Adenosylmethionine
    "SAM": "C[S@@+](CC[C@H](N)C(=O)[O-])C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O",
    # PreQ1
    "PRF": "NCc1c[nH]c2nc(N)[nH]c(=O)c12",
}


def classify_nucleotide_identity(
    resname: str,
    atom_names: set[str],
    modres_parent: str | None = None,
) -> tuple[str, bool, bool, str] | None:
    """Return (base_code, is_rna, is_modified, modification_tag) or None if not a nucleotide."""
    rn = resname.upper()
    has_o2 = ("O2'" in atom_names) or ("O2*" in atom_names)
    has_sugar = any(a in atom_names for a in ("C1'", "C4'", "C1*", "C4*", "P"))
    has_base_n = any(a in atom_names for a in ("N1", "N3", "N9"))

    if rn in RNA_RESNAMES:
        base = rn[-1] if rn in ("RA", "RG", "RC", "RU") else rn[0]
        if base == "I":
            base = "G"
        return base, True, False, ""

    if rn in DNA_RESNAMES:
        base = rn[-1] if rn.startswith("D") else rn[0]
        if base == "I":
            base = "G"
        return base, False, False, ""

    if rn in MODIFIED_NUCLEOTIDES:
        base, default_rna, tag = MODIFIED_NUCLEOTIDES[rn]
        # Detect phosphorothioate
        if "S1P" in atom_names or "SP1" in atom_names:
            tag = f"{tag}+PS" if tag else "PS"
        return base, (has_o2 or default_rna), True, tag

    if modres_parent:
        p = modres_parent.upper()
        if p in RNA_RESNAMES or p in DNA_RESNAMES:
            is_rna = has_o2 or (p in RNA_RESNAMES)
            base = p[-1] if len(p) == 2 and p[0] in ("R", "D") else p[0]
            tag = rn
            if "CM2" in atom_names or "O2'" in atom_names and "C2M" in atom_names:
                tag = "2'-OMe"
            elif "F2'" in atom_names:
                tag = "2'-F"
            elif "S1P" in atom_names or "SP1" in atom_names:
                tag = "PS"
            return base, is_rna, True, tag

    # Heuristic fallback for unrecognized chemically modified nucleotides on polymer chains
    if has_sugar and has_base_n and "N9" in atom_names and "C8" in atom_names:
        base = "G" if "O6" in atom_names else "A"
        tag = "2'-F" if "F2'" in atom_names else ("PS" if "S1P" in atom_names else rn)
        return base, has_o2, True, tag
    if has_sugar and has_base_n and "N1" in atom_names and "C2" in atom_names and "N3" in atom_names:
        base = "C" if "N4" in atom_names else ("T" if ("C7" in atom_names or "C5M" in atom_names) else "U")
        tag = "2'-F" if "F2'" in atom_names else ("PS" if "S1P" in atom_names else rn)
        return base, has_o2, True, tag

    return None


def compute_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute centroid, unit normal, and planarity RMSD via SVD."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    norm = np.linalg.norm(normal)
    if norm > 1e-8:
        normal = normal / norm
    rmsd = float(np.sqrt(np.mean((centered @ normal) ** 2)))
    return centroid, normal, rmsd


def populate_nucleotide_geometry(nt: Nucleotide) -> None:
    """Compute nucleobase ring centroid, normal, sugar centroid, and phosphate position."""
    ring_names = PURINE_RING_ATOMS if nt.is_purine else PYRIMIDINE_RING_ATOMS
    ring_atoms = [nt.atoms[a] for a in ring_names if a in nt.atoms]
    if len(ring_atoms) >= 5:
        pts = np.array([a.coords for a in ring_atoms], dtype=float)
        centroid, normal, _ = compute_plane(pts)
        # Orient normal consistently by right-hand rule around glycosidic base plane
        # (C1' -> N9/N1 x N9/N1 -> C4/C2)
        anchor_n = nt.atoms.get("N9" if nt.is_purine else "N1")
        ref_a = nt.atoms.get("C4" if nt.is_purine else "C2")
        ref_b = nt.atoms.get("C8" if nt.is_purine else "C6")
        if anchor_n and ref_a and ref_b:
            v1 = ref_a.coords - anchor_n.coords
            v2 = ref_b.coords - anchor_n.coords
            cross = np.cross(v1, v2)
            if np.dot(cross, normal) < 0:
                normal = -normal
        nt.base_centroid = centroid
        nt.base_normal = normal
        nt.ring_atoms = ring_atoms

    sugar_pts = [nt.atoms[a].coords for a in SUGAR_RING_ATOMS if a in nt.atoms]
    if sugar_pts:
        nt.sugar_centroid = np.mean(sugar_pts, axis=0)

    if "P" in nt.atoms:
        nt.phosphate_coord = nt.atoms["P"].coords
    elif "OP1" in nt.atoms:
        nt.phosphate_coord = nt.atoms["OP1"].coords
    elif "O5'" in nt.atoms:
        nt.phosphate_coord = nt.atoms["O5'"].coords


def classify_moiety(nt: Nucleotide, atom_name: str) -> NucleotideMoiety:
    """Determine which part of the 3-part nucleotide tile owns `atom_name`."""
    an = atom_name.upper().replace("*", "'")
    if an in PHOSPHATE_ATOMS:
        return NucleotideMoiety.PHOSPHATE
    if an in ("O2'", "F2'", "CM2") and nt.has_o2_prime:
        return NucleotideMoiety.SUGAR_2OH
    if an in SUGAR_RING_ATOMS or an == "O2'":
        return NucleotideMoiety.SUGAR_RING
    if nt.base_code == "T" and an in ("C7", "C5M"):
        return NucleotideMoiety.C5_METHYL
    return NucleotideMoiety.BASE


def classify_lw_edge(
    nt: Nucleotide,
    atom_name: str,
    partner_coords: np.ndarray | None = None,
) -> LWEdge:
    """Classify the exact Leontis–Westhof edge (W, H, S, or P) for a nucleotide heavy atom.

    Uses exact heavy-atom edge membership on A/G/C/U/T, with 3D geometric tie-breaking
    for atoms situated on a boundary between two edges (e.g., G O6 between W/H,
    G N2 between W/S, C/U/T O2 between W/S, A N6 between W/H).
    """
    an = atom_name.upper().replace("*", "'")

    # 1. Backbone phosphate
    if an in PHOSPHATE_ATOMS:
        return LWEdge.PHOSPHATE

    # 2. Ribose / deoxyribose sugar (including RNA 2'-OH)
    if an in SUGAR_RING_ATOMS or an in SUGAR_2OH_ATOMS:
        return LWEdge.SUGAR

    base = nt.base_code

    # 3. Unambiguous pure-edge base atoms
    if base == "A":
        if an in ("N1",):
            return LWEdge.WATSON_CRICK
        if an in ("N7", "C8", "C5"):
            return LWEdge.HOOGSTEEN
        if an in ("N3", "N9", "C4"):
            return LWEdge.SUGAR
    elif base == "G":
        if an in ("N1",):
            return LWEdge.WATSON_CRICK
        if an in ("N7", "C8", "C5"):
            return LWEdge.HOOGSTEEN
        if an in ("N3", "N9", "C4"):
            return LWEdge.SUGAR
    elif base == "C":
        if an in ("N3",):
            return LWEdge.WATSON_CRICK
        if an in ("C5", "C6"):
            return LWEdge.HOOGSTEEN
        if an in ("N1",):
            return LWEdge.SUGAR
    elif base in ("U", "T"):
        if an in ("N3",):
            return LWEdge.WATSON_CRICK
        if an in ("C5", "C6", "C7", "C5M"):
            return LWEdge.HOOGSTEEN
        if an in ("N1",):
            return LWEdge.SUGAR

    # 4. Shared corner atoms resolved geometrically via vector projection when partner is known
    if partner_coords is not None and an in nt.atoms:
        at_pos = nt.atoms[an].coords
        vec = partner_coords - at_pos
        norm = np.linalg.norm(vec)
        if norm > 1e-5:
            vec = vec / norm
            # Compare alignment with neighboring edge atoms
            def _dir_to(other_name: str) -> np.ndarray | None:
                if other_name in nt.atoms:
                    d = nt.atoms[other_name].coords - at_pos
                    dn = np.linalg.norm(d)
                    return d / dn if dn > 1e-5 else None
                return None

            if base == "G" and an == "O6":
                d_h = _dir_to("N7")
                d_w = _dir_to("N1")
                if d_h is not None and d_w is not None:
                    return LWEdge.HOOGSTEEN if float(np.dot(vec, d_h)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base == "G" and an == "N2":
                d_s = _dir_to("N3")
                d_w = _dir_to("N1")
                if d_s is not None and d_w is not None:
                    return LWEdge.SUGAR if float(np.dot(vec, d_s)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base == "A" and an == "N6":
                d_h = _dir_to("N7")
                d_w = _dir_to("N1")
                if d_h is not None and d_w is not None:
                    return LWEdge.HOOGSTEEN if float(np.dot(vec, d_h)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base == "A" and an == "C2":
                d_s = _dir_to("N3")
                d_w = _dir_to("N1")
                if d_s is not None and d_w is not None:
                    return LWEdge.SUGAR if float(np.dot(vec, d_s)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base in ("C", "U", "T") and an == "O2":
                d_s = _dir_to("C1'")
                d_w = _dir_to("N3")
                if d_s is not None and d_w is not None:
                    return LWEdge.SUGAR if float(np.dot(vec, d_s)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base == "C" and an == "N4":
                d_h = _dir_to("C5")
                d_w = _dir_to("N3")
                if d_h is not None and d_w is not None:
                    return LWEdge.HOOGSTEEN if float(np.dot(vec, d_h)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK
            if base in ("U", "T") and an == "O4":
                d_h = _dir_to("C5")
                d_w = _dir_to("N3")
                if d_h is not None and d_w is not None:
                    return LWEdge.HOOGSTEEN if float(np.dot(vec, d_h)) > float(np.dot(vec, d_w)) else LWEdge.WATSON_CRICK

    # 5. Default fallback for shared corner atoms
    if an in ("O6", "N6", "N4", "O4", "N2", "O2", "C2", "C6"):
        return LWEdge.WATSON_CRICK
    return LWEdge.UNKNOWN


def _detect_ligand_connectivity(
    atoms: list[Atom],
    conect: dict[int, set[int]],
) -> list[tuple[int, int]]:
    """Build heavy-atom bond pairs using CONECT records augmented by covalent radii."""
    n = len(atoms)
    serial_to_idx = {a.serial: idx for idx, a in enumerate(atoms)}
    edges: set[tuple[int, int]] = set()

    # From CONECT
    for i, atom in enumerate(atoms):
        for nb_serial in conect.get(atom.serial, ()):
            j = serial_to_idx.get(nb_serial)
            if j is not None and j != i:
                edges.add((min(i, j), max(i, j)))

    # From 3D covalent radii (handles mmCIF or missing CONECT cleanly)
    coords = np.array([a.coords for a in atoms], dtype=float)
    for i in range(n):
        ri = COVALENT_RADII.get(atoms[i].element, 0.77)
        for j in range(i + 1, n):
            rj = COVALENT_RADII.get(atoms[j].element, 0.77)
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.65 <= dist <= (ri + rj + 0.42):
                edges.add((i, j))

    # Prune implausible over-coordinated contacts (e.g. tight ring diagonals)
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for i, j in edges:
        d = float(np.linalg.norm(coords[i] - coords[j]))
        adj[i].append((j, d))
        adj[j].append((i, d))

    max_deg = {"O": 2, "F": 1, "CL": 1, "BR": 1, "I": 1, "N": 4, "C": 4, "P": 4, "S": 4}
    pruned = set(edges)
    for i, nbrs in adj.items():
        lim = max_deg.get(atoms[i].element, 6)
        if len(nbrs) > lim:
            nbrs_sorted = sorted(nbrs, key=lambda x: x[1])
            for j, _ in nbrs_sorted[lim:]:
                pruned.discard((min(i, j), max(i, j)))

    return sorted(pruned)


def _find_small_rings_python(n_atoms: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Pure-Python 5- and 6-membered elementary ring finder (used if RDKit unavailable)."""
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    found: dict[frozenset[int], list[int]] = {}
    for start in range(n_atoms):
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            cur, path = stack.pop()
            if len(path) >= 6:
                continue
            for nxt in adj[cur]:
                if nxt == start and len(path) in (5, 6):
                    key = frozenset(path)
                    if key not in found:
                        found[key] = list(path)
                elif nxt > start and nxt not in path:
                    stack.append((nxt, path + [nxt]))
    return list(found.values())


def _perceive_bond_orders_3d(
    atoms: list[Atom],
    edges: list[tuple[int, int]],
    rings: list[list[int]],
) -> tuple[list[tuple[int, int, float]], dict[int, int], set[int]]:
    """Perceive chemically accurate bond orders & formal charges purely from 3D geometry."""
    coords = np.array([a.coords for a in atoms], dtype=float)
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)

    bond_order: dict[tuple[int, int], float] = {e: 1.0 for e in edges}
    formal_charges: dict[int, int] = {}
    aromatic_rings: set[int] = set()

    # 1. Identify planar aromatic 5/6-membered rings
    for r_idx, ring in enumerate(rings):
        if len(ring) not in (5, 6):
            continue
        pts = coords[ring]
        _, _, rmsd = compute_plane(pts)
        # Check bond lengths & ensure no clearly sp3 carbon with 4 heavy neighbors
        ring_lens = []
        has_sp3 = False
        for k in range(len(ring)):
            u = ring[k]
            v = ring[(k + 1) % len(ring)]
            ring_lens.append(float(np.linalg.norm(coords[u] - coords[v])))
            if atoms[u].element == "C" and len(adj[u]) >= 4:
                has_sp3 = True
            # Check exocyclic tetrahedrality on degree-3 ring carbons
            if atoms[u].element == "C" and len(adj[u]) == 3:
                nbs = adj[u]
                angles = []
                for a_i in range(3):
                    for b_i in range(a_i + 1, 3):
                        va = coords[nbs[a_i]] - coords[u]
                        vb = coords[nbs[b_i]] - coords[u]
                        cos_t = np.clip(
                            np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8),
                            -1.0,
                            1.0,
                        )
                        angles.append(math.degrees(math.acos(cos_t)))
                if sum(angles) < 342.0:  # non-planar sp3 pyramid
                    has_sp3 = True
        mean_len = float(np.mean(ring_lens))
        if rmsd < 0.085 and mean_len < 1.47 and not has_sp3:
            aromatic_rings.add(r_idx)
            for k in range(len(ring)):
                u, v = ring[k], ring[(k + 1) % len(ring)]
                bond_order[(min(u, v), max(u, v))] = 1.5

    # 2. Exocyclic multiple bonds (carbonyls, phosphates, imines, alkenes, nitriles)
    for i, j in edges:
        if bond_order[(i, j)] != 1.0:
            continue
        ei, ej = atoms[i].element, atoms[j].element
        d = float(np.linalg.norm(coords[i] - coords[j]))
        pair = {ei, ej}
        if pair == {"C", "O"}:
            c_idx, o_idx = (i, j) if ei == "C" else (j, i)
            if len(adj[o_idx]) == 1 and len(adj[c_idx]) <= 3 and d < 1.29:
                bond_order[(i, j)] = 2.0
        elif pair == {"C", "N"}:
            c_idx, n_idx = (i, j) if ei == "C" else (j, i)
            if len(adj[n_idx]) == 1 and d < 1.20:
                bond_order[(i, j)] = 3.0
            elif len(adj[n_idx]) <= 2 and len(adj[c_idx]) <= 3 and d < 1.32:
                bond_order[(i, j)] = 2.0
        elif pair == {"C", "C"}:
            if len(adj[i]) <= 3 and len(adj[j]) <= 3 and d < 1.37:
                bond_order[(i, j)] = 2.0
        elif pair == {"S", "O"}:
            o_idx = j if ej == "O" else i
            if len(adj[o_idx]) == 1 and d < 1.52:
                bond_order[(i, j)] = 2.0

    # 3. Phosphates (PO4): one P=O double bond per phosphorus, remaining terminal O as O-
    for i, atom in enumerate(atoms):
        if atom.element == "P":
            term_o = [
                (j, float(np.linalg.norm(coords[i] - coords[j])))
                for j in adj[i]
                if atoms[j].element == "O" and len(adj[j]) == 1
            ]
            if term_o:
                term_o.sort(key=lambda x: x[1])
                po_idx = term_o[0][0]
                bond_order[(min(i, po_idx), max(i, po_idx))] = 2.0
                for neg_o, _ in term_o[1:]:
                    formal_charges[neg_o] = -1

    # 4. Quaternary/aromatic cationic nitrogens (e.g., thiazolium N+ in TPP)
    for i, atom in enumerate(atoms):
        if atom.element == "N":
            if len(adj[i]) == 4:
                formal_charges[i] = 1
            elif len(adj[i]) == 3:
                arom_bonds = sum(
                    1 for nb in adj[i] if bond_order[(min(i, nb), max(i, nb))] == 1.5
                )
                # Aromatic ring N bonded to 2 ring atoms + 1 exocyclic carbon (e.g., TPP N3)
                if arom_bonds == 2:
                    exo = [nb for nb in adj[i] if bond_order[(min(i, nb), max(i, nb))] == 1.0]
                    if exo and atoms[exo[0]].element == "C":
                        # Check if it's in a 5-membered thiazolium ring (contains S)
                        in_s_ring = any(
                            i in rings[r] and any(atoms[x].element == "S" for x in rings[r])
                            for r in aromatic_rings
                        )
                        if in_s_ring:
                            formal_charges[i] = 1

    bonds = [(i, j, bond_order[(i, j)]) for i, j in edges]
    return bonds, formal_charges, aromatic_rings


def _align_2d_to_3d(coords_2d: np.ndarray, coords_3d: np.ndarray) -> np.ndarray:
    """Center and orient 2D RDKit layout so its major axis aligns with the 3D principal plane."""
    c2 = coords_2d - coords_2d.mean(axis=0)
    c3 = coords_3d - coords_3d.mean(axis=0)
    if len(c2) < 3:
        return c2

    # Project 3D onto its top 2 principal components
    _, _, vt3 = np.linalg.svd(c3, full_matrices=False)
    proj3 = c3 @ vt3[:2].T

    # Rotate 2D coordinates horizontally along their longest axis first
    _, _, vt2 = np.linalg.svd(c2, full_matrices=False)
    c2_aligned = c2 @ vt2.T

    # Test 4 sign flips (mirror/180-deg) to maximize 2D<->3D spatial agreement
    best_c2 = c2_aligned
    best_score = -1e18
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            cand = np.column_stack([c2_aligned[:, 0] * sx, c2_aligned[:, 1] * sy])
            # Normalize scales for Procrustes correlation
            s_cand = cand / (np.linalg.norm(cand) + 1e-8)
            s_proj = proj3 / (np.linalg.norm(proj3) + 1e-8)
            # Optimal 2D rotation between s_cand and s_proj
            m = s_cand.T @ s_proj
            u, _, vt = np.linalg.svd(m)
            rot = u @ vt
            score = float(np.sum((s_cand @ rot) * s_proj))
            if score > best_score:
                best_score = score
                best_c2 = cand

    # Ensure landscape horizontal orientation (wider along x than y for clean radial canvas)
    span_x = float(best_c2[:, 0].max() - best_c2[:, 0].min())
    span_y = float(best_c2[:, 1].max() - best_c2[:, 1].min())
    if span_y > span_x * 1.15:
        best_c2 = np.column_stack([best_c2[:, 1], -best_c2[:, 0]])

    return best_c2


def build_ligand_chemistry(
    resname: str,
    chain_id: str,
    resseq: int,
    icode: str,
    atoms: list[Atom],
    conect: dict[int, set[int]],
    smiles_override: str | None = None,
) -> Ligand:
    """Construct a complete Ligand with bonds, aromatic rings, 3D plane, and crisp 2D coords."""
    edges = _detect_ligand_connectivity(atoms, conect)
    coords_3d = np.array([a.coords for a in atoms], dtype=float)
    atom_name_to_idx = {a.name: idx for idx, a in enumerate(atoms)}

    bonds: list[tuple[int, int, float]] = []
    formal_charges: dict[int, int] = {}
    raw_rings: list[list[int]] = []
    coords_2d: np.ndarray | None = None
    used_smiles: str | None = smiles_override

    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")

        try:
            from rdkit.Chem import rdCoordGen

            has_coordgen = True
        except Exception:
            has_coordgen = False

        # Build editable RDKit mol from heavy atoms + connectivity
        rw = Chem.RWMol()
        for atom in atoms:
            el = atom.element.capitalize()
            if el not in (
                "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "Pt", "Ru", "Fe",
            ):
                el = "C"
            rd_a = Chem.Atom(el)
            rd_a.SetNoImplicit(True)
            rw.AddAtom(rd_a)
        for i, j in edges:
            rw.AddBond(i, j, Chem.BondType.SINGLE)

        mol = rw.GetMol()
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
        raw_rings = [list(r) for r in mol.GetRingInfo().AtomRings()]

        # Attempt template bond-order assignment if SMILES available or in curated CCD map
        tpl_smiles = smiles_override or CURATED_LIGAND_SMILES.get(resname.upper())
        template_matched = False
        if tpl_smiles:
            try:
                tpl = Chem.MolFromSmiles(tpl_smiles)
                if tpl is not None and tpl.GetNumAtoms() == mol.GetNumAtoms():
                    # Match skeleton ignoring bond orders
                    mol_copy = Chem.Mol(mol)
                    assigned = AllChem.AssignBondOrdersFromTemplate(tpl, mol_copy)
                    if assigned is not None:
                        mol = assigned
                        template_matched = True
                        used_smiles = tpl_smiles
            except Exception:
                template_matched = False

        if template_matched:
            Chem.Kekulize(mol, clearAromaticFlags=False)
            for b in mol.GetBonds():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                bt = b.GetBondType()
                if bt == Chem.BondType.DOUBLE:
                    order = 2.0
                elif bt == Chem.BondType.TRIPLE:
                    order = 3.0
                elif b.GetIsAromatic():
                    order = 1.5
                else:
                    order = 1.0
                bonds.append((min(i, j), max(i, j), order))
            for idx in range(mol.GetNumAtoms()):
                chg = mol.GetAtomWithIdx(idx).GetFormalCharge()
                if chg != 0:
                    formal_charges[idx] = chg
            aromatic_rings = {
                r_idx
                for r_idx, ring in enumerate(raw_rings)
                if all(mol.GetAtomWithIdx(x).GetIsAromatic() for x in ring)
            }
        else:
            bonds, formal_charges, aromatic_rings = _perceive_bond_orders_3d(
                atoms, edges, raw_rings
            )
            # Apply perceived bond orders back onto RDKit mol so rdCoordGen respects planar rings!
            rw2 = Chem.RWMol()
            for idx, atom in enumerate(atoms):
                el = atom.element.capitalize()
                if el not in (
                    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "Pt", "Ru", "Fe",
                ):
                    el = "C"
                rd_a = Chem.Atom(el)
                if idx in formal_charges:
                    rd_a.SetFormalCharge(formal_charges[idx])
                rw2.AddAtom(rd_a)
            for i, j, order in bonds:
                if order == 2.0:
                    bt = Chem.BondType.DOUBLE
                elif order == 3.0:
                    bt = Chem.BondType.TRIPLE
                elif order == 1.5:
                    bt = Chem.BondType.AROMATIC
                else:
                    bt = Chem.BondType.SINGLE
                rw2.AddBond(i, j, bt)
            mol = rw2.GetMol()
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)

        # Generate ultra-crisp 2D coordinates with Schrödinger CoordGen
        try:
            if has_coordgen:
                params = rdCoordGen.CoordGenParams()
                params.minimizerPrecision = rdCoordGen.CoordGenParams.sketcherBestPrecision
                rdCoordGen.AddCoords(mol, params)
            else:
                AllChem.Compute2DCoords(mol)
        except Exception:
            AllChem.Compute2DCoords(mol)

        conf = mol.GetConformer()
        raw_2d = np.array(
            [[conf.GetAtomPosition(idx).x, conf.GetAtomPosition(idx).y] for idx in range(len(atoms))],
            dtype=float,
        )
        coords_2d = _align_2d_to_3d(raw_2d, coords_3d)

    except Exception:
        raw_rings = _find_small_rings_python(len(atoms), edges)
        bonds, formal_charges, aromatic_rings = _perceive_bond_orders_3d(
            atoms, edges, raw_rings
        )
        # Pure-NumPy PCA fallback
        centered = coords_3d - coords_3d.mean(axis=0)
        if len(atoms) >= 3:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            coords_2d = centered @ vt[:2].T
        else:
            coords_2d = centered[:, :2]

    # Build 3D Ring objects with consistent normals
    rings: list[Ring] = []
    ref_normal: np.ndarray | None = None
    for r_idx, ring in enumerate(raw_rings):
        if len(ring) not in (5, 6):
            continue
        pts = coords_3d[ring]
        centroid, normal, rmsd = compute_plane(pts)
        is_arom = (r_idx in aromatic_rings) or (rmsd < 0.09)
        if not is_arom:
            continue
        if ref_normal is None:
            ref_normal = normal.copy()
        elif float(np.dot(normal, ref_normal)) < 0:
            normal = -normal

        elems = [atoms[idx].element for idx in ring]
        if len(ring) == 6 and elems.count("N") == 2:
            rlabel = "Pyrimidine" if resname.upper() != "TPP" else "HMP"
        elif len(ring) == 5 and "S" in elems and "N" in elems:
            rlabel = "Thiazolium"
        elif len(ring) == 5 and elems.count("N") == 2:
            rlabel = "Benzimidazole"
        elif len(ring) == 6 and elems.count("N") == 1:
            rlabel = "Pyridine"
        else:
            rlabel = f"Ring {len(rings) + 1}"

        rings.append(
            Ring(
                atom_indices=list(ring),
                atom_names=[atoms[idx].name for idx in ring],
                centroid=centroid,
                normal=normal,
                is_aromatic=True,
                label=rlabel,
            )
        )

    # Global ligand principal normal (for consistent above/below plane sign across fused rings)
    if ref_normal is not None:
        principal_normal = ref_normal
    elif len(atoms) >= 3:
        _, principal_normal, _ = compute_plane(coords_3d)
    else:
        principal_normal = np.array([0.0, 0.0, 1.0])

    return Ligand(
        resname=resname,
        chain_id=chain_id,
        resseq=resseq,
        icode=icode,
        atoms=atoms,
        bonds=bonds,
        rings=rings,
        coords_2d=coords_2d,
        formal_charges=formal_charges,
        smiles=used_smiles,
        atom_name_to_idx=atom_name_to_idx,
        principal_normal=principal_normal,
    )
