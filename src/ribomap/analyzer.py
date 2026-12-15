"""Core nucleic acid–ligand structural analyzer (RNA, dsDNA, G-Quadruplex, hybrids)."""

from __future__ import annotations

import math
import pathlib
from collections import defaultdict

import numpy as np

from ribomap.chemistry import (
    NA_ACCEPTOR_ATOMS,
    NA_DONOR_ATOMS,
    PHOSPHATE_ATOMS,
    build_ligand_chemistry,
    classify_lw_edge,
    classify_moiety,
    classify_nucleotide_identity,
    compute_plane,
    populate_nucleotide_geometry,
)
from ribomap.models import (
    AnalysisResult,
    Atom,
    BasePair,
    BindingMode,
    GTetrad,
    Interaction,
    InteractionType,
    IntercalationSite,
    Ligand,
    LWEdge,
    MetalIon,
    NucleicAcidType,
    Nucleotide,
    NucleotideMoiety,
    StackingFace,
    StackingSandwich,
    Stem,
    WaterMolecule,
)
from ribomap.parser import (
    BUFFER_RESNAMES,
    METAL_RESNAMES,
    SECONDARY_ADDITIVES,
    WATER_RESNAMES,
    ParsedStructure,
    apply_bio1_assembly,
    parse_structure,
)

# Inner-sphere metal coordination distance cutoffs (Å)
METAL_INNER_CUTOFF: dict[str, float] = {
    "MG": 2.55,
    "MN": 2.60,
    "ZN": 2.55,
    "CO": 2.55,
    "NI": 2.55,
    "CU": 2.55,
    "FE": 2.60,
    "PT": 2.45,
    "IR": 2.60,
    "OS": 2.60,
    "CA": 2.90,
    "NA": 3.15,
    "K": 3.35,
    "BA": 3.20,
    "SR": 3.10,
    "CS": 3.55,
    "RB": 3.40,
    "TL": 3.40,
    "LI": 2.50,
    "CD": 2.75,
}


class RiboMapAnalyzer:
    """Analyze 3D nucleic acid–ligand complexes from PDB or mmCIF files."""

    def __init__(
        self,
        hbond_cutoff: float = 3.50,
        stacking_cutoff: float = 4.65,
        hydrophobic_cutoff: float = 3.90,
        electrostatic_cutoff: float = 4.50,
        water_cutoff: float = 3.35,
        assembly: str = "auto",
    ) -> None:
        self.hbond_cutoff = hbond_cutoff
        self.stacking_cutoff = stacking_cutoff
        self.hydrophobic_cutoff = hydrophobic_cutoff
        self.electrostatic_cutoff = electrostatic_cutoff
        self.water_cutoff = water_cutoff
        self.assembly = assembly  # "auto" | "asu" | "bio1"

    def analyze(
        self,
        path: str | pathlib.Path,
        ligand_id: str | None = None,
        chain_id: str | None = None,
        smiles: str | None = None,
    ) -> AnalysisResult:
        """Parse and analyze a nucleic acid–ligand complex."""
        parsed = parse_structure(path)

        # 1. Decide whether to expand biological assembly 1
        asu_atoms = list(parsed.atoms)
        asu_nts, asu_nt_keys = self._extract_nucleotides(asu_atoms, parsed.modres)
        asu_bps = self._detect_base_pairs(asu_nts)

        has_non_id_bio = any(not t.is_identity for t in parsed.bio1_transforms)
        if self.assembly == "bio1" and has_non_id_bio:
            atoms = apply_bio1_assembly(parsed)
            assembly_used = "bio1"
        elif self.assembly == "auto" and has_non_id_bio:
            if len(asu_bps) < 2 and len(asu_nts) >= 4:
                # Classic crystallographic half-duplex (e.g., 1D12 d(CGATCG)2)
                atoms = apply_bio1_assembly(parsed)
                assembly_used = "bio1"
            else:
                bio_atoms = self._bio1_if_symmetry_contacts_ligand(
                    parsed=parsed,
                    asu_atoms=asu_atoms,
                    asu_nts=asu_nts,
                    asu_nt_keys=asu_nt_keys,
                    ligand_id=ligand_id,
                    chain_id=chain_id,
                    smiles=smiles,
                )
                if bio_atoms is not None:
                    atoms = bio_atoms
                    assembly_used = "bio1"
                else:
                    atoms = asu_atoms
                    assembly_used = "asu"
        else:
            atoms = asu_atoms
            assembly_used = "asu"

        # 2. Extract all polymer nucleotides, candidate ligands, metals, and waters
        all_nts, nt_atom_keys = self._extract_nucleotides(atoms, parsed.modres)
        if not all_nts:
            raise ValueError(f"No nucleic acid nucleotides detected in {path}")

        ligand = self._select_ligand(
            atoms=atoms,
            nt_atom_keys=nt_atom_keys,
            all_nts=all_nts,
            conect=parsed.conect,
            ligand_id=ligand_id,
            chain_id=chain_id,
            smiles=smiles,
        )

        # 3. Isolate the biologically relevant nucleic-acid assembly around the selected ligand
        nucleotides, chain_order = self._isolate_binding_assembly(all_nts, ligand)
        base_pairs = self._detect_base_pairs(nucleotides)
        g_tetrads = self._detect_g_tetrads(nucleotides, base_pairs)
        stems = self._build_stems(nucleotides, chain_order, base_pairs, g_tetrads)

        # 4. Detect all interaction layers
        interactions: list[Interaction] = []

        # 4a. Above/below pi-stacking + sandwiches
        stacking_ixs, sandwiches = self._detect_pi_stacking(ligand, nucleotides)
        interactions.extend(stacking_ixs)

        # 4b. Intercalation rise cavities
        intercalation_sites = self._detect_intercalation_sites(
            ligand, nucleotides, stems, base_pairs
        )

        # 4c. Metals (inner-sphere, outer-sphere water bridges, G4 central channel K+/Na+, Pt2+ covalent)
        metals, metal_ixs, metal_water_uids = self._detect_metals(
            atoms, ligand, nucleotides, g_tetrads
        )
        interactions.extend(metal_ixs)

        # 4d. Direct H-bonds, halogen bonds, electrostatic/salt bridges, C5-methyl, CH...O, hydrophobic
        direct_ixs = self._detect_direct_interactions(ligand, nucleotides)
        interactions.extend(direct_ixs)

        # 4e. Direct water bridges (e.g., B-DNA minor-groove hydration spine, RNA pocket waters)
        waters, water_ixs = self._detect_water_bridges(
            atoms, ligand, nucleotides, metal_water_uids
        )
        interactions.extend(water_ixs)

        # 5. Collect ordered pocket nucleotides
        pocket_set: set[str] = {ix.nt_uid for ix in interactions if ix.nt_uid in nucleotides}
        # For G-quadruplexes, always include all 4 guanines of the interacting G-tetrad!
        if g_tetrads:
            lig_c = ligand.centroid
            closest_tetrad = min(
                g_tetrads, key=lambda t: float(np.linalg.norm(t.centroid - lig_c))
            )
            if float(np.linalg.norm(closest_tetrad.centroid - lig_c)) < 6.5:
                for uid in closest_tetrad.nucleotide_uids:
                    pocket_set.add(uid)
        # For intercalation sites, ensure both flanking base pairs are included
        for site in intercalation_sites:
            for uid in (*site.lower_pair, *site.upper_pair):
                if uid in nucleotides:
                    pocket_set.add(uid)

        pocket_nt_uids = sorted(
            pocket_set,
            key=lambda u: (
                nucleotides[u].chain_id.replace("*", "z"),
                nucleotides[u].resseq,
                nucleotides[u].icode,
            ),
        )

        # 6. Auto-classify nucleic acid type & binding mode
        na_type = self._classify_na_type(nucleotides, pocket_nt_uids)
        binding_mode, groove_pref = self._classify_binding_mode(
            na_type=na_type,
            nucleotides=nucleotides,
            pocket_nt_uids=pocket_nt_uids,
            interactions=interactions,
            g_tetrads=g_tetrads,
            intercalation_sites=intercalation_sites,
            base_pairs=base_pairs,
        )

        return AnalysisResult(
            pdb_id=parsed.pdb_id,
            title=parsed.title,
            source_path=parsed.source_path,
            na_type=na_type,
            binding_mode=binding_mode,
            assembly_used=assembly_used,
            ligand=ligand,
            nucleotides=nucleotides,
            chain_order=chain_order,
            pocket_nt_uids=pocket_nt_uids,
            interactions=interactions,
            metals=metals,
            waters=waters,
            base_pairs=base_pairs,
            stems=stems,
            g_tetrads=g_tetrads,
            intercalation_sites=intercalation_sites,
            sandwiches=sandwiches,
            groove_preference=groove_pref,
            metadata={
                "total_nucleotides": len(nucleotides),
                "total_base_pairs": len(base_pairs),
                "total_stems": len(stems),
                "total_tetrads": len(g_tetrads),
            },
        )

    def _bio1_if_symmetry_contacts_ligand(
        self,
        parsed,
        asu_atoms: list[Atom],
        asu_nts: dict[str, Nucleotide],
        asu_nt_keys: set[tuple[str, int, str, str]],
        ligand_id: str | None,
        chain_id: str | None,
        smiles: str | None,
        contact_cutoff: float = 4.0,
    ) -> list[Atom] | None:
        """Return expanded BIOMOLECULE 1 atoms if a symmetry-copy nucleotide contacts the ASU ligand."""
        if not asu_nts:
            return None
        try:
            asu_lig = self._select_ligand(
                atoms=asu_atoms,
                nt_atom_keys=asu_nt_keys,
                all_nts=asu_nts,
                conect=parsed.conect,
                ligand_id=ligand_id,
                chain_id=chain_id,
                smiles=smiles,
            )
        except ValueError:
            return None

        bio_atoms = apply_bio1_assembly(parsed)
        sym_atoms = [a for a in bio_atoms if a.symmetry_mate]
        if not sym_atoms:
            return None

        sym_nts, _ = self._extract_nucleotides(sym_atoms, parsed.modres)
        if not sym_nts:
            return None

        lig_coords = np.array([a.coords for a in asu_lig.atoms], dtype=float)
        sym_coords = np.array(
            [a.coords for nt in sym_nts.values() for a in nt.atoms.values()],
            dtype=float,
        )
        if len(lig_coords) == 0 or len(sym_coords) == 0:
            return None

        min_dist = float(np.linalg.norm(lig_coords[:, None, :] - sym_coords[None, :, :], axis=2).min())
        return bio_atoms if min_dist <= contact_cutoff else None

    def _extract_nucleotides(
        self,
        atoms: list[Atom],
        modres: dict[tuple[str, str, int], str],
    ) -> tuple[dict[str, Nucleotide], set[tuple[str, int, str, str]]]:
        """Group polymer nucleotide atoms (including MODRES modified terminal/internal nt)."""
        grouped: dict[tuple[str, int, str, str], list[Atom]] = defaultdict(list)
        for atom in atoms:
            if atom.resname in WATER_RESNAMES or atom.resname in BUFFER_RESNAMES or atom.resname in METAL_RESNAMES:
                continue
            key = (atom.chain_id, atom.resseq, atom.icode, atom.resname)
            grouped[key].append(atom)

        # Find sequence ranges of standard ATOM polymer residues per chain
        chain_std_resseqs: dict[str, set[int]] = defaultdict(set)
        for (ch, resi, _, resn), grp in grouped.items():
            if any(not a.is_hetatm for a in grp):
                atom_names = {a.name for a in grp}
                if classify_nucleotide_identity(resn, atom_names) is not None:
                    chain_std_resseqs[ch].add(resi)

        nucleotides: dict[str, Nucleotide] = {}
        nt_keys: set[tuple[str, int, str, str]] = set()

        for key, grp in grouped.items():
            ch, resi, ic, resn = key
            base_ch = ch.rstrip("*0123456789") or ch
            mod_parent = modres.get((base_ch, resn, resi))
            atom_names = {a.name for a in grp}
            all_het = all(a.is_hetatm for a in grp)

            # Avoid misclassifying a free bound cofactor (like GTP/ATP/SAM) as a polymer nucleotide
            # unless it is explicitly in MODRES or adjacent to a polymer chain with a phosphodiester bond
            if all_het and mod_parent is None:
                is_adjacent = (
                    (resi - 1) in chain_std_resseqs.get(ch, set())
                    or (resi + 1) in chain_std_resseqs.get(ch, set())
                )
                if not is_adjacent:
                    continue

            classified = classify_nucleotide_identity(resn, atom_names, modres_parent=mod_parent)
            if classified is None:
                continue

            base_code, is_rna, is_mod, mod_tag = classified
            has_o2 = ("O2'" in atom_names) or ("O2*" in atom_names)
            nt = Nucleotide(
                chain_id=ch,
                resseq=resi,
                icode=ic,
                resname=resn,
                base_code=base_code,
                is_rna=is_rna,
                has_o2_prime=has_o2,
                is_modified=is_mod,
                modification_tag=mod_tag,
                atoms={a.name.replace("*", "'"): a for a in grp},
                symmetry_mate=any(a.symmetry_mate for a in grp),
            )
            populate_nucleotide_geometry(nt)
            nucleotides[nt.uid] = nt
            nt_keys.add(key)

        return nucleotides, nt_keys

    def _select_ligand(
        self,
        atoms: list[Atom],
        nt_atom_keys: set[tuple[str, int, str, str]],
        all_nts: dict[str, Nucleotide],
        conect: dict[int, set[int]],
        ligand_id: str | None,
        chain_id: str | None,
        smiles: str | None,
    ) -> Ligand:
        """Select the target bound small-molecule ligand automatically or by user filter."""
        candidates: dict[tuple[str, str, int, str], list[Atom]] = defaultdict(list)
        for atom in atoms:
            if not atom.is_hetatm:
                continue
            if atom.symmetry_mate:
                continue  # Prefer ASU primary ligand instance
            if (atom.chain_id, atom.resseq, atom.icode, atom.resname) in nt_atom_keys:
                continue
            if atom.resname in WATER_RESNAMES or atom.resname in BUFFER_RESNAMES or atom.resname in METAL_RESNAMES:
                continue
            candidates[(atom.chain_id, atom.resname, atom.resseq, atom.icode)].append(atom)

        if not candidates:
            raise ValueError("No bound small-molecule ligand found in structure.")

        # Precompute nucleic acid coordinates for contact scoring
        na_coords = np.array(
            [a.coords for nt in all_nts.values() for a in nt.atoms.values()],
            dtype=float,
        )

        filtered: list[tuple[tuple[str, str, int, str], list[Atom]]] = []
        for key, grp in candidates.items():
            ch, resn, resi, ic = key
            if chain_id and ch != chain_id:
                continue
            if ligand_id:
                lid = ligand_id.strip().upper()
                uid_str = f"{ch}:{resn}{resi}{ic}".upper()
                if lid not in (resn.upper(), uid_str, f"{resn}{resi}".upper()):
                    continue
            filtered.append((key, grp))

        if not filtered:
            avail = sorted({f"{k[0]}:{k[1]}{k[2]}" for k in candidates})
            raise ValueError(
                f"Ligand '{ligand_id}' (chain={chain_id}) not found. Available: {', '.join(avail)}"
            )

        def _score(item: tuple[tuple[str, str, int, str], list[Atom]]) -> tuple[int, int, int, str]:
            (ch, resn, resi, _), grp = item
            lcoords = np.array([a.coords for a in grp], dtype=float)
            # Count ligand atoms within 4.5 Å of nucleic acid
            dmat = np.linalg.norm(lcoords[:, None, :] - na_coords[None, :, :], axis=2)
            contacts = int((dmat.min(axis=1) <= 4.5).sum())
            not_additive = 0 if resn in SECONDARY_ADDITIVES else 1
            substantial = 1 if len(grp) >= 5 else 0
            # Prefer alphabetically earlier chain (e.g. X before Y, A before B) on ties
            chain_tie = chr(255 - min(ord(ch[0]), 254))
            return (not_additive, substantial, contacts + len(grp) // 3, chain_tie)

        best_key, best_atoms = max(filtered, key=_score)
        ch, resn, resi, ic = best_key
        return build_ligand_chemistry(
            resname=resn,
            chain_id=ch,
            resseq=resi,
            icode=ic,
            atoms=best_atoms,
            conect=conect,
            smiles_override=smiles,
        )

    def _isolate_binding_assembly(
        self,
        all_nts: dict[str, Nucleotide],
        ligand: Ligand,
    ) -> tuple[dict[str, Nucleotide], dict[str, list[str]]]:
        """Keep only the nucleic acid chain(s) belonging to the bound ligand's assembly."""
        lig_coords = np.array([a.coords for a in ligand.atoms], dtype=float)

        chain_min_dist: dict[str, float] = {}
        by_chain: dict[str, list[Nucleotide]] = defaultdict(list)
        for nt in all_nts.values():
            by_chain[nt.chain_id].append(nt)
            nt_coords = np.array([a.coords for a in nt.atoms.values()], dtype=float)
            md = float(np.linalg.norm(lig_coords[:, None, :] - nt_coords[None, :, :], axis=2).min())
            if nt.chain_id not in chain_min_dist or md < chain_min_dist[nt.chain_id]:
                chain_min_dist[nt.chain_id] = md

        # Seed chains directly contacting the ligand (< 6.0 Å)
        selected_chains = {ch for ch, d in chain_min_dist.items() if d <= 6.0}
        if not selected_chains:
            closest = min(chain_min_dist, key=lambda c: chain_min_dist[c])
            selected_chains.add(closest)

        # Expand transitively to partner chains forming genuine inter-chain duplex/G4 pairings,
        # while avoiding merging independent crystal-packing monomers (like X vs Y in 2GDI
        # which only share a 2-bp crystallographic loop-loop contact).
        all_bps = self._detect_base_pairs(all_nts)
        inter_chain_bp_counts: dict[tuple[str, str], int] = defaultdict(int)
        intra_chain_bp_counts: dict[str, int] = defaultdict(int)
        for bp in all_bps:
            c1 = all_nts[bp.nt1_uid].chain_id
            c2 = all_nts[bp.nt2_uid].chain_id
            if c1 == c2:
                intra_chain_bp_counts[c1] += 1
            else:
                pair_key = (min(c1, c2), max(c1, c2))
                inter_chain_bp_counts[pair_key] += 1

        changed = True
        while changed:
            changed = False
            for (c1, c2), cnt in inter_chain_bp_counts.items():
                # Self-folded monomers (e.g. two copies of a riboswitch) need >= 4 inter-chain BPs
                both_self_folded = (
                    intra_chain_bp_counts.get(c1, 0) >= 6
                    and intra_chain_bp_counts.get(c2, 0) >= 6
                )
                min_needed = 4 if both_self_folded else 2
                if cnt < min_needed:
                    continue
                if c1 in selected_chains and c2 not in selected_chains:
                    selected_chains.add(c2)
                    changed = True
                elif c2 in selected_chains and c1 not in selected_chains:
                    selected_chains.add(c1)
                    changed = True

        kept: dict[str, Nucleotide] = {}
        chain_order: dict[str, list[str]] = {}
        for ch in sorted(selected_chains, key=lambda c: (c.endswith("*"), c)):
            ordered = sorted(by_chain[ch], key=lambda nt: (nt.resseq, nt.icode))
            chain_order[ch] = [nt.uid for nt in ordered]
            for nt in ordered:
                kept[nt.uid] = nt

        return kept, chain_order

    def _detect_base_pairs(self, nucleotides: dict[str, Nucleotide]) -> list[BasePair]:
        """Pure-Python planar base-pair detector (canonical WC, wobble, Hoogsteen, non-canonical)."""
        nt_list = [nt for nt in nucleotides.values() if nt.base_centroid is not None and nt.base_normal is not None]
        n = len(nt_list)
        if n < 2:
            return []

        centroids = np.array([nt.base_centroid for nt in nt_list], dtype=float)
        pairs: list[BasePair] = []

        for i in range(n):
            nt1 = nt_list[i]
            d_all = np.linalg.norm(centroids[i + 1 :] - centroids[i], axis=1)
            for offset in np.where((d_all >= 3.5) & (d_all <= 10.5))[0]:
                j = i + 1 + int(offset)
                nt2 = nt_list[j]
                if nt1.chain_id == nt2.chain_id and abs(nt1.resseq - nt2.resseq) < 3:
                    continue

                # Coplanarity check
                n1, n2 = nt1.base_normal, nt2.base_normal
                assert n1 is not None and n2 is not None
                cos_ang = abs(float(np.dot(n1, n2)))
                angle_deg = math.degrees(math.acos(min(1.0, cos_ang)))
                if angle_deg > 42.0:
                    continue

                mean_n = n1 + (n2 if float(np.dot(n1, n2)) >= 0 else -n2)
                mean_n = mean_n / (np.linalg.norm(mean_n) + 1e-8)
                assert nt1.base_centroid is not None and nt2.base_centroid is not None
                shear = abs(float(np.dot(nt2.base_centroid - nt1.base_centroid, mean_n)))
                if shear > 2.25:
                    continue

                # Base-base H-bond check (exclude phosphate and sugar except O2' in sugar-edge pairs)
                hbonds: list[tuple[str, str, float]] = []
                b1_polar = [
                    a for an, a in nt1.atoms.items()
                    if a.element in ("N", "O") and an not in PHOSPHATE_ATOMS and (an == "O2'" or "'" not in an)
                ]
                b2_polar = [
                    a for an, a in nt2.atoms.items()
                    if a.element in ("N", "O") and an not in PHOSPHATE_ATOMS and (an == "O2'" or "'" not in an)
                ]
                for a1 in b1_polar:
                    for a2 in b2_polar:
                        d = float(np.linalg.norm(a1.coords - a2.coords))
                        if 2.35 <= d <= 3.50:
                            # Verify donor-acceptor compatibility
                            d1 = a1.name in NA_DONOR_ATOMS.get(nt1.base_code, set())
                            ac1 = a1.name in NA_ACCEPTOR_ATOMS.get(nt1.base_code, set())
                            d2 = a2.name in NA_DONOR_ATOMS.get(nt2.base_code, set())
                            ac2 = a2.name in NA_ACCEPTOR_ATOMS.get(nt2.base_code, set())
                            if (d1 and ac2) or (d2 and ac1):
                                hbonds.append((a1.name, a2.name, d))

                if len(hbonds) < 2:
                    continue

                # Determine dominant Leontis–Westhof edges
                edge1_votes: dict[LWEdge, int] = defaultdict(int)
                edge2_votes: dict[LWEdge, int] = defaultdict(int)
                for an1, an2, _ in hbonds:
                    e1 = classify_lw_edge(nt1, an1, nt2.atoms[an2].coords)
                    e2 = classify_lw_edge(nt2, an2, nt1.atoms[an1].coords)
                    edge1_votes[e1] += 1
                    edge2_votes[e2] += 1
                edge1 = max(edge1_votes, key=lambda e: edge1_votes[e])
                edge2 = max(edge2_votes, key=lambda e: edge2_votes[e])

                # Glycosidic orientation (cis vs trans)
                c1_dist = 10.5
                orient = "cis"
                if "C1'" in nt1.atoms and "C1'" in nt2.atoms:
                    c1_dist = float(np.linalg.norm(nt1.atoms["C1'"].coords - nt2.atoms["C1'"].coords))
                    g1 = nt1.atoms.get("N9" if nt1.is_purine else "N1")
                    g2 = nt2.atoms.get("N9" if nt2.is_purine else "N1")
                    if g1 and g2:
                        # Vector perpendicular to C1'-C1' line in the base plane
                        axis = nt2.atoms["C1'"].coords - nt1.atoms["C1'"].coords
                        axis_n = np.linalg.norm(axis)
                        if axis_n > 1e-4:
                            axis = axis / axis_n
                            v1 = g1.coords - nt1.atoms["C1'"].coords
                            v2 = g2.coords - nt2.atoms["C1'"].coords
                            v1_perp = v1 - np.dot(v1, axis) * axis
                            v2_perp = v2 - np.dot(v2, axis) * axis
                            orient = "cis" if float(np.dot(v1_perp, v2_perp)) >= 0 else "trans"

                pair_set = {nt1.base_code, nt2.base_code}
                is_canonical = (
                    edge1 == LWEdge.WATSON_CRICK
                    and edge2 == LWEdge.WATSON_CRICK
                    and orient == "cis"
                    and pair_set in ({"A", "U"}, {"A", "T"}, {"G", "C"})
                    and 8.5 <= c1_dist <= 12.2
                )
                is_wobble = (
                    edge1 == LWEdge.WATSON_CRICK
                    and edge2 == LWEdge.WATSON_CRICK
                    and orient == "cis"
                    and pair_set in ({"G", "U"}, {"G", "T"})
                    and 8.5 <= c1_dist <= 12.2
                )

                pairs.append(
                    BasePair(
                        nt1_uid=nt1.uid,
                        nt2_uid=nt2.uid,
                        edge1=edge1,
                        edge2=edge2,
                        orientation=orient,
                        is_canonical=is_canonical,
                        is_wobble=is_wobble,
                        hbond_count=len(hbonds),
                        mean_distance=float(np.mean([x[2] for x in hbonds])),
                        c1_distance=c1_dist,
                    )
                )

        return pairs

    def _detect_g_tetrads(
        self,
        nucleotides: dict[str, Nucleotide],
        base_pairs: list[BasePair],
    ) -> list[GTetrad]:
        """Detect cyclic 4-guanine Hoogsteen–WC G-quartet planes."""
        # Directed edges G_wc -> G_hoogsteen (from WC donor to Hoogsteen acceptor)
        directed: dict[str, set[str]] = defaultdict(set)
        for bp in base_pairs:
            nt1 = nucleotides[bp.nt1_uid]
            nt2 = nucleotides[bp.nt2_uid]
            if nt1.base_code != "G" or nt2.base_code != "G":
                continue
            if {bp.edge1, bp.edge2} == {LWEdge.WATSON_CRICK, LWEdge.HOOGSTEEN}:
                if bp.edge1 == LWEdge.WATSON_CRICK:
                    directed[bp.nt1_uid].add(bp.nt2_uid)
                else:
                    directed[bp.nt2_uid].add(bp.nt1_uid)
            else:
                # Fallback check: verify N1->O6 and N2->N7 direct Hoogsteen distances
                for src, dst in ((nt1, nt2), (nt2, nt1)):
                    if all(k in src.atoms for k in ("N1", "N2")) and all(k in dst.atoms for k in ("O6", "N7")):
                        d1 = float(np.linalg.norm(src.atoms["N1"].coords - dst.atoms["O6"].coords))
                        d2 = float(np.linalg.norm(src.atoms["N2"].coords - dst.atoms["N7"].coords))
                        if d1 <= 3.55 and d2 <= 3.55:
                            directed[src.uid].add(dst.uid)

        # Find unique directed 4-cycles
        seen_sets: set[frozenset[str]] = set()
        raw_tetrads: list[GTetrad] = []
        for g1 in sorted(directed):
            for g2 in directed[g1]:
                if g2 == g1:
                    continue
                for g3 in directed[g2]:
                    if g3 in (g1, g2):
                        continue
                    for g4 in directed[g3]:
                        if g4 in (g1, g2, g3):
                            continue
                        if g1 in directed[g4]:
                            key = frozenset((g1, g2, g3, g4))
                            if key in seen_sets:
                                continue
                            cycle = [g1, g2, g3, g4]
                            pts = np.array(
                                [
                                    a.coords
                                    for uid in cycle
                                    for a in nucleotides[uid].ring_atoms
                                ],
                                dtype=float,
                            )
                            centroid, normal, rmsd = compute_plane(pts)
                            if rmsd <= 1.35:
                                seen_sets.add(key)
                                raw_tetrads.append(
                                    GTetrad(
                                        tier_index=0,
                                        nucleotide_uids=cycle,
                                        centroid=centroid,
                                        normal=normal,
                                        planarity_rmsd=rmsd,
                                    )
                                )

        if not raw_tetrads:
            return []

        # Align normals and sort tetrads sequentially along the helical stack axis
        ref_n = raw_tetrads[0].normal
        for t in raw_tetrads:
            if float(np.dot(t.normal, ref_n)) < 0:
                t.normal = -t.normal
        origin = raw_tetrads[0].centroid
        raw_tetrads.sort(key=lambda t: float(np.dot(t.centroid - origin, ref_n)))
        for idx, t in enumerate(raw_tetrads, start=1):
            t.tier_index = idx
        return raw_tetrads

    def _build_stems(
        self,
        nucleotides: dict[str, Nucleotide],
        chain_order: dict[str, list[str]],
        base_pairs: list[BasePair],
        g_tetrads: list[GTetrad],
    ) -> list[Stem]:
        """Group canonical/wobble antiparallel base pairs into contiguous helical stems P1..Pk."""
        if g_tetrads:
            return []

        pos_idx: dict[str, tuple[str, int]] = {}
        for ch, uids in chain_order.items():
            for idx, uid in enumerate(uids):
                pos_idx[uid] = (ch, idx)

        # Keep clean WC / wobble pairs (one best partner per nucleotide)
        wc_pairs = [bp for bp in base_pairs if bp.is_canonical or bp.is_wobble]
        wc_pairs.sort(key=lambda bp: (not bp.is_canonical, bp.mean_distance))
        used_nt: set[str] = set()
        clean_pairs: list[tuple[str, str]] = []
        for bp in wc_pairs:
            if bp.nt1_uid in used_nt or bp.nt2_uid in used_nt:
                continue
            p1, p2 = pos_idx[bp.nt1_uid], pos_idx[bp.nt2_uid]
            if p1 > p2:
                clean_pairs.append((bp.nt2_uid, bp.nt1_uid))
            else:
                clean_pairs.append((bp.nt1_uid, bp.nt2_uid))
            used_nt.add(bp.nt1_uid)
            used_nt.add(bp.nt2_uid)

        clean_pairs.sort(key=lambda pr: pos_idx[pr[0]])
        stems: list[Stem] = []
        visited: set[int] = set()

        for i in range(len(clean_pairs)):
            if i in visited:
                continue
            run = [clean_pairs[i]]
            visited.add(i)
            while True:
                last_a, last_b = run[-1]
                ca, ia = pos_idx[last_a]
                cb, ib = pos_idx[last_b]
                found_next = False
                for j in range(len(clean_pairs)):
                    if j in visited:
                        continue
                    na, nb = clean_pairs[j]
                    nca, nia = pos_idx[na]
                    ncb, nib = pos_idx[nb]
                    # Consecutive antiparallel step (allow 1-nt bulge only if same chains)
                    if nca == ca and ncb == cb and nia == ia + 1 and nib == ib - 1:
                        run.append((na, nb))
                        visited.add(j)
                        found_next = True
                        break
                if not found_next:
                    break
            if len(run) >= 2:
                # Compute inter-base-pair rises along the stem
                rises: list[float] = []
                for k in range(len(run) - 1):
                    r = self._base_pair_step_rise(nucleotides, run[k], run[k + 1])
                    rises.append(r)
                stem_name = f"P{len(stems) + 1}" if len(chain_order) == 1 else f"Helix {len(stems) + 1}"
                stems.append(Stem(name=stem_name, pairs=run, rise_values=rises))

        return stems

    @staticmethod
    def _base_pair_step_rise(
        nucleotides: dict[str, Nucleotide],
        pair1: tuple[str, str],
        pair2: tuple[str, str],
    ) -> float:
        """Compute inter-base-pair rise (Å) between two stacked base pairs."""
        a1, b1 = nucleotides[pair1[0]], nucleotides[pair1[1]]
        a2, b2 = nucleotides[pair2[0]], nucleotides[pair2[1]]
        if any(x.base_centroid is None or x.base_normal is None for x in (a1, b1, a2, b2)):
            return 3.4
        c1 = 0.5 * (a1.base_centroid + b1.base_centroid)
        c2 = 0.5 * (a2.base_centroid + b2.base_centroid)
        n1 = a1.base_normal + (b1.base_normal if float(np.dot(a1.base_normal, b1.base_normal)) >= 0 else -b1.base_normal)
        n1 = n1 / (np.linalg.norm(n1) + 1e-8)
        return abs(float(np.dot(c2 - c1, n1)))

    def _detect_pi_stacking(
        self,
        ligand: Ligand,
        nucleotides: dict[str, Nucleotide],
    ) -> tuple[list[Interaction], list[StackingSandwich]]:
        """Detect pi-stacking and classify ABOVE vs BELOW plane using ligand ring normal n_hat."""
        if not ligand.rings:
            return [], []

        best_per_nt_ring: dict[tuple[str, int], Interaction] = {}
        lig_coords = np.array([a.coords for a in ligand.atoms], dtype=float)

        for r_idx, ring in enumerate(ligand.rings):
            ring_pts = lig_coords[ring.atom_indices]
            r_c = ring.centroid
            r_n = ring.normal
            # Anchor atom = atom closest to ring centroid for line drawing
            anchor_idx = ring.atom_indices[0]

            for nt in nucleotides.values():
                if nt.base_centroid is None or nt.base_normal is None or not nt.ring_atoms:
                    continue
                b_c = nt.base_centroid
                b_n = nt.base_normal

                # Plane-plane dihedral angle
                cos_ang = abs(float(np.dot(r_n, b_n)))
                angle_deg = math.degrees(math.acos(min(1.0, cos_ang)))
                if angle_deg > 38.0:
                    continue

                # Signed vertical projection onto ligand ring normal -> ABOVE (+z) vs BELOW (-z)
                diff = b_c - r_c
                signed_h = float(np.dot(diff, r_n))
                abs_h = abs(signed_h)
                if not (2.65 <= abs_h <= 4.45):
                    continue

                # Lateral offset (allow either centroid-centroid or close ring-atom overlap for fused rings)
                dist = float(np.linalg.norm(diff))
                lat_offset = math.sqrt(max(0.0, dist * dist - abs_h * abs_h))

                # Also check lateral overlap of individual base ring atoms over ligand ring centroid
                b_pts = np.array([a.coords for a in nt.ring_atoms], dtype=float)
                rel_b = b_pts - r_c
                proj_h = (rel_b @ r_n)[:, None] * r_n[None, :]
                lat_b = np.linalg.norm(rel_b - proj_h, axis=1).min()

                rel_r = ring_pts - b_c
                proj_hr = (rel_r @ b_n)[:, None] * b_n[None, :]
                lat_r = np.linalg.norm(rel_r - proj_hr, axis=1).min()

                if lat_offset > 3.1 and min(float(lat_b), float(lat_r)) > 1.85:
                    continue
                if dist > self.stacking_cutoff + 0.65:
                    continue

                face = StackingFace.ABOVE if signed_h >= 0 else StackingFace.BELOW
                ix = Interaction(
                    interaction_type=InteractionType.PI_STACKING,
                    ligand_atom=ligand.atoms[anchor_idx].name,
                    ligand_atom_idx=anchor_idx,
                    nt_uid=nt.uid,
                    nt_atom="Ring",
                    distance=abs_h,
                    lw_edge=LWEdge.BASE_FACE,
                    moiety=NucleotideMoiety.BASE,
                    stacking_face=face,
                    stacking_angle=angle_deg,
                    stacking_offset=lat_offset,
                    stacking_height=signed_h,
                    ligand_ring_idx=r_idx,
                    notes=f"{'Above-plane cap' if face == StackingFace.ABOVE else 'Below-plane floor'} on {ring.label} (Δz={signed_h:+.2f} Å, θ={angle_deg:.1f}°)",
                )
                key = (nt.uid, r_idx)
                if key not in best_per_nt_ring or lat_offset < (best_per_nt_ring[key].stacking_offset or 99):
                    best_per_nt_ring[key] = ix

        # For each nucleotide, keep its single best stacked ligand ring (avoids clutter on fused polycyclics)
        best_per_nt: dict[str, Interaction] = {}
        for ix in best_per_nt_ring.values():
            prev = best_per_nt.get(ix.nt_uid)
            if prev is None or (ix.stacking_offset or 99) < (prev.stacking_offset or 99):
                best_per_nt[ix.nt_uid] = ix

        stacking_ixs = list(best_per_nt.values())

        # Group fused rings that share atoms into ring systems for sandwich detection
        ring_systems: list[list[int]] = []
        visited_r: set[int] = set()
        for i in range(len(ligand.rings)):
            if i in visited_r:
                continue
            comp = [i]
            visited_r.add(i)
            queue = [i]
            while queue:
                cur = queue.pop()
                s_cur = set(ligand.rings[cur].atom_indices)
                for j in range(len(ligand.rings)):
                    if j not in visited_r and (s_cur & set(ligand.rings[j].atom_indices)):
                        visited_r.add(j)
                        comp.append(j)
                        queue.append(j)
            ring_systems.append(comp)

        sandwiches: list[StackingSandwich] = []
        for comp in ring_systems:
            above = sorted(
                {ix.nt_uid for ix in stacking_ixs if ix.ligand_ring_idx in comp and ix.stacking_face == StackingFace.ABOVE}
            )
            below = sorted(
                {ix.nt_uid for ix in stacking_ixs if ix.ligand_ring_idx in comp and ix.stacking_face == StackingFace.BELOW}
            )
            if above and below:
                r0 = comp[0]
                rlabel = ligand.rings[r0].label if len(comp) == 1 else f"{ligand.resname} Core"
                sandwiches.append(
                    StackingSandwich(
                        ligand_ring_idx=r0,
                        ligand_ring_label=rlabel,
                        above_nts=above,
                        below_nts=below,
                    )
                )

        return stacking_ixs, sandwiches

    def _detect_intercalation_sites(
        self,
        ligand: Ligand,
        nucleotides: dict[str, Nucleotide],
        stems: list[Stem],
        base_pairs: list[BasePair],
    ) -> list[IntercalationSite]:
        """Detect intercalation cavities where base-pair step rise > 5.8 Å around a planar ligand ring."""
        if not ligand.rings:
            return []
        sites: list[IntercalationSite] = []
        for stem in stems:
            for k in range(len(stem.pairs) - 1):
                rise = stem.rise_values[k] if k < len(stem.rise_values) else 3.4
                if rise <= 5.6:
                    continue
                p1 = stem.pairs[k]
                p2 = stem.pairs[k + 1]
                a1, b1 = nucleotides[p1[0]], nucleotides[p1[1]]
                a2, b2 = nucleotides[p2[0]], nucleotides[p2[1]]
                if any(x.base_centroid is None for x in (a1, b1, a2, b2)):
                    continue
                c1 = 0.5 * (a1.base_centroid + b1.base_centroid)
                c2 = 0.5 * (a2.base_centroid + b2.base_centroid)
                mid = 0.5 * (c1 + c2)
                axis = c2 - c1
                axis_len = float(np.linalg.norm(axis))
                if axis_len < 1e-4:
                    continue
                axis_hat = axis / axis_len

                for r_idx, ring in enumerate(ligand.rings):
                    rel = ring.centroid - mid
                    axial = abs(float(np.dot(rel, axis_hat)))
                    lateral = float(np.linalg.norm(rel - np.dot(rel, axis_hat) * axis_hat))
                    if axial <= axis_len * 0.48 and lateral <= 5.2:
                        sites.append(
                            IntercalationSite(
                                lower_pair=p1,
                                upper_pair=p2,
                                step_rise=rise,
                                ligand_ring_idx=r_idx,
                                ligand_ring_label=ring.label,
                            )
                        )
                        break
        return sites

    def _detect_metals(
        self,
        atoms: list[Atom],
        ligand: Ligand,
        nucleotides: dict[str, Nucleotide],
        g_tetrads: list[GTetrad],
    ) -> tuple[list[MetalIon], list[Interaction], set[str]]:
        """Detect Mg2+/K+/Na+/Mn2+/Pt2+ inner-sphere and water-bridged outer-sphere coordination."""
        lig_coords = np.array([a.coords for a in ligand.atoms], dtype=float)
        # Include ASU and non-overlapping BIOMOLECULE 1 symmetry-mate waters/metals
        waters: list[Atom] = []
        for a in atoms:
            if a.resname not in WATER_RESNAMES:
                continue
            if a.symmetry_mate and any(float(np.linalg.norm(a.coords - w.coords)) < 0.5 for w in waters):
                continue
            waters.append(a)
        metal_atoms: list[Atom] = []
        for a in atoms:
            if a.resname not in METAL_RESNAMES:
                continue
            if a.symmetry_mate and any(float(np.linalg.norm(a.coords - m.coords)) < 0.5 for m in metal_atoms):
                continue
            metal_atoms.append(a)

        kept_metals: list[MetalIon] = []
        interactions: list[Interaction] = []
        metal_water_uids: set[str] = set()

        tetrad_guans = {uid for t in g_tetrads for uid in t.nucleotide_uids}

        for m_atom in metal_atoms:
            elem, charge_label = METAL_RESNAMES[m_atom.resname]
            inner_cut = METAL_INNER_CUTOFF.get(elem, 2.65)
            d_lig_all = np.linalg.norm(lig_coords - m_atom.coords, axis=1)
            min_lig_dist = float(d_lig_all.min())

            # Check if this is a G-tetrad central channel ion (e.g., K25/K26 in 3CE5)
            o6_tetrad_hits = []
            for uid in tetrad_guans:
                nt = nucleotides[uid]
                if "O6" in nt.atoms:
                    d_o6 = float(np.linalg.norm(nt.atoms["O6"].coords - m_atom.coords))
                    if d_o6 <= inner_cut:
                        o6_tetrad_hits.append((uid, d_o6))
            is_channel_ion = len(o6_tetrad_hits) >= 4

            if min_lig_dist > 6.0 and not is_channel_ion:
                continue

            ion = MetalIon(atom=m_atom, element=elem, charge_label=charge_label)

            # 1. Inner-sphere ligand coordination
            for idx, la in enumerate(ligand.atoms):
                if la.element not in ("O", "N", "S", "P"):
                    continue
                d = float(np.linalg.norm(la.coords - m_atom.coords))
                if d <= inner_cut:
                    ion.inner_ligand_atoms.append((la.name, d))

            # 2. Inner-sphere nucleic acid coordination
            for nt in nucleotides.values():
                for an, na in nt.atoms.items():
                    if na.element not in ("O", "N", "S"):
                        continue
                    d = float(np.linalg.norm(na.coords - m_atom.coords))
                    if d <= inner_cut:
                        edge = classify_lw_edge(nt, an, m_atom.coords)
                        ion.inner_na_atoms.append((nt.uid, an, d, edge))

            # 3. Inner-sphere waters
            inner_water_atoms: list[tuple[Atom, float]] = []
            for w in waters:
                d = float(np.linalg.norm(w.coords - m_atom.coords))
                if d <= inner_cut:
                    w_uid = f"{w.chain_id}:HOH{w.resseq}"
                    ion.inner_waters.append((w_uid, d))
                    inner_water_atoms.append((w, d))

            # 4. Outer-sphere water bridges (Metal -> inner water -> NA or Ligand)
            for w, d_mw in inner_water_atoms:
                w_uid = f"{w.chain_id}:HOH{w.resseq}"
                # Water -> Ligand polar atom
                for la in ligand.atoms:
                    if la.element not in ("O", "N", "S"):
                        continue
                    dwl = float(np.linalg.norm(la.coords - w.coords))
                    if 2.3 <= dwl <= self.water_cutoff:
                        ion.outer_ligand_bridges.append((w_uid, la.name, d_mw, dwl))
                # Water -> Nucleotide polar atom
                for nt in nucleotides.values():
                    for an, na in nt.atoms.items():
                        if na.element not in ("O", "N"):
                            continue
                        dwn = float(np.linalg.norm(na.coords - w.coords))
                        if 2.3 <= dwn <= self.water_cutoff:
                            edge = classify_lw_edge(nt, an, w.coords)
                            ion.outer_na_bridges.append((w_uid, nt.uid, an, d_mw, dwn, edge))

            ion.coordination_number = (
                len(ion.inner_ligand_atoms) + len(ion.inner_na_atoms) + len(ion.inner_waters)
            )
            if is_channel_ion and ion.coordination_number >= 7:
                ion.geometry = "square-antiprism"
            elif ion.coordination_number == 6:
                ion.geometry = "octahedral"
            elif ion.coordination_number == 4 and elem == "PT":
                ion.geometry = "square-planar"
            elif ion.coordination_number == 4:
                ion.geometry = "tetrahedral"
            else:
                ion.geometry = f"CN={ion.coordination_number}"

            # Keep if: direct inner-sphere to ligand, OR channel ion of a G-tetrad, OR covalent Pt2+
            has_lig_link = bool(ion.inner_ligand_atoms) or (
                bool(ion.outer_ligand_bridges) and bool(ion.inner_na_atoms) and min_lig_dist <= 5.0
            )
            if not (has_lig_link or is_channel_ion):
                continue

            kept_metals.append(ion)
            for w_uid, _ in ion.inner_waters:
                metal_water_uids.add(w_uid)

            # Attach channel ion to its coordinated tetrads
            if is_channel_ion:
                coord_uids = {u for u, _ in o6_tetrad_hits}
                for t in g_tetrads:
                    if len(set(t.nucleotide_uids) & coord_uids) >= 3:
                        t.channel_ions.append(ion.uid)

            # Anchor ligand atom for metal interactions
            if ion.inner_ligand_atoms:
                anchor_lig_name = min(ion.inner_ligand_atoms, key=lambda x: x[1])[0]
            elif ion.outer_ligand_bridges:
                anchor_lig_name = min(ion.outer_ligand_bridges, key=lambda x: x[3])[1]
            else:
                anchor_lig_name = ligand.atoms[int(d_lig_all.argmin())].name
            anchor_idx = ligand.atom_name_to_idx.get(anchor_lig_name, 0)

            # Emit inner-sphere metal interactions for NA atoms coordinated by ligand-bridging metals
            if has_lig_link:
                for nt_uid, an, d, edge in ion.inner_na_atoms:
                    ix_type = (
                        InteractionType.COVALENT_METAL
                        if elem == "PT" and d <= 2.40
                        else InteractionType.METAL_INNER
                    )
                    interactions.append(
                        Interaction(
                            interaction_type=ix_type,
                            ligand_atom=anchor_lig_name,
                            ligand_atom_idx=anchor_idx,
                            nt_uid=nt_uid,
                            nt_atom=an,
                            distance=d,
                            lw_edge=edge,
                            moiety=classify_moiety(nucleotides[nt_uid], an),
                            mediator_uid=ion.uid,
                            mediator_distance=(
                                min(x[1] for x in ion.inner_ligand_atoms)
                                if ion.inner_ligand_atoms
                                else min_lig_dist
                            ),
                            notes=f"Inner-sphere {ion.charge_label} ({ion.geometry}) bridge via {ion.uid}",
                        )
                    )
                # Emit outer-sphere water-bridged metal contacts (deduplicate to best per nucleotide)
                best_outer: dict[str, tuple[str, str, float, float, LWEdge]] = {}
                for w_uid, nt_uid, an, d_mw, d_wn, edge in ion.outer_na_bridges:
                    if any(u == nt_uid for u, _, _, _ in ion.inner_na_atoms):
                        continue  # Already has direct inner-sphere bond to this metal
                    if nt_uid not in best_outer or d_wn < best_outer[nt_uid][3]:
                        best_outer[nt_uid] = (w_uid, an, d_mw, d_wn, edge)
                for nt_uid, (w_uid, an, d_mw, d_wn, edge) in best_outer.items():
                    interactions.append(
                        Interaction(
                            interaction_type=InteractionType.METAL_OUTER,
                            ligand_atom=anchor_lig_name,
                            ligand_atom_idx=anchor_idx,
                            nt_uid=nt_uid,
                            nt_atom=an,
                            distance=d_wn,
                            lw_edge=edge,
                            moiety=classify_moiety(nucleotides[nt_uid], an),
                            mediator_uid=ion.uid,
                            mediator_distance=d_mw,
                            notes=f"Outer-sphere {ion.charge_label}–{w_uid}–{nucleotides[nt_uid].short_label}.{an} ({d_mw:.2f}/{d_wn:.2f} Å)",
                        )
                    )

        return kept_metals, interactions, metal_water_uids

    def _detect_direct_interactions(
        self,
        ligand: Ligand,
        nucleotides: dict[str, Nucleotide],
    ) -> list[Interaction]:
        """Detect direct H-bonds, halogen bonds, salt bridges, C5-methyl, CH...O, and hydrophobic contacts."""
        interactions: list[Interaction] = []

        # Build ligand adjacency for chemical role inference (donor/acceptor, phosphate oxygen, cationic N)
        lig_adj: dict[int, list[int]] = defaultdict(list)
        lig_bond_order: dict[tuple[int, int], float] = {}
        for i, j, order in ligand.bonds:
            lig_adj[i].append(j)
            lig_adj[j].append(i)
            lig_bond_order[(min(i, j), max(i, j))] = order

        def _is_anionic_lig_oxygen(idx: int) -> bool:
            a = ligand.atoms[idx]
            if a.element != "O":
                return False
            nbs = lig_adj[idx]
            if len(nbs) != 1:
                return False
            nb = nbs[0]
            if ligand.atoms[nb].element == "P":
                return True
            if ligand.formal_charges.get(idx, 0) < 0:
                return True
            if lig_bond_order.get((min(idx, nb), max(idx, nb)), 1.0) >= 1.8:
                return True  # Carbonyl =O is acceptor only
            return False

        def _is_lig_cationic_n(idx: int) -> bool:
            a = ligand.atoms[idx]
            if a.element != "N":
                return False
            if ligand.formal_charges.get(idx, 0) > 0:
                return True
            # Primary/secondary/tertiary aliphatic amine (sp3 N bonded only to sp3 carbons, degree <= 3)
            nbs = lig_adj[idx]
            if not nbs:
                return False
            all_single = all(
                lig_bond_order.get((min(idx, nb), max(idx, nb)), 1.0) == 1.0 for nb in nbs
            )
            has_carbonyl_nb = any(
                any(
                    ligand.atoms[nb2].element == "O"
                    and lig_bond_order.get((min(nb, nb2), max(nb, nb2)), 1.0) >= 1.8
                    for nb2 in lig_adj[nb]
                )
                for nb in nbs
            )
            # Amine not conjugated into amide
            if all_single and not has_carbonyl_nb and len(nbs) in (1, 2, 3):
                # Exclude aromatic ring nitrogens
                if not any(idx in r.atom_indices for r in ligand.rings):
                    return True
            return False

        def _lig_can_donate(idx: int) -> bool:
            a = ligand.atoms[idx]
            if a.element not in ("N", "O", "S"):
                return False
            if _is_anionic_lig_oxygen(idx):
                return False
            nbs = lig_adj[idx]
            if a.element == "O":
                # Hydroxyl (-OH): degree 1 single bond to C
                return len(nbs) == 1 and lig_bond_order.get((min(idx, nbs[0]), max(idx, nbs[0])), 1.0) == 1.0
            if a.element == "N":
                if len(nbs) == 1:
                    return True  # -NH2 / -NH3+
                if len(nbs) == 2:
                    # Secondary amine or pyrrole/benzimidazole NH (not aromatic pyridine-like =N- unless imine/tautomer)
                    orders = [lig_bond_order.get((min(idx, nb), max(idx, nb)), 1.0) for nb in nbs]
                    if all(o == 1.0 for o in orders):
                        return True
                    # 5-membered benzimidazole/indole/imidazole ring has NH donor
                    in_5ring = any(idx in r.atom_indices and len(r.atom_indices) == 5 for r in ligand.rings)
                    if in_5ring:
                        return True
                if len(nbs) == 3 and _is_lig_cationic_n(idx):
                    return True  # Protonated tertiary amine R3NH+
            return False

        def _lig_can_accept(idx: int) -> bool:
            return ligand.atoms[idx].element in ("O", "N", "F", "S")

        for nt in nucleotides.values():
            nt_hbonds: list[Interaction] = []
            nt_halogens: list[Interaction] = []
            nt_elec: list[Interaction] = []
            nt_c5m: list[Interaction] = []
            nt_cho: list[Interaction] = []
            nt_hydro: list[Interaction] = []

            for l_idx, la in enumerate(ligand.atoms):
                for an, na in nt.atoms.items():
                    dist = float(np.linalg.norm(la.coords - na.coords))
                    if dist > self.electrostatic_cutoff:
                        continue

                    moiety = classify_moiety(nt, an)
                    edge = classify_lw_edge(nt, an, la.coords)

                    # 1. Direct Hydrogen Bonds (polar <-> polar <= 3.50 Å)
                    if (
                        dist <= self.hbond_cutoff
                        and la.element in ("N", "O")
                        and na.element in ("N", "O")
                    ):
                        na_donor = an in NA_DONOR_ATOMS.get(nt.base_code, set())
                        na_acc = an in NA_ACCEPTOR_ATOMS.get(nt.base_code, set())
                        lig_donor = _lig_can_donate(l_idx)
                        lig_acc = _lig_can_accept(l_idx)

                        # Reject clear acceptor-acceptor clashes (e.g. PO4 O- ... PO4 O-)
                        if (na_donor and lig_acc) or (lig_donor and na_acc):
                            # Check heavy-atom geometry (angle at ligand atom >= 80 deg)
                            geom_ok = True
                            if lig_adj[l_idx]:
                                p_xyz = ligand.atoms[lig_adj[l_idx][0]].coords
                                v1 = p_xyz - la.coords
                                v2 = na.coords - la.coords
                                cos_t = float(
                                    np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                                )
                                if math.degrees(math.acos(np.clip(cos_t, -1.0, 1.0))) < 75.0:
                                    geom_ok = False
                            if geom_ok:
                                nt_hbonds.append(
                                    Interaction(
                                        interaction_type=InteractionType.HYDROGEN_BOND,
                                        ligand_atom=la.name,
                                        ligand_atom_idx=l_idx,
                                        nt_uid=nt.uid,
                                        nt_atom=an,
                                        distance=dist,
                                        lw_edge=edge,
                                        moiety=moiety,
                                        notes=f"{la.name}···{nt.short_label}.{an} ({edge.value} edge, {dist:.2f} Å)",
                                    )
                                )
                                continue

                    # 2. Halogen Bonds (C-X ... O/N)
                    if (
                        dist <= 3.65
                        and la.element in ("CL", "BR", "I", "F")
                        and na.element in ("O", "N")
                        and lig_adj[l_idx]
                    ):
                        c_xyz = ligand.atoms[lig_adj[l_idx][0]].coords
                        v1 = c_xyz - la.coords
                        v2 = na.coords - la.coords
                        ang = math.degrees(
                            math.acos(
                                np.clip(
                                    float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)),
                                    -1.0,
                                    1.0,
                                )
                            )
                        )
                        if ang >= 120.0:
                            nt_halogens.append(
                                Interaction(
                                    interaction_type=InteractionType.HALOGEN_BOND,
                                    ligand_atom=la.name,
                                    ligand_atom_idx=l_idx,
                                    nt_uid=nt.uid,
                                    nt_atom=an,
                                    distance=dist,
                                    lw_edge=edge,
                                    moiety=moiety,
                                    notes=f"Halogen bond {la.name}···{an} (θ={ang:.0f}°)",
                                )
                            )
                            continue

                    # 3. Salt Bridges / Backbone Phosphate Electrostatic
                    if dist <= self.electrostatic_cutoff:
                        if an in ("OP1", "OP2", "O1P", "O2P") and _is_lig_cationic_n(l_idx):
                            nt_elec.append(
                                Interaction(
                                    interaction_type=InteractionType.ELECTROSTATIC,
                                    ligand_atom=la.name,
                                    ligand_atom_idx=l_idx,
                                    nt_uid=nt.uid,
                                    nt_atom=an,
                                    distance=dist,
                                    lw_edge=LWEdge.PHOSPHATE,
                                    moiety=NucleotideMoiety.PHOSPHATE,
                                    notes=f"Phosphate salt bridge {la.name}⁺···{an}⁻",
                                )
                            )
                            continue
                        if _is_anionic_lig_oxygen(l_idx) and an in ("N2", "N4", "N6") and dist > self.hbond_cutoff:
                            nt_elec.append(
                                Interaction(
                                    interaction_type=InteractionType.ELECTROSTATIC,
                                    ligand_atom=la.name,
                                    ligand_atom_idx=l_idx,
                                    nt_uid=nt.uid,
                                    nt_atom=an,
                                    distance=dist,
                                    lw_edge=edge,
                                    moiety=moiety,
                                    notes=f"Electrostatic {la.name}⁻···{an}",
                                )
                            )
                            continue

                    # 4. DNA Thymine C5-Methyl (C7) Hydrophobic Contact
                    if (
                        nt.base_code == "T"
                        and an in ("C7", "C5M")
                        and la.element == "C"
                        and dist <= 4.15
                    ):
                        nt_c5m.append(
                            Interaction(
                                interaction_type=InteractionType.C5_METHYL,
                                ligand_atom=la.name,
                                ligand_atom_idx=l_idx,
                                nt_uid=nt.uid,
                                nt_atom=an,
                                distance=dist,
                                lw_edge=LWEdge.HOOGSTEEN,
                                moiety=NucleotideMoiety.C5_METHYL,
                                notes=f"Thymine C5-methyl contact {la.name}···{an}",
                            )
                        )
                        continue

                    # 5. C-H ... O/N Minor-Groove & Phosphate Backbone Contacts
                    if dist <= 3.55:
                        if (
                            (la.element == "C" and an in ("O4'", "O2", "N3", "OP1", "OP2", "O2'"))
                            or (la.element in ("O", "N") and an in ("C1'", "C4'", "C2'", "C5'"))
                        ):
                            nt_cho.append(
                                Interaction(
                                    interaction_type=InteractionType.CH_O_CONTACT,
                                    ligand_atom=la.name,
                                    ligand_atom_idx=l_idx,
                                    nt_uid=nt.uid,
                                    nt_atom=an,
                                    distance=dist,
                                    lw_edge=edge,
                                    moiety=moiety,
                                    notes=f"C–H···O/N contact {la.name}···{an}",
                                )
                            )
                            continue

                    # 6. Hydrophobic / van der Waals (C...C <= 3.90 Å)
                    if dist <= self.hydrophobic_cutoff and la.element == "C" and na.element == "C":
                        nt_hydro.append(
                            Interaction(
                                interaction_type=InteractionType.HYDROPHOBIC,
                                ligand_atom=la.name,
                                ligand_atom_idx=l_idx,
                                nt_uid=nt.uid,
                                nt_atom=an,
                                distance=dist,
                                lw_edge=edge,
                                moiety=moiety,
                                notes=f"Hydrophobic van der Waals {la.name}···{an}",
                            )
                        )

            # Deduplicate H-bonds per nucleotide: keep up to 2 strongest distinct atom pairs
            nt_hbonds.sort(key=lambda x: x.distance)
            seen_hb_pairs: set[tuple[str, str]] = set()
            kept_hb: list[Interaction] = []
            for ix in nt_hbonds:
                # Avoid keeping two redundant H-bonds to the exact same nucleotide atom unless < 3.15 Å
                if (ix.nt_atom, ix.ligand_atom) in seen_hb_pairs:
                    continue
                if any(k.nt_atom == ix.nt_atom and ix.distance > 3.15 for k in kept_hb):
                    continue
                kept_hb.append(ix)
                seen_hb_pairs.add((ix.nt_atom, ix.ligand_atom))
                if len(kept_hb) >= 3:
                    break
            interactions.extend(kept_hb)

            if nt_halogens:
                interactions.append(min(nt_halogens, key=lambda x: x.distance))
            if nt_elec and not kept_hb:
                interactions.append(min(nt_elec, key=lambda x: x.distance))
            if nt_c5m:
                interactions.append(min(nt_c5m, key=lambda x: x.distance))
            # Keep strongest CH...O or hydrophobic contact ONLY if residue doesn't already have H-bond
            # (or if it's a backbone phosphate / 2'-OH / O4' contact adding distinct structural info!)
            if not kept_hb:
                if nt_cho:
                    interactions.append(min(nt_cho, key=lambda x: x.distance))
                elif nt_hydro and min(x.distance for x in nt_hydro) <= 3.70:
                    interactions.append(min(nt_hydro, key=lambda x: x.distance))

        return interactions

    def _detect_water_bridges(
        self,
        atoms: list[Atom],
        ligand: Ligand,
        nucleotides: dict[str, Nucleotide],
        metal_water_uids: set[str],
    ) -> tuple[list[WaterMolecule], list[Interaction]]:
        """Detect direct crystallographic water bridges (Ligand — HOH — Nucleic Acid)."""
        waters_raw: list[Atom] = []
        for a in atoms:
            if a.resname not in WATER_RESNAMES:
                continue
            if a.symmetry_mate and any(float(np.linalg.norm(a.coords - w.coords)) < 0.5 for w in waters_raw):
                continue
            waters_raw.append(a)
        kept_waters: list[WaterMolecule] = []
        water_ixs: list[Interaction] = []

        scored: list[tuple[float, WaterMolecule]] = []
        for w in waters_raw:
            w_uid = f"{w.chain_id}:HOH{w.resseq}"
            if w_uid in metal_water_uids:
                continue  # Already shown as inner-sphere metal hydration water

            lig_hits: list[tuple[str, float]] = []
            for la in ligand.atoms:
                if la.element not in ("O", "N", "S"):
                    continue
                d = float(np.linalg.norm(la.coords - w.coords))
                if 2.25 <= d <= self.water_cutoff:
                    lig_hits.append((la.name, d))
            if not lig_hits:
                continue

            na_hits: list[tuple[str, str, float, LWEdge, NucleotideMoiety]] = []
            for nt in nucleotides.values():
                for an, na in nt.atoms.items():
                    if na.element not in ("O", "N"):
                        continue
                    d = float(np.linalg.norm(na.coords - w.coords))
                    if 2.25 <= d <= self.water_cutoff:
                        na_hits.append(
                            (nt.uid, an, d, classify_lw_edge(nt, an, w.coords), classify_moiety(nt, an))
                        )
            if not na_hits:
                continue

            lig_hits.sort(key=lambda x: x[1])
            na_hits.sort(key=lambda x: x[2])
            wm = WaterMolecule(atom=w, ligand_contacts=lig_hits[:2], na_contacts=na_hits[:2])
            score = lig_hits[0][1] + na_hits[0][2]
            scored.append((score, wm))

        # Keep up to 4 sharpest direct bridging waters so the diagram remains ultra-legible
        scored.sort(key=lambda x: x[0])
        seen_nt_bridge: set[str] = set()
        for _, wm in scored:
            top_nt_uid = wm.na_contacts[0][0]
            if top_nt_uid in seen_nt_bridge and len(kept_waters) >= 2:
                continue
            kept_waters.append(wm)
            seen_nt_bridge.add(top_nt_uid)

            lig_name, d_lw = wm.ligand_contacts[0]
            l_idx = ligand.atom_name_to_idx.get(lig_name, 0)
            for nt_uid, an, d_wn, edge, moiety in wm.na_contacts[:1]:
                water_ixs.append(
                    Interaction(
                        interaction_type=InteractionType.WATER_BRIDGE,
                        ligand_atom=lig_name,
                        ligand_atom_idx=l_idx,
                        nt_uid=nt_uid,
                        nt_atom=an,
                        distance=d_wn,
                        lw_edge=edge,
                        moiety=moiety,
                        mediator_uid=wm.uid,
                        mediator_distance=d_lw,
                        notes=f"Water bridge {lig_name}—{wm.short_label}—{nucleotides[nt_uid].short_label}.{an} ({d_lw:.2f}/{d_wn:.2f} Å)",
                    )
                )
            if len(kept_waters) >= 4:
                break

        return kept_waters, water_ixs

    @staticmethod
    def _classify_na_type(
        nucleotides: dict[str, Nucleotide],
        pocket_nt_uids: list[str],
    ) -> NucleicAcidType:
        nts = [nucleotides[u] for u in pocket_nt_uids] if pocket_nt_uids else list(nucleotides.values())
        n_rna = sum(1 for nt in nts if nt.is_rna or nt.has_o2_prime)
        n_dna = sum(1 for nt in nts if not (nt.is_rna or nt.has_o2_prime))
        if n_rna > 0 and n_dna > 0:
            return NucleicAcidType.RNA_DNA_HYBRID
        if n_rna > 0:
            return NucleicAcidType.RNA
        return NucleicAcidType.DNA

    @staticmethod
    def _classify_binding_mode(
        na_type: NucleicAcidType,
        nucleotides: dict[str, Nucleotide],
        pocket_nt_uids: list[str],
        interactions: list[Interaction],
        g_tetrads: list[GTetrad],
        intercalation_sites: list[IntercalationSite],
        base_pairs: list[BasePair],
    ) -> tuple[BindingMode, str]:
        """Auto-detect exact binding mode from 3D geometry with zero manual flags."""
        if g_tetrads:
            return BindingMode.G_QUADRUPLEX, "tetrad"
        if na_type == NucleicAcidType.RNA_DNA_HYBRID:
            return BindingMode.RNA_DNA_HYBRID, "hybrid"
        if na_type == NucleicAcidType.RNA:
            return BindingMode.RNA_POCKET, "pocket"
        if intercalation_sites:
            return BindingMode.DNA_INTERCALATION, "intercalation"

        # Distinguish DNA Minor Groove vs Major Groove by edge/atom contacts
        minor_score = 0
        major_score = 0
        for ix in interactions:
            if ix.nt_uid not in nucleotides:
                continue
            an = ix.nt_atom.upper()
            if an in ("O2", "N3", "O4'", "C1'", "C4'", "N2") or ix.lw_edge == LWEdge.SUGAR:
                minor_score += 2 if ix.interaction_type == InteractionType.HYDROGEN_BOND else 1
            elif an in ("N7", "O6", "N6", "N4", "O4", "C7", "C5M") or ix.lw_edge == LWEdge.HOOGSTEEN:
                major_score += 2 if ix.interaction_type == InteractionType.HYDROGEN_BOND else 1

        if major_score > minor_score:
            return BindingMode.DNA_MAJOR_GROOVE, "major"
        return BindingMode.DNA_MINOR_GROOVE, "minor"


def analyze_complex(
    path: str | pathlib.Path,
    ligand_id: str | None = None,
    chain_id: str | None = None,
    assembly: str = "auto",
    smiles: str | None = None,
) -> AnalysisResult:
    """Convenience functional API to analyze a PDB or mmCIF nucleic acid complex."""
    return RiboMapAnalyzer(assembly=assembly).analyze(
        path=path,
        ligand_id=ligand_id,
        chain_id=chain_id,
        smiles=smiles,
    )
