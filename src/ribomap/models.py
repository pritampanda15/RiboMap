"""Core data models for RiboMap nucleic acid–ligand interaction analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class NucleicAcidType(str, Enum):
    """Detected nucleic acid chemical class."""

    RNA = "RNA"
    DNA = "DNA"
    RNA_DNA_HYBRID = "RNA-DNA Hybrid"
    MODIFIED = "Modified Oligo"


class BindingMode(str, Enum):
    """Automatically detected nucleic acid–ligand structural binding mode."""

    RNA_POCKET = "RNA Pocket / Riboswitch"
    G_QUADRUPLEX = "G-Quadruplex"
    DNA_INTERCALATION = "B-DNA Intercalation"
    DNA_MINOR_GROOVE = "B-DNA Minor Groove"
    DNA_MAJOR_GROOVE = "B-DNA Major Groove"
    RNA_DNA_HYBRID = "RNA–DNA Hybrid"


class LWEdge(str, Enum):
    """Leontis–Westhof nucleotide interaction edge plus backbone phosphate."""

    WATSON_CRICK = "W"  # Glyph: ●
    HOOGSTEEN = "H"     # Glyph: ■
    SUGAR = "S"         # Glyph: ▲ (includes 2'-OH in RNA)
    PHOSPHATE = "P"     # Glyph: ◆ (PO4- backbone)
    BASE_FACE = "F"     # Planar aromatic face (pi-stacking)
    UNKNOWN = "?"


class NucleotideMoiety(str, Enum):
    """Which structural compartment of the 3-part nucleotide tile participates."""

    BASE = "base"
    SUGAR_2OH = "sugar_2oh"
    SUGAR_RING = "sugar_ring"
    PHOSPHATE = "phosphate"
    C5_METHYL = "c5_methyl"


class InteractionType(str, Enum):
    """Physical class of nucleic acid–ligand interaction."""

    HYDROGEN_BOND = "hydrogen_bond"
    PI_STACKING = "pi_stacking"
    METAL_INNER = "metal_inner"
    METAL_OUTER = "metal_outer"
    WATER_BRIDGE = "water_bridge"
    COVALENT_METAL = "covalent_metal"
    ELECTROSTATIC = "electrostatic"
    HALOGEN_BOND = "halogen_bond"
    C5_METHYL = "c5_methyl"
    HYDROPHOBIC = "hydrophobic"
    CH_O_CONTACT = "ch_o_contact"


class StackingFace(str, Enum):
    """Side of the ligand aromatic plane on which a nucleobase stacks."""

    ABOVE = "above"
    BELOW = "below"
    EDGE = "edge"
    NONE = "none"


@dataclass
class Atom:
    """Single heavy atom from a PDB or mmCIF structure."""

    serial: int
    name: str
    resname: str
    chain_id: str
    resseq: int
    icode: str
    coords: np.ndarray
    element: str
    is_hetatm: bool = False
    occupancy: float = 1.0
    bfactor: float = 0.0
    altloc: str = ""
    symmetry_mate: bool = False

    @property
    def res_uid(self) -> str:
        ic = self.icode.strip()
        return f"{self.chain_id}:{self.resseq}{ic}"


@dataclass
class Ring:
    """Planar ring on a nucleobase or small-molecule ligand."""

    atom_indices: list[int]
    atom_names: list[str]
    centroid: np.ndarray
    normal: np.ndarray
    is_aromatic: bool = True
    label: str = ""


@dataclass
class Nucleotide:
    """Polymer nucleotide residue (RNA, DNA, or chemically modified)."""

    chain_id: str
    resseq: int
    icode: str
    resname: str
    base_code: str  # Canonical single letter: A, G, C, U, T, or N
    is_rna: bool
    has_o2_prime: bool
    is_modified: bool = False
    modification_tag: str = ""  # e.g., "2'-OMe", "2'-F", "LNA", "PS", "5'-PPP"
    atoms: dict[str, Atom] = field(default_factory=dict)
    base_centroid: np.ndarray | None = None
    base_normal: np.ndarray | None = None
    sugar_centroid: np.ndarray | None = None
    phosphate_coord: np.ndarray | None = None
    ring_atoms: list[Atom] = field(default_factory=list)
    symmetry_mate: bool = False

    @property
    def uid(self) -> str:
        ic = self.icode.strip()
        return f"{self.chain_id}:{self.resseq}{ic}"

    @property
    def short_label(self) -> str:
        prefix = "" if self.is_rna else "d"
        ic = self.icode.strip()
        return f"{prefix}{self.base_code}{self.resseq}{ic}"

    @property
    def display_label(self) -> str:
        """Compact label marking crystallographic symmetry mates with '*'."""
        return f"{self.short_label}*" if self.symmetry_mate else self.short_label

    @property
    def full_label(self) -> str:
        return f"{self.short_label} ({self.chain_id})"

    @property
    def is_purine(self) -> bool:
        return self.base_code in ("A", "G")


@dataclass
class Ligand:
    """Bound small-molecule ligand with 3D atoms, bonds, rings, and 2D layout coords."""

    resname: str
    chain_id: str
    resseq: int
    icode: str
    atoms: list[Atom]
    bonds: list[tuple[int, int, float]] = field(default_factory=list)  # (idx1, idx2, order)
    rings: list[Ring] = field(default_factory=list)
    coords_2d: np.ndarray | None = None  # shape (N, 2)
    formal_charges: dict[int, int] = field(default_factory=dict)
    smiles: str | None = None
    atom_name_to_idx: dict[str, int] = field(default_factory=dict)
    principal_normal: np.ndarray | None = None

    @property
    def uid(self) -> str:
        ic = self.icode.strip()
        return f"{self.chain_id}:{self.resname}{self.resseq}{ic}"

    @property
    def centroid(self) -> np.ndarray:
        return np.mean([a.coords for a in self.atoms], axis=0)


@dataclass
class MetalIon:
    """Coordinated metal ion (Mg2+, K+, Na+, Mn2+, Zn2+, Pt2+, Co(NH3)6)."""

    atom: Atom
    element: str
    charge_label: str  # e.g., "Mg²⁺", "K⁺", "Na⁺", "Pt²⁺"
    inner_ligand_atoms: list[tuple[str, float]] = field(default_factory=list)
    inner_na_atoms: list[tuple[str, str, float, LWEdge]] = field(default_factory=list)
    inner_waters: list[tuple[str, float]] = field(default_factory=list)
    outer_na_bridges: list[tuple[str, str, str, float, float, LWEdge]] = field(
        default_factory=list
    )  # (water_uid, nt_uid, nt_atom, d_metal_w, d_w_nt, edge)
    outer_ligand_bridges: list[tuple[str, str, float, float]] = field(
        default_factory=list
    )  # (water_uid, lig_atom, d_metal_w, d_w_lig)
    coordination_number: int = 0
    geometry: str = "coordinated"

    @property
    def uid(self) -> str:
        return f"{self.atom.chain_id}:{self.element}{self.atom.resseq}"

    @property
    def short_label(self) -> str:
        return f"{self.charge_label}\n{self.atom.resseq}"


@dataclass
class WaterMolecule:
    """Bridging crystallographic water molecule."""

    atom: Atom
    ligand_contacts: list[tuple[str, float]] = field(default_factory=list)
    na_contacts: list[tuple[str, str, float, LWEdge, NucleotideMoiety]] = field(
        default_factory=list
    )
    metal_contacts: list[tuple[str, float]] = field(default_factory=list)

    @property
    def uid(self) -> str:
        return f"{self.atom.chain_id}:HOH{self.atom.resseq}"

    @property
    def short_label(self) -> str:
        return f"W{self.atom.resseq}"


@dataclass
class BasePair:
    """Detected base–base hydrogen-bonded pair."""

    nt1_uid: str
    nt2_uid: str
    edge1: LWEdge
    edge2: LWEdge
    orientation: str  # "cis" or "trans"
    is_canonical: bool
    is_wobble: bool
    hbond_count: int
    mean_distance: float
    c1_distance: float

    @property
    def lw_class(self) -> str:
        prefix = "c" if self.orientation == "cis" else "t"
        return f"{prefix}{self.edge1.value}{self.edge2.value}"


@dataclass
class GTetrad:
    """Planar cyclic 4-guanine Hoogsteen–WC G-quartet."""

    tier_index: int  # 1-based from 5' end or bottom to top
    nucleotide_uids: list[str]  # ordered cyclic G1 -> G2 -> G3 -> G4
    centroid: np.ndarray
    normal: np.ndarray
    planarity_rmsd: float
    channel_ions: list[str] = field(default_factory=list)


@dataclass
class Stem:
    """Helical stem segment for whole-RNA or duplex fold context."""

    name: str  # e.g., "P1", "P2", "Helix"
    pairs: list[tuple[str, str]]  # list of (nt1_uid, nt2_uid)
    rise_values: list[float] = field(default_factory=list)


@dataclass
class IntercalationSite:
    """Detected base-pair intercalation cavity."""

    lower_pair: tuple[str, str]
    upper_pair: tuple[str, str]
    step_rise: float
    ligand_ring_idx: int
    ligand_ring_label: str = ""


@dataclass
class Interaction:
    """Single detected interaction between ligand (or metal/water) and a nucleotide."""

    interaction_type: InteractionType
    ligand_atom: str
    ligand_atom_idx: int
    nt_uid: str
    nt_atom: str
    distance: float
    lw_edge: LWEdge = LWEdge.UNKNOWN
    moiety: NucleotideMoiety = NucleotideMoiety.BASE
    stacking_face: StackingFace = StackingFace.NONE
    stacking_angle: float | None = None
    stacking_offset: float | None = None
    stacking_height: float | None = None
    ligand_ring_idx: int | None = None
    mediator_uid: str | None = None  # Metal or Water UID for mediated interactions
    mediator_distance: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.interaction_type.value,
            "ligand_atom": self.ligand_atom,
            "nucleotide": self.nt_uid,
            "nucleotide_atom": self.nt_atom,
            "distance_A": round(float(self.distance), 2),
            "lw_edge": self.lw_edge.value,
            "moiety": self.moiety.value,
            "stacking_face": self.stacking_face.value,
            "stacking_angle_deg": (
                round(float(self.stacking_angle), 1)
                if self.stacking_angle is not None
                else None
            ),
            "stacking_height_A": (
                round(float(self.stacking_height), 2)
                if self.stacking_height is not None
                else None
            ),
            "mediator": self.mediator_uid,
            "notes": self.notes,
        }


@dataclass
class StackingSandwich:
    """Detected above + below pi-stacking sandwich around a planar ligand ring."""

    ligand_ring_idx: int
    ligand_ring_label: str
    above_nts: list[str]
    below_nts: list[str]


@dataclass
class AnalysisResult:
    """Complete structural analysis result for a nucleic acid–ligand complex."""

    pdb_id: str
    title: str
    source_path: str
    na_type: NucleicAcidType
    binding_mode: BindingMode
    assembly_used: str  # "asu" or "bio1"
    ligand: Ligand
    nucleotides: dict[str, Nucleotide]
    chain_order: dict[str, list[str]]  # chain_id -> ordered nt uids
    pocket_nt_uids: list[str]
    interactions: list[Interaction]
    metals: list[MetalIon]
    waters: list[WaterMolecule]
    base_pairs: list[BasePair]
    stems: list[Stem]
    g_tetrads: list[GTetrad]
    intercalation_sites: list[IntercalationSite]
    sandwiches: list[StackingSandwich]
    groove_preference: str = "pocket"  # "minor", "major", "intercalation", "tetrad", "pocket"
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ix in self.interactions:
            k = ix.interaction_type.value
            counts[k] = counts.get(k, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdb_id": self.pdb_id,
            "title": self.title,
            "nucleic_acid_type": self.na_type.value,
            "binding_mode": self.binding_mode.value,
            "assembly_used": self.assembly_used,
            "groove_preference": self.groove_preference,
            "ligand": {
                "uid": self.ligand.uid,
                "resname": self.ligand.resname,
                "num_heavy_atoms": len(self.ligand.atoms),
                "num_rings": len(self.ligand.rings),
                "smiles": self.ligand.smiles,
            },
            "pocket_nucleotides": [
                {
                    "uid": uid,
                    "label": self.nucleotides[uid].short_label,
                    "chain": self.nucleotides[uid].chain_id,
                    "base": self.nucleotides[uid].base_code,
                    "is_rna": self.nucleotides[uid].is_rna,
                    "has_o2_prime": self.nucleotides[uid].has_o2_prime,
                    "modification": self.nucleotides[uid].modification_tag,
                }
                for uid in self.pocket_nt_uids
            ],
            "summary_counts": self.summary_counts(),
            "metals": [
                {
                    "uid": m.uid,
                    "element": m.element,
                    "charge_label": m.charge_label,
                    "coordination_number": m.coordination_number,
                    "geometry": m.geometry,
                    "inner_ligand": [
                        {"atom": a, "distance_A": round(d, 2)} for a, d in m.inner_ligand_atoms
                    ],
                    "inner_na": [
                        {
                            "nt": nt,
                            "atom": at,
                            "distance_A": round(d, 2),
                            "lw_edge": e.value,
                        }
                        for nt, at, d, e in m.inner_na_atoms
                    ],
                    "outer_na_bridges": [
                        {
                            "water": w,
                            "nt": nt,
                            "atom": at,
                            "d_metal_w": round(dmw, 2),
                            "d_w_nt": round(dwn, 2),
                            "lw_edge": e.value,
                        }
                        for w, nt, at, dmw, dwn, e in m.outer_na_bridges
                    ],
                }
                for m in self.metals
            ],
            "g_tetrads": [
                {
                    "tier": t.tier_index,
                    "nucleotides": t.nucleotide_uids,
                    "planarity_rmsd_A": round(t.planarity_rmsd, 2),
                    "channel_ions": t.channel_ions,
                }
                for t in self.g_tetrads
            ],
            "intercalation_sites": [
                {
                    "lower_pair": list(s.lower_pair),
                    "upper_pair": list(s.upper_pair),
                    "step_rise_A": round(s.step_rise, 2),
                    "ligand_ring": s.ligand_ring_label,
                }
                for s in self.intercalation_sites
            ],
            "sandwiches": [
                {
                    "ring": s.ligand_ring_label,
                    "above": s.above_nts,
                    "below": s.below_nts,
                }
                for s in self.sandwiches
            ],
            "interactions": [ix.to_dict() for ix in self.interactions],
        }
