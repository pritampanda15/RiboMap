"""Pure-Python PDB and mmCIF parser with MODRES and biological assembly support."""

from __future__ import annotations

import gzip
import pathlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ribomap.models import Atom

# Canonical RNA and DNA residue names
RNA_RESNAMES = {"A", "G", "C", "U", "RA", "RG", "RC", "RU", "ADE", "GUA", "CYT", "URA", "I"}
DNA_RESNAMES = {"DA", "DG", "DC", "DT", "DI", "T"}

# Common modified RNA/DNA nucleotide codes -> (parent_base, is_rna, mod_tag)
MODIFIED_NUCLEOTIDES: dict[str, tuple[str, bool, str]] = {
    # Terminal / phosphorylated nucleotides
    "GTP": ("G", True, "5'-PPP"),
    "GDP": ("G", True, "5'-PP"),
    "GMP": ("G", True, "5'-P"),
    "ATP": ("A", True, "5'-PPP"),
    "CTP": ("C", True, "5'-PPP"),
    "UTP": ("U", True, "5'-PPP"),
    "CCC": ("C", True, "2',3'-cP"),
    "C2E": ("G", True, "c-di-GMP"),
    # 2'-O-methyl (2'-OMe)
    "A2M": ("A", True, "2'-OMe"),
    "OMG": ("G", True, "2'-OMe"),
    "OMC": ("C", True, "2'-OMe"),
    "OMU": ("U", True, "2'-OMe"),
    "M2G": ("G", True, "m²G"),
    "7MG": ("G", True, "m⁷G"),
    "1MA": ("A", True, "m¹A"),
    "6MA": ("A", True, "m⁶A"),
    "5MC": ("C", True, "m⁵C"),
    "5MU": ("U", True, "m⁵U"),
    "PSU": ("U", True, "Ψ"),
    "H2U": ("U", True, "D"),
    # 2'-Fluoro (2'-F)
    "2FA": ("A", True, "2'-F"),
    "2FG": ("G", True, "2'-F"),
    "2FC": ("C", True, "2'-F"),
    "2FU": ("U", True, "2'-F"),
    "UFT": ("U", True, "2'-F"),
    "CFL": ("C", True, "2'-F"),
    "GFL": ("G", True, "2'-F"),
    "AFL": ("A", True, "2'-F"),
    # Locked nucleic acids (LNA)
    "LCG": ("G", True, "LNA"),
    "LCA": ("A", True, "LNA"),
    "LCC": ("C", True, "LNA"),
    "LCT": ("T", False, "LNA"),
    "TLN": ("T", False, "LNA"),
    "GLN": ("G", True, "LNA"),
    # DNA modifications
    "5CM": ("C", False, "5mC"),
    "BRU": ("U", False, "5-BrU"),
    "5IU": ("U", False, "5-IU"),
    "8OG": ("G", False, "8-oxoG"),
    "DOC": ("C", False, "ddC"),
    "DDG": ("G", False, "ddG"),
    "2DT": ("T", False, "2'-OMe"),
}

# Waters and non-ligand crystallographic buffers / salts
WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O", "SOL"}
BUFFER_RESNAMES = {
    "SO4", "PO4", "GOL", "EDO", "PEG", "PGE", "MPD", "ACT", "ACY", "TRS",
    "MES", "HEP", "EPE", "CIT", "FMT", "DMS", "BME", "DTT", "CL", "BR",
    "IOD", "F", "NH4", "NO3", "CO3", "SCN", "CAC", "IPA", "EOH", "MOH",
    "ACE", "NME", "IMD", "TLA", "TAR", "SUC", "BCT", "UNX", "UNL",
}

# Supported metal ion residue names -> (element, charge_label)
METAL_RESNAMES: dict[str, tuple[str, str]] = {
    "MG": ("MG", "Mg²⁺"),
    "K": ("K", "K⁺"),
    "NA": ("NA", "Na⁺"),
    "MN": ("MN", "Mn²⁺"),
    "ZN": ("ZN", "Zn²⁺"),
    "CA": ("CA", "Ca²⁺"),
    "CO": ("CO", "Co²⁺"),
    "BA": ("BA", "Ba²⁺"),
    "SR": ("SR", "Sr²⁺"),
    "CS": ("CS", "Cs⁺"),
    "TL": ("TL", "Tl⁺"),
    "RB": ("RB", "Rb⁺"),
    "LI": ("LI", "Li⁺"),
    "CD": ("CD", "Cd²⁺"),
    "NI": ("NI", "Ni²⁺"),
    "CU": ("CU", "Cu²⁺"),
    "FE": ("FE", "Fe³⁺"),
    "FE2": ("FE", "Fe²⁺"),
    "PT": ("PT", "Pt²⁺"),
    "IRI": ("IR", "Ir³⁺"),
    "OS": ("OS", "Os³⁺"),
    "NCO": ("CO", "Co(NH₃)₆³⁺"),
    "CO3": ("CO", "Co(NH₃)₆³⁺"),
}

# Polyamines / crystallization additives that should rank below drug ligands when another ligand exists
SECONDARY_ADDITIVES = {"SPM", "SPD", "SPK", "PUT", "NCO", "HEX", "B3P"}


@dataclass
class BioTransform:
    """3x3 rotation + 3x1 translation from BIOMT / mmCIF assembly."""

    op_id: str
    chains: list[str]
    rotation: np.ndarray
    translation: np.ndarray

    @property
    def is_identity(self) -> bool:
        return bool(
            np.allclose(self.rotation, np.eye(3), atol=1e-4)
            and np.allclose(self.translation, np.zeros(3), atol=1e-4)
        )


@dataclass
class ParsedStructure:
    """Raw parsed structure prior to biological assembly expansion and interaction analysis."""

    pdb_id: str
    title: str
    source_path: str
    atoms: list[Atom] = field(default_factory=list)
    conect: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))
    modres: dict[tuple[str, str, int], str] = field(default_factory=dict)  # (chain, resname, resseq) -> std_resname
    bio1_transforms: list[BioTransform] = field(default_factory=list)


def _read_text(path: pathlib.Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    return path.read_text(encoding="utf-8", errors="replace")


def _infer_element(atom_name: str, elem_col: str, resname: str) -> str:
    elem = elem_col.strip().upper()
    if elem:
        # Clean trailing charge signs like "MG2+" -> "MG"
        elem = re.sub(r"[^A-Z]", "", elem)
        if elem:
            return elem
    if resname in METAL_RESNAMES:
        return METAL_RESNAMES[resname][0]
    cleaned = re.sub(r"[^A-Za-z]", "", atom_name).upper()
    if not cleaned:
        return "C"
    if len(cleaned) >= 2 and cleaned[:2] in {
        "MG", "NA", "CL", "BR", "ZN", "MN", "CA", "FE", "CU", "NI", "CO", "PT", "SE", "SI", "BA", "SR", "CS", "RB", "TL",
    }:
        return cleaned[:2]
    return cleaned[0]


def parse_pdb(path: pathlib.Path) -> ParsedStructure:
    """Parse a PDB (or .pdb.gz) file into a ParsedStructure."""
    text = _read_text(path)
    lines = text.splitlines()

    pdb_id = path.name.split(".")[0].upper()[:8]
    title_parts: list[str] = []
    modres: dict[tuple[str, str, int], str] = {}
    conect: dict[int, set[int]] = defaultdict(set)

    # Parse BIOMOLECULE 1 transforms
    in_bio1 = False
    bio1_chains: list[str] = []
    bio1_rows: dict[tuple[int, str], list[float]] = {}
    bio1_chain_map: dict[str, list[str]] = {}
    current_group = 0

    raw_atoms: list[Atom] = []
    seen_model = False

    for line in lines:
        rec = line[:6].strip()
        if rec == "HEADER" and len(line) >= 66:
            cand = line[62:66].strip()
            if cand:
                pdb_id = cand.upper()
        elif rec == "TITLE":
            title_parts.append(line[10:].strip())
        elif rec == "MODEL":
            if seen_model:
                break  # Only parse first NMR/multi-model frame
            seen_model = True
        elif rec == "ENDMDL":
            if seen_model:
                break
        elif rec == "MODRES" and len(line) >= 27:
            resn = line[12:15].strip().upper()
            ch = line[16].strip() or "A"
            try:
                resi = int(line[18:22].strip())
            except ValueError:
                continue
            std = line[24:27].strip().upper()
            modres[(ch, resn, resi)] = std
        elif rec == "REMARK" and line.startswith("REMARK 350"):
            content = line[10:].strip()
            if content.startswith("BIOMOLECULE:"):
                bio_num = content.split(":", 1)[1].strip()
                in_bio1 = bio_num == "1"
                if in_bio1:
                    bio1_chains = []
            elif in_bio1:
                if "APPLY THE FOLLOWING TO CHAINS:" in content or "AND CHAINS:" in content:
                    chain_str = content.split(":", 1)[1]
                    parsed_chains = [c.strip() for c in chain_str.split(",") if c.strip()]
                    if "APPLY THE FOLLOWING TO CHAINS:" in content:
                        current_group += 1
                        bio1_chains = parsed_chains
                    else:
                        bio1_chains.extend(parsed_chains)
                elif content.startswith("BIOMT"):
                    parts = content.split()
                    if len(parts) >= 6:
                        row = int(parts[0][-1]) - 1
                        op_id = f"{current_group}_{parts[1]}"
                        vals = [float(x) for x in parts[2:6]]
                        bio1_rows[(row, op_id)] = vals
                        bio1_chain_map[op_id] = list(bio1_chains)
        elif rec in ("ATOM", "HETATM") and len(line) >= 54:
            alt = line[16:17].strip()
            name = line[12:16].strip()
            resname = line[17:20].strip().upper()
            chain = line[21:22].strip() or "A"
            try:
                serial = int(line[6:11].strip())
                resseq = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            icode = line[26:27].strip()
            occ = 1.0
            bfac = 0.0
            if len(line) >= 60:
                try:
                    occ = float(line[54:60])
                except ValueError:
                    occ = 1.0
            if len(line) >= 66:
                try:
                    bfac = float(line[60:66])
                except ValueError:
                    bfac = 0.0
            elem_col = line[76:78] if len(line) >= 78 else ""
            element = _infer_element(name, elem_col, resname)
            if element == "H" or element == "D":
                continue
            raw_atoms.append(
                Atom(
                    serial=serial,
                    name=name,
                    resname=resname,
                    chain_id=chain,
                    resseq=resseq,
                    icode=icode,
                    coords=np.array([x, y, z], dtype=float),
                    element=element,
                    is_hetatm=(rec == "HETATM"),
                    occupancy=occ,
                    bfactor=bfac,
                    altloc=alt,
                )
            )
        elif rec == "CONECT" and len(line) >= 16:
            try:
                src = int(line[6:11].strip())
            except ValueError:
                continue
            for start in (11, 16, 21, 26):
                chunk = line[start : start + 5].strip()
                if chunk:
                    try:
                        dst = int(chunk)
                        if dst != src:
                            conect[src].add(dst)
                            conect[dst].add(src)
                    except ValueError:
                        pass

    atoms = _deduplicate_altlocs(raw_atoms)

    # Assemble BIOMT transforms
    op_ids = sorted({op_id for _, op_id in bio1_rows})
    transforms: list[BioTransform] = []
    for op_id in op_ids:
        if all((r, op_id) in bio1_rows for r in (0, 1, 2)):
            mat = np.array([bio1_rows[(r, op_id)] for r in (0, 1, 2)], dtype=float)
            transforms.append(
                BioTransform(
                    op_id=op_id,
                    chains=bio1_chain_map.get(op_id, []),
                    rotation=mat[:, :3],
                    translation=mat[:, 3],
                )
            )

    title = " ".join(title_parts).strip()
    title = re.sub(r"\s+", " ", title)
    return ParsedStructure(
        pdb_id=pdb_id,
        title=title or pdb_id,
        source_path=str(path),
        atoms=atoms,
        conect=conect,
        modres=modres,
        bio1_transforms=transforms,
    )


def _tokenize_cif_line(line: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        if line[i] in ("'", '"'):
            quote = line[i]
            i += 1
            start = i
            while i < n and not (
                line[i] == quote and (i + 1 == n or line[i + 1].isspace())
            ):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def parse_mmcif(path: pathlib.Path) -> ParsedStructure:
    """Parse an mmCIF (.cif, .mmcif, .cif.gz) file into a ParsedStructure."""
    text = _read_text(path)
    lines = text.splitlines()

    pdb_id = path.name.split(".")[0].upper()[:8]
    title = ""
    raw_atoms: list[Atom] = []
    modres: dict[tuple[str, str, int], str] = {}
    oper_mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    asm1_ops: list[tuple[list[str], list[str]]] = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        if line.startswith("data_"):
            cand = line[5:].strip()
            if cand:
                pdb_id = cand.upper()[:8]
            i += 1
            continue
        if line.startswith("_struct.title"):
            toks = _tokenize_cif_line(line)
            if len(toks) >= 2:
                title = toks[1]
            elif i + 1 < n:
                nxt = lines[i + 1].strip()
                if nxt.startswith(";"):
                    buf = [nxt[1:]]
                    i += 2
                    while i < n and not lines[i].startswith(";"):
                        buf.append(lines[i].strip())
                        i += 1
                    title = " ".join(buf).strip()
                else:
                    toks2 = _tokenize_cif_line(nxt)
                    if toks2:
                        title = toks2[0]
            i += 1
            continue
        if line == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip().split()[0])
                i += 1
            if not cols:
                continue
            prefix = cols[0].split(".")[0]
            col_idx = {c: idx for idx, c in enumerate(cols)}
            # Collect loop rows
            rows: list[list[str]] = []
            buf_tokens: list[str] = []
            while i < n:
                cur = lines[i]
                stripped = cur.strip()
                if (
                    not stripped
                    or stripped.startswith("#")
                    or stripped == "loop_"
                    or stripped.startswith("_")
                    or stripped.startswith("data_")
                ):
                    if stripped.startswith("#"):
                        i += 1
                        continue
                    break
                if cur.startswith(";"):
                    text_block = [cur[1:]]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        text_block.append(lines[i].rstrip())
                        i += 1
                    buf_tokens.append(" ".join(text_block).strip())
                    i += 1
                else:
                    buf_tokens.extend(_tokenize_cif_line(cur))
                    i += 1
                while len(buf_tokens) >= len(cols):
                    rows.append(buf_tokens[: len(cols)])
                    buf_tokens = buf_tokens[len(cols) :]

            if prefix == "_atom_site":
                c_group = col_idx.get("_atom_site.group_PDB")
                c_id = col_idx.get("_atom_site.id")
                c_elem = col_idx.get("_atom_site.type_symbol")
                c_atom = col_idx.get("_atom_site.auth_atom_id", col_idx.get("_atom_site.label_atom_id"))
                c_alt = col_idx.get("_atom_site.label_alt_id")
                c_comp = col_idx.get("_atom_site.auth_comp_id", col_idx.get("_atom_site.label_comp_id"))
                c_asym = col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id"))
                c_seq = col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id"))
                c_ins = col_idx.get("_atom_site.pdbx_PDB_ins_code")
                c_x = col_idx.get("_atom_site.Cartn_x")
                c_y = col_idx.get("_atom_site.Cartn_y")
                c_z = col_idx.get("_atom_site.Cartn_z")
                c_occ = col_idx.get("_atom_site.occupancy")
                c_bfac = col_idx.get("_atom_site.B_iso_or_equiv")
                c_model = col_idx.get("_atom_site.pdbx_PDB_model_num")

                first_model: str | None = None
                for row in rows:
                    if c_model is not None:
                        m = row[c_model]
                        if first_model is None:
                            first_model = m
                        elif m != first_model:
                            continue
                    if None in (c_atom, c_comp, c_asym, c_seq, c_x, c_y, c_z):
                        continue
                    elem = (row[c_elem] if c_elem is not None else "").upper()
                    name = row[c_atom]
                    resname = row[c_comp].upper()
                    element = _infer_element(name, elem if elem not in (".", "?") else "", resname)
                    if element in ("H", "D"):
                        continue
                    try:
                        serial = int(row[c_id]) if c_id is not None else len(raw_atoms) + 1
                        resseq = int(row[c_seq])
                        coords = np.array(
                            [float(row[c_x]), float(row[c_y]), float(row[c_z])], dtype=float
                        )
                    except ValueError:
                        continue
                    alt = row[c_alt] if c_alt is not None else ""
                    if alt in (".", "?"):
                        alt = ""
                    icode = row[c_ins] if c_ins is not None else ""
                    if icode in (".", "?"):
                        icode = ""
                    occ = 1.0
                    if c_occ is not None and row[c_occ] not in (".", "?"):
                        try:
                            occ = float(row[c_occ])
                        except ValueError:
                            occ = 1.0
                    bfac = 0.0
                    if c_bfac is not None and row[c_bfac] not in (".", "?"):
                        try:
                            bfac = float(row[c_bfac])
                        except ValueError:
                            bfac = 0.0
                    is_het = (row[c_group] == "HETATM") if c_group is not None else False
                    raw_atoms.append(
                        Atom(
                            serial=serial,
                            name=name,
                            resname=resname,
                            chain_id=row[c_asym],
                            resseq=resseq,
                            icode=icode,
                            coords=coords,
                            element=element,
                            is_hetatm=is_het,
                            occupancy=occ,
                            bfactor=bfac,
                            altloc=alt,
                        )
                    )
            elif prefix == "_pdbx_struct_mod_residue":
                c_asym = col_idx.get("_pdbx_struct_mod_residue.auth_asym_id", col_idx.get("_pdbx_struct_mod_residue.label_asym_id"))
                c_comp = col_idx.get("_pdbx_struct_mod_residue.auth_comp_id", col_idx.get("_pdbx_struct_mod_residue.label_comp_id"))
                c_seq = col_idx.get("_pdbx_struct_mod_residue.auth_seq_id", col_idx.get("_pdbx_struct_mod_residue.label_seq_id"))
                c_par = col_idx.get("_pdbx_struct_mod_residue.parent_comp_id")
                if None not in (c_asym, c_comp, c_seq, c_par):
                    for row in rows:
                        try:
                            modres[(row[c_asym], row[c_comp].upper(), int(row[c_seq]))] = row[c_par].upper()
                        except ValueError:
                            continue
            elif prefix == "_pdbx_struct_oper_list":
                c_id = col_idx.get("_pdbx_struct_oper_list.id")
                if c_id is not None:
                    for row in rows:
                        try:
                            rot = np.array(
                                [
                                    [float(row[col_idx[f"_pdbx_struct_oper_list.matrix[{r}][{c}]"]]) for c in (1, 2, 3)]
                                    for r in (1, 2, 3)
                                ],
                                dtype=float,
                            )
                            trans = np.array(
                                [float(row[col_idx[f"_pdbx_struct_oper_list.vector[{r}]"]]) for r in (1, 2, 3)],
                                dtype=float,
                            )
                            oper_mats[row[c_id]] = (rot, trans)
                        except (KeyError, ValueError):
                            continue
            elif prefix == "_pdbx_struct_assembly_gen":
                c_aid = col_idx.get("_pdbx_struct_assembly_gen.assembly_id")
                c_expr = col_idx.get("_pdbx_struct_assembly_gen.oper_expression")
                c_asym = col_idx.get("_pdbx_struct_assembly_gen.asym_id_list")
                if None not in (c_aid, c_expr, c_asym):
                    for row in rows:
                        if row[c_aid] == "1":
                            ops = re.findall(r"[A-Za-z0-9]+", row[c_expr])
                            chains = [c.strip() for c in row[c_asym].split(",") if c.strip()]
                            asm1_ops.append((ops, chains))
            continue
        i += 1

    transforms: list[BioTransform] = []
    for ops, chains in asm1_ops:
        for op_id in ops:
            if op_id in oper_mats:
                rot, trans = oper_mats[op_id]
                transforms.append(BioTransform(op_id=op_id, chains=chains, rotation=rot, translation=trans))

    atoms = _deduplicate_altlocs(raw_atoms)
    return ParsedStructure(
        pdb_id=pdb_id,
        title=title or pdb_id,
        source_path=str(path),
        atoms=atoms,
        modres=modres,
        bio1_transforms=transforms,
    )


def _deduplicate_altlocs(atoms: list[Atom]) -> list[Atom]:
    """Keep the primary conformation (highest occupancy, preferring '' or 'A')."""
    best: dict[tuple[str, int, str, str, str], Atom] = {}
    order: list[tuple[str, int, str, str, str]] = []
    for atom in atoms:
        key = (atom.chain_id, atom.resseq, atom.icode, atom.resname, atom.name)
        if key not in best:
            best[key] = atom
            order.append(key)
        else:
            prev = best[key]
            prev_rank = (prev.occupancy, prev.altloc in ("", "A", "1"))
            cur_rank = (atom.occupancy, atom.altloc in ("", "A", "1"))
            if cur_rank > prev_rank:
                best[key] = atom
    return [best[k] for k in order]


def parse_structure(path: str | pathlib.Path) -> ParsedStructure:
    """Auto-detect PDB vs mmCIF format and parse structure file."""
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Structure file not found: {p}")
    lower = p.name.lower()
    if lower.endswith((".cif", ".mmcif", ".cif.gz", ".mmcif.gz")):
        return parse_mmcif(p)
    return parse_pdb(p)


def apply_bio1_assembly(struct: ParsedStructure) -> list[Atom]:
    """Expand structure atoms using BIOMOLECULE 1 symmetry operations."""
    non_identity = [t for t in struct.bio1_transforms if not t.is_identity]
    if not non_identity:
        return list(struct.atoms)

    expanded: list[Atom] = list(struct.atoms)
    max_serial = max((a.serial for a in struct.atoms), default=0)

    # Generate symmetry copies with '*' suffix on chain ID
    for idx, tr in enumerate(non_identity, start=1):
        suffix = "*" if idx == 1 else f"*{idx}"
        target_chains = set(tr.chains)
        for atom in struct.atoms:
            if target_chains and atom.chain_id not in target_chains:
                continue
            max_serial += 1
            new_coords = tr.rotation @ atom.coords + tr.translation
            expanded.append(
                Atom(
                    serial=max_serial,
                    name=atom.name,
                    resname=atom.resname,
                    chain_id=f"{atom.chain_id}{suffix}",
                    resseq=atom.resseq,
                    icode=atom.icode,
                    coords=new_coords,
                    element=atom.element,
                    is_hetatm=atom.is_hetatm,
                    occupancy=atom.occupancy,
                    bfactor=atom.bfactor,
                    altloc=atom.altloc,
                    symmetry_mate=True,
                )
            )
    return expanded
