"""Publication-grade PandaMap-compatible color schemes (ColorBrewer / Nature / Okabe–Ito).

Also supports loading custom PandaMap-format JSON palettes via `get_theme("path/to/colors.json")`.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ColorTheme:
    """Complete scientific publication color and ink specification for RiboMap figures."""

    name: str
    is_dark: bool
    # Paper & Ink foundation
    canvas_bg: str
    panel_bg: str
    panel_border: str
    card_bg: str
    text_primary: str
    text_secondary: str
    text_muted: str
    pill_bg: str
    # Nucleotide base whisper-pastel fills, unified refined strokes, and crisp ink labels
    base_fill: dict[str, str]
    base_stroke: dict[str, str]
    base_text: dict[str, str]
    # 3-part tile badges: sugar 2'-OH / 2'-H, phosphate PO4-, C5-methyl
    sugar_2oh_active_fill: str
    sugar_2oh_active_stroke: str
    sugar_2oh_passive_fill: str
    sugar_2oh_passive_stroke: str
    sugar_2h_fill: str
    sugar_2h_stroke: str
    phosphate_active_fill: str
    phosphate_active_stroke: str
    phosphate_passive_fill: str
    phosphate_passive_stroke: str
    c5_methyl_fill: str
    c5_methyl_stroke: str
    # Scientific interaction vector inks
    hbond_color: str
    stacking_above_color: str
    stacking_below_color: str
    metal_inner_color: str
    metal_outer_color: str
    water_bridge_color: str
    covalent_metal_color: str
    electrostatic_color: str
    halogen_color: str
    hydrophobic_color: str
    ch_o_color: str
    # Metal & water node fills/strokes
    metal_colors: dict[str, tuple[str, str]]  # elem -> (fill, stroke)
    water_fill: str
    water_stroke: str
    # Chemical ligand drawing inks
    ligand_bond: str
    ligand_ring_highlight: str
    atom_colors: dict[str, str]
    # Structural overlays
    backbone_arc: str
    pocket_fill: str
    pocket_stroke: str
    g_quartet_stroke: str
    g_quartet_fill: str
    # Fold context accents
    fold_stem_fill: str
    fold_stem_stroke: str
    fold_contact_fill: str
    fold_contact_stroke: str
    fold_ligand_fill: str
    fold_ligand_stroke: str


THEMES: dict[str, ColorTheme] = {
    # -------------------------------------------------------------------------
    # DEFAULT: PandaMap Classic Scientific (ColorBrewer PRGn / RdBu / BrBG)
    # Matches PandaMap's exact reference palette (#1b7837, #2166ac, #b2182b,
    # #fff7bc, #deebf7, #222222 ink on pure #ffffff paper).
    # -------------------------------------------------------------------------
    "default": ColorTheme(
        name="default",
        is_dark=False,
        canvas_bg="#FFFFFF",
        panel_bg="#FFFFFF",
        panel_border="#D4D8DF",
        card_bg="#FAFAFB",
        text_primary="#1E1E1E",
        text_secondary="#3B3F46",
        text_muted="#666C75",
        pill_bg="#FFFFFF",
        base_fill={
            "G": "#E5F5E0",  # ColorBrewer Greens-2 (whisper sage)
            "A": "#FFF7BC",  # ColorBrewer YlOrBr-2 (whisper buttercream, PandaMap exact)
            "C": "#DEEBF7",  # ColorBrewer Blues-2 (whisper ice blue, PandaMap exact)
            "U": "#F2E5F5",  # ColorBrewer PRGn-2 (whisper dusty lilac)
            "T": "#F2E5F5",
            "N": "#F2F3F5",
        },
        base_stroke={
            "G": "#36453B",
            "A": "#4A4330",
            "C": "#314254",
            "U": "#47374C",
            "T": "#47374C",
            "N": "#4A4E54",
        },
        base_text={
            "G": "#1A1A1A",
            "A": "#1A1A1A",
            "C": "#1A1A1A",
            "U": "#1A1A1A",
            "T": "#1A1A1A",
            "N": "#1A1A1A",
        },
        sugar_2oh_active_fill="#1B7837",
        sugar_2oh_active_stroke="#114D24",
        sugar_2oh_passive_fill="#EBF6E8",
        sugar_2oh_passive_stroke="#6E9E75",
        sugar_2h_fill="#F1F2F4",
        sugar_2h_stroke="#9EA4AE",
        phosphate_active_fill="#B35806",
        phosphate_active_stroke="#7F3B08",
        phosphate_passive_fill="#F1F2F4",
        phosphate_passive_stroke="#9EA4AE",
        c5_methyl_fill="#F6E8C3",
        c5_methyl_stroke="#8C510A",
        hbond_color="#1B7837",          # PandaMap exact H-bond forest green
        stacking_above_color="#3B4992", # NPG muted editorial indigo
        stacking_below_color="#2B83BA", # ColorBrewer muted slate-cerulean
        metal_inner_color="#762A83",    # ColorBrewer PRGn muted plum
        metal_outer_color="#9970AB",    # ColorBrewer PRGn soft lavender-plum
        water_bridge_color="#2166AC",   # PandaMap exact Prussian water blue
        covalent_metal_color="#B2182B", # ColorBrewer RdBu oxblood red
        electrostatic_color="#B35806",  # ColorBrewer PuOr burnt sienna
        halogen_color="#542788",        # ColorBrewer PuOr deep violet
        hydrophobic_color="#8C510A",    # ColorBrewer BrBG warm umber
        ch_o_color="#5E6570",           # Quiet graphite
        metal_colors={
            "MG": ("#F4ECF7", "#762A83"),
            "K": ("#EBF3FA", "#2166AC"),
            "NA": ("#FDF3E4", "#B35806"),
            "MN": ("#F9EAF2", "#980043"),
            "ZN": ("#EDF0F8", "#3B4992"),
            "CA": ("#EBF6E8", "#1B7837"),
            "PT": ("#FBEAEA", "#B2182B"),
            "CO": ("#F2ECF7", "#542788"),
        },
        water_fill="#EDF4FB",
        water_stroke="#2166AC",
        ligand_bond="#222222",          # PandaMap exact print ink
        ligand_ring_highlight="#F1F4FA",
        atom_colors={
            "C": "#222222",
            "N": "#2166AC",             # PandaMap exact Prussian N
            "O": "#B2182B",             # PandaMap exact carmine O
            "P": "#BF5B17",             # ColorBrewer Accent ochre P
            "S": "#8C6D1F",             # Antique ochre S
            "F": "#1B7837",
            "CL": "#1B7837",
            "BR": "#8C510A",
            "I": "#542788",
            "PT": "#B2182B",
        },
        backbone_arc="#9AA2AD",
        pocket_fill="#F9FAFB",
        pocket_stroke="#CDD3DC",
        g_quartet_stroke="#4D7E5D",
        g_quartet_fill="#F3F9F2",
        fold_stem_fill="#FFFFFF",
        fold_stem_stroke="#666C75",
        fold_contact_fill="#FFF7BC",
        fold_contact_stroke="#B35806",
        fold_ligand_fill="#EDF1F9",
        fold_ligand_stroke="#3B4992",
    ),
    # -------------------------------------------------------------------------
    # PUBLICATION / NATURE: Strict Nature_Figure_SKILL.md NPG Palette
    # Exact approved hexes ONLY + their light white-tinted fills:
    #   NPG Red:     #E64B35   NPG Blue:   #4DBBD5   NPG Teal:   #00A087
    #   NPG Navy:    #3C5488   NPG Orange: #F39B7F   Charcoal:   #424242
    #   Alt Charcoal:#3D1B24   Background: #FFFFFF
    # -------------------------------------------------------------------------
    "publication": ColorTheme(
        name="publication",
        is_dark=False,
        canvas_bg="#FFFFFF",
        panel_bg="#FFFFFF",
        panel_border="#D5D5D5",
        card_bg="#F7F7F7",
        text_primary="#424242",
        text_secondary="#424242",
        text_muted="#6E6E6E",
        pill_bg="#FFFFFF",
        # Soft flat tints strictly derived from the 5 approved NPG colors
        base_fill={
            "G": "#E6F5F2",  # Tint of NPG Teal (#00A087)
            "A": "#FEF3EF",  # Tint of NPG Orange (#F39B7F)
            "C": "#ECF7FA",  # Tint of NPG Blue (#4DBBD5)
            "U": "#ECEFF5",  # Tint of NPG Navy (#3C5488)
            "T": "#ECEFF5",
            "N": "#F4F4F4",
        },
        base_stroke={
            "G": "#424242",
            "A": "#424242",
            "C": "#424242",
            "U": "#424242",
            "T": "#424242",
            "N": "#424242",
        },
        base_text={
            "G": "#424242",
            "A": "#424242",
            "C": "#424242",
            "U": "#424242",
            "T": "#424242",
            "N": "#424242",
        },
        sugar_2oh_active_fill="#00A087",   # NPG Teal
        sugar_2oh_active_stroke="#424242",
        sugar_2oh_passive_fill="#E6F5F2",
        sugar_2oh_passive_stroke="#00A087",
        sugar_2h_fill="#F2F2F2",
        sugar_2h_stroke="#A0A0A0",
        phosphate_active_fill="#E64B35",   # NPG Red (emphasis)
        phosphate_active_stroke="#3D1B24",
        phosphate_passive_fill="#F2F2F2",
        phosphate_passive_stroke="#A0A0A0",
        c5_methyl_fill="#FEF3EF",
        c5_methyl_stroke="#F39B7F",        # NPG Orange
        hbond_color="#00A087",             # NPG Teal
        stacking_above_color="#3C5488",    # NPG Navy
        stacking_below_color="#4DBBD5",    # NPG Blue
        metal_inner_color="#3D1B24",       # NPG Alt Dark Charcoal
        metal_outer_color="#3C5488",       # NPG Navy
        water_bridge_color="#4DBBD5",      # NPG Blue
        covalent_metal_color="#E64B35",    # NPG Red
        electrostatic_color="#F39B7F",     # NPG Orange
        halogen_color="#3C5488",           # NPG Navy
        hydrophobic_color="#F39B7F",       # NPG Orange
        ch_o_color="#424242",              # Charcoal
        metal_colors={
            "MG": ("#F2ECEE", "#3D1B24"),
            "K": ("#ECF7FA", "#3C5488"),
            "NA": ("#FEF3EF", "#E64B35"),
            "MN": ("#F2ECEE", "#3D1B24"),
            "ZN": ("#ECEFF5", "#3C5488"),
            "CA": ("#E6F5F2", "#00A087"),
            "PT": ("#FDEEEB", "#E64B35"),
            "CO": ("#ECEFF5", "#3C5488"),
        },
        water_fill="#ECF7FA",
        water_stroke="#4DBBD5",
        ligand_bond="#424242",             # Charcoal
        ligand_ring_highlight="#ECEFF5",
        atom_colors={
            "C": "#424242",
            "N": "#3C5488",                # NPG Navy
            "O": "#E64B35",                # NPG Red
            "P": "#3D1B24",                # Alt Charcoal
            "S": "#F39B7F",                # NPG Orange
            "F": "#00A087",                # NPG Teal
            "CL": "#00A087",
            "BR": "#E64B35",
            "I": "#3C5488",
            "PT": "#E64B35",
        },
        backbone_arc="#9E9E9E",
        pocket_fill="#FAFAFA",
        pocket_stroke="#D0D0D0",
        g_quartet_stroke="#00A087",
        g_quartet_fill="#F3FAF8",
        fold_stem_fill="#FFFFFF",
        fold_stem_stroke="#424242",
        fold_contact_fill="#FEF3EF",
        fold_contact_stroke="#E64B35",
        fold_ligand_fill="#ECEFF5",
        fold_ligand_stroke="#3C5488",
    ),
    # -------------------------------------------------------------------------
    # COLORBLIND: Strict Okabe–Ito Palette (PandaMap colorblind)
    # -------------------------------------------------------------------------
    "colorblind": ColorTheme(
        name="colorblind",
        is_dark=False,
        canvas_bg="#FFFFFF",
        panel_bg="#FFFFFF",
        panel_border="#D4D8DF",
        card_bg="#FAFAFB",
        text_primary="#1E1E1E",
        text_secondary="#3B3F46",
        text_muted="#666C75",
        pill_bg="#FFFFFF",
        base_fill={
            "G": "#E8F4FA",  # Whisper Okabe-Ito sky
            "A": "#FDF4DF",  # Whisper Okabe-Ito amber
            "C": "#E6F4EF",  # Whisper Okabe-Ito bluish-green
            "U": "#F8EEF4",  # Whisper Okabe-Ito reddish-purple
            "T": "#F8EEF4",
            "N": "#F2F3F5",
        },
        base_stroke={
            "G": "#2E3A44",
            "A": "#423A2B",
            "C": "#2A3F38",
            "U": "#44323D",
            "T": "#44323D",
            "N": "#444444",
        },
        base_text={
            "G": "#1A1A1A",
            "A": "#1A1A1A",
            "C": "#1A1A1A",
            "U": "#1A1A1A",
            "T": "#1A1A1A",
            "N": "#1A1A1A",
        },
        sugar_2oh_active_fill="#009E73",
        sugar_2oh_active_stroke="#00664B",
        sugar_2oh_passive_fill="#E6F4EF",
        sugar_2oh_passive_stroke="#4D9E86",
        sugar_2h_fill="#F1F2F4",
        sugar_2h_stroke="#9EA4AE",
        phosphate_active_fill="#D55E00",
        phosphate_active_stroke="#8F3F00",
        phosphate_passive_fill="#F1F2F4",
        phosphate_passive_stroke="#9EA4AE",
        c5_methyl_fill="#FDF1D4",
        c5_methyl_stroke="#B87E00",
        hbond_color="#009E73",           # Okabe-Ito bluish green
        stacking_above_color="#0072B2",  # Okabe-Ito deep blue
        stacking_below_color="#56B4E9",  # Okabe-Ito sky blue
        metal_inner_color="#CC79A7",     # Okabe-Ito reddish purple
        metal_outer_color="#B3628E",
        water_bridge_color="#0072B2",
        covalent_metal_color="#D55E00",  # Okabe-Ito vermilion
        electrostatic_color="#D55E00",
        halogen_color="#CC79A7",
        hydrophobic_color="#C98A00",     # Darkened Okabe-Ito orange for print legibility
        ch_o_color="#595959",
        metal_colors={
            "MG": ("#F8EEF4", "#AA4C82"),
            "K": ("#E8F3FA", "#0072B2"),
            "NA": ("#FDF4DF", "#C98A00"),
            "MN": ("#F8EEF4", "#AA4C82"),
            "ZN": ("#E8F3FA", "#0072B2"),
            "CA": ("#E6F4EF", "#009E73"),
            "PT": ("#FCEEE6", "#D55E00"),
            "CO": ("#F8EEF4", "#AA4C82"),
        },
        water_fill="#EDF6FC",
        water_stroke="#0072B2",
        ligand_bond="#222222",
        ligand_ring_highlight="#EFF6FB",
        atom_colors={
            "C": "#222222",
            "N": "#0072B2",
            "O": "#D55E00",
            "P": "#C98A00",
            "S": "#8F6500",
            "F": "#009E73",
            "CL": "#009E73",
            "BR": "#D55E00",
            "I": "#AA4C82",
            "PT": "#D55E00",
        },
        backbone_arc="#9AA2AD",
        pocket_fill="#F9FAFB",
        pocket_stroke="#CDD3DC",
        g_quartet_stroke="#0072B2",
        g_quartet_fill="#F2F8FC",
        fold_stem_fill="#FFFFFF",
        fold_stem_stroke="#666C75",
        fold_contact_fill="#FDF4DF",
        fold_contact_stroke="#D55E00",
        fold_ligand_fill="#EAF4FA",
        fold_ligand_stroke="#0072B2",
    ),
    # -------------------------------------------------------------------------
    # MONOCHROME: Pure Journal Black-and-White Print
    # -------------------------------------------------------------------------
    "monochrome": ColorTheme(
        name="monochrome",
        is_dark=False,
        canvas_bg="#FFFFFF",
        panel_bg="#FFFFFF",
        panel_border="#BDBDBD",
        card_bg="#F8F8F8",
        text_primary="#111111",
        text_secondary="#333333",
        text_muted="#666666",
        pill_bg="#FFFFFF",
        base_fill={
            "G": "#F2F2F2",
            "A": "#FFFFFF",
            "C": "#E8E8E8",
            "U": "#F7F7F7",
            "T": "#F7F7F7",
            "N": "#F2F2F2",
        },
        base_stroke={
            "G": "#222222",
            "A": "#222222",
            "C": "#222222",
            "U": "#222222",
            "T": "#222222",
            "N": "#222222",
        },
        base_text={
            "G": "#111111",
            "A": "#111111",
            "C": "#111111",
            "U": "#111111",
            "T": "#111111",
            "N": "#111111",
        },
        sugar_2oh_active_fill="#222222",
        sugar_2oh_active_stroke="#000000",
        sugar_2oh_passive_fill="#ECECEC",
        sugar_2oh_passive_stroke="#666666",
        sugar_2h_fill="#F5F5F5",
        sugar_2h_stroke="#A6A6A6",
        phosphate_active_fill="#333333",
        phosphate_active_stroke="#000000",
        phosphate_passive_fill="#F0F0F0",
        phosphate_passive_stroke="#A6A6A6",
        c5_methyl_fill="#EAEAEA",
        c5_methyl_stroke="#444444",
        hbond_color="#1A1A1A",
        stacking_above_color="#1A1A1A",
        stacking_below_color="#666666",
        metal_inner_color="#1A1A1A",
        metal_outer_color="#555555",
        water_bridge_color="#4D4D4D",
        covalent_metal_color="#000000",
        electrostatic_color="#333333",
        halogen_color="#333333",
        hydrophobic_color="#666666",
        ch_o_color="#737373",
        metal_colors={
            "MG": ("#EBEBEB", "#1A1A1A"),
            "K": ("#F2F2F2", "#1A1A1A"),
            "NA": ("#EBEBEB", "#333333"),
            "MN": ("#EBEBEB", "#1A1A1A"),
            "ZN": ("#EBEBEB", "#1A1A1A"),
            "CA": ("#F2F2F2", "#1A1A1A"),
            "PT": ("#DCDCDC", "#000000"),
            "CO": ("#EBEBEB", "#1A1A1A"),
        },
        water_fill="#F5F5F5",
        water_stroke="#444444",
        ligand_bond="#111111",
        ligand_ring_highlight="#F2F2F2",
        atom_colors={
            "C": "#111111",
            "N": "#111111",
            "O": "#111111",
            "P": "#111111",
            "S": "#333333",
            "F": "#333333",
            "CL": "#333333",
            "BR": "#333333",
            "I": "#333333",
            "PT": "#000000",
        },
        backbone_arc="#9E9E9E",
        pocket_fill="#FAFAFA",
        pocket_stroke="#CCCCCC",
        g_quartet_stroke="#444444",
        g_quartet_fill="#F4F4F4",
        fold_stem_fill="#FFFFFF",
        fold_stem_stroke="#555555",
        fold_contact_fill="#DCDCDC",
        fold_contact_stroke="#111111",
        fold_ligand_fill="#EBEBEB",
        fold_ligand_stroke="#111111",
    ),
    # -------------------------------------------------------------------------
    # DARK: Restrained Academic Keynote Dark (Muted Mineral Inks, Zero Neon)
    # -------------------------------------------------------------------------
    "dark": ColorTheme(
        name="dark",
        is_dark=True,
        canvas_bg="#14171D",
        panel_bg="#181C24",
        panel_border="#2E3542",
        card_bg="#1C212B",
        text_primary="#ECEFF4",
        text_secondary="#C8D0DC",
        text_muted="#8A94A6",
        pill_bg="#181C24",
        base_fill={
            "G": "#1E2B26",
            "A": "#2C271E",
            "C": "#1E2733",
            "U": "#2A2230",
            "T": "#2A2230",
            "N": "#222730",
        },
        base_stroke={
            "G": "#68897A",
            "A": "#998863",
            "C": "#6A829E",
            "U": "#8E759C",
            "T": "#8E759C",
            "N": "#6E7685",
        },
        base_text={
            "G": "#E2ECE7",
            "A": "#F2EAD8",
            "C": "#E0EAF5",
            "U": "#ECE3F2",
            "T": "#ECE3F2",
            "N": "#E2E6EC",
        },
        sugar_2oh_active_fill="#4E9A75",
        sugar_2oh_active_stroke="#8CC7AA",
        sugar_2oh_passive_fill="#22312B",
        sugar_2oh_passive_stroke="#5E8572",
        sugar_2h_fill="#232832",
        sugar_2h_stroke="#5A6373",
        phosphate_active_fill="#C97A40",
        phosphate_active_stroke="#E5A97A",
        phosphate_passive_fill="#232832",
        phosphate_passive_stroke="#5A6373",
        c5_methyl_fill="#332B1E",
        c5_methyl_stroke="#C29B59",
        hbond_color="#66B28B",
        stacking_above_color="#899BD1",
        stacking_below_color="#67A9CF",
        metal_inner_color="#B388C7",
        metal_outer_color="#9D7CB0",
        water_bridge_color="#6BAED6",
        covalent_metal_color="#D6606D",
        electrostatic_color="#D98A4E",
        halogen_color="#A889C4",
        hydrophobic_color="#C9A25B",
        ch_o_color="#8A94A6",
        metal_colors={
            "MG": ("#292032", "#B388C7"),
            "K": ("#1D2938", "#6BAED6"),
            "NA": ("#2E251B", "#D98A4E"),
            "MN": ("#301F2B", "#C97A9E"),
            "ZN": ("#212536", "#899BD1"),
            "CA": ("#1E2D26", "#66B28B"),
            "PT": ("#331E22", "#D6606D"),
            "CO": ("#272033", "#A889C4"),
        },
        water_fill="#1D2A38",
        water_stroke="#6BAED6",
        ligand_bond="#DCE1E8",
        ligand_ring_highlight="#222938",
        atom_colors={
            "C": "#DCE1E8",
            "N": "#79AEE0",
            "O": "#DF6B6B",
            "P": "#E09153",
            "S": "#D4B25E",
            "F": "#66B28B",
            "CL": "#66B28B",
            "BR": "#D98A4E",
            "I": "#B388C7",
            "PT": "#DF6B6B",
        },
        backbone_arc="#555E6E",
        pocket_fill="#1B2029",
        pocket_stroke="#303846",
        g_quartet_stroke="#5E8C76",
        g_quartet_fill="#1C2824",
        fold_stem_fill="#1E242E",
        fold_stem_stroke="#6E7787",
        fold_contact_fill="#31291D",
        fold_contact_stroke="#D98A4E",
        fold_ligand_fill="#22283A",
        fold_ligand_stroke="#899BD1",
    ),
}


def load_custom_theme(json_path: str | pathlib.Path, base: str = "default") -> ColorTheme:
    """Load a PandaMap-compatible JSON color scheme override on top of a base theme.

    Supports PandaMap JSON keys: `colours`, `atom_colours`, `residue_fills`, `ink`, `paper`.
    """
    data = json.loads(pathlib.Path(json_path).read_text(encoding="utf-8"))
    t = THEMES[base]

    colours = data.get("colours", data.get("colors", {}))
    atom_colours = dict(t.atom_colors)
    atom_colours.update({k.upper(): v for k, v in data.get("atom_colours", data.get("atom_colors", {})).items()})
    base_fill = dict(t.base_fill)
    for k, v in data.get("base_fills", data.get("residue_fills", {})).items():
        if k.upper() in base_fill:
            base_fill[k.upper()] = v

    ink = data.get("ink", t.ligand_bond)
    paper = data.get("paper", t.canvas_bg)

    return replace(
        t,
        name=pathlib.Path(json_path).stem,
        canvas_bg=paper,
        panel_bg=paper,
        pill_bg=paper,
        text_primary=ink,
        ligand_bond=ink,
        atom_colors=atom_colours,
        base_fill=base_fill,
        hbond_color=colours.get("hydrogen_bonds", t.hbond_color),
        water_bridge_color=colours.get("water_bridges", t.water_bridge_color),
        stacking_above_color=colours.get("pi_stacking", colours.get("stacking_above", t.stacking_above_color)),
        stacking_below_color=colours.get("stacking_below", t.stacking_below_color),
        metal_inner_color=colours.get("metal_coordination", t.metal_inner_color),
        electrostatic_color=colours.get("salt_bridges", colours.get("ionic", t.electrostatic_color)),
        hydrophobic_color=colours.get("hydrophobic", t.hydrophobic_color),
        halogen_color=colours.get("halogen_bonds", t.halogen_color),
    )


def get_theme(name: str = "default") -> ColorTheme:
    """Retrieve a named RiboMap/PandaMap/Nature color scheme or load a custom JSON file path."""
    raw = name.strip()
    if raw.lower().endswith(".json") or pathlib.Path(raw).is_file():
        return load_custom_theme(raw)
    key = raw.lower()
    if key == "nature":
        key = "publication"
    if key not in THEMES:
        valid = ", ".join(list(THEMES) + ["nature"])
        raise ValueError(f"Unknown color scheme '{name}'. Choose from: {valid}, or pass a .json file path.")
    return THEMES[key]
