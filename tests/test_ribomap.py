"""Comprehensive test suite for RiboMap across RNA, DNA, G-Quadruplex, mmCIF, and rendering."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import matplotlib.pyplot as plt

from ribomap import (
    BindingMode,
    InteractionType,
    LWEdge,
    NucleicAcidType,
    StackingFace,
    THEMES,
    analyze_complex,
    compute_pocket_volume,
    export_atlas_html,
    export_viewer3d_html,
    render_complex,
    render_dna_g4_sheet,
    render_selectivity_matrix,
)
from ribomap.cli import main as cli_main
from ribomap.html_export import export_interactive_html
from ribomap.models import NucleotideMoiety
from ribomap.report import export_csv, export_json

STRUCTURES_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples" / "structures"


class TestRealPDBBenchmarks(unittest.TestCase):
    """Validate RiboMap against 4 iconic experimentally determined PDB complexes."""

    def test_2gdi_tpp_riboswitch_rna(self) -> None:
        res = analyze_complex(STRUCTURES_DIR / "2GDI.pdb")
        self.assertEqual(res.pdb_id, "2GDI")
        self.assertEqual(res.na_type, NucleicAcidType.RNA)
        self.assertEqual(res.binding_mode, BindingMode.RNA_POCKET)
        self.assertEqual(res.ligand.resname, "TPP")
        self.assertEqual(list(res.chain_order.keys()), ["X"])
        self.assertGreaterEqual(len(res.stems), 5)

        # Verify MODRES terminal nucleotides GTP 10 and CCC 89 were kept as polymer nucleotides
        self.assertIn("X:10", res.nucleotides)
        self.assertTrue(res.nucleotides["X:10"].is_modified)
        self.assertIn("X:89", res.nucleotides)

        # Verify pi-stacking sandwich A43 || HMP || G42 (above vs below planes)
        self.assertTrue(len(res.sandwiches) >= 1)
        sw = res.sandwiches[0]
        self.assertIn("X:43", sw.above_nts + sw.below_nts)
        self.assertIn("X:42", sw.above_nts + sw.below_nts)
        stack_faces = {
            ix.nt_uid: ix.stacking_face
            for ix in res.interactions
            if ix.interaction_type == InteractionType.PI_STACKING
        }
        self.assertNotEqual(stack_faces["X:42"], stack_faces["X:43"])
        self.assertIn(StackingFace.ABOVE, stack_faces.values())
        self.assertIn(StackingFace.BELOW, stack_faces.values())

        # Verify RNA-exclusive 2'-OH sugar-edge H-bonds on G19 and G72
        o2_hbonds = {
            ix.nt_uid
            for ix in res.interactions
            if ix.interaction_type == InteractionType.HYDROGEN_BOND
            and ix.moiety == NucleotideMoiety.SUGAR_2OH
            and ix.lw_edge == LWEdge.SUGAR
        }
        self.assertIn("X:19", o2_hbonds)
        self.assertIn("X:72", o2_hbonds)

        # Verify octahedral Mg2+ ions (MG101 inner-sphere to G60 & G78 + TPP, MG102 bidentate to TPP)
        mg_map = {m.uid: m for m in res.metals}
        self.assertIn("X:MG101", mg_map)
        self.assertIn("X:MG102", mg_map)
        self.assertEqual(mg_map["X:MG101"].geometry, "octahedral")
        self.assertEqual(mg_map["X:MG102"].geometry, "octahedral")
        self.assertGreaterEqual(len(mg_map["X:MG101"].inner_na_atoms), 2)
        self.assertGreaterEqual(len(mg_map["X:MG102"].inner_ligand_atoms), 2)

    def test_3ce5_braco19_g_quadruplex(self) -> None:
        res = analyze_complex(STRUCTURES_DIR / "3CE5.pdb")
        self.assertEqual(res.pdb_id, "3CE5")
        self.assertEqual(res.na_type, NucleicAcidType.DNA)
        self.assertEqual(res.assembly_used, "bio1")  # Auto-expanded author BIOMOLECULE 1 dimer
        self.assertEqual(res.binding_mode, BindingMode.G_QUADRUPLEX)
        self.assertEqual(res.ligand.resname, "BRA")

        # 6 stacked G-tetrads (3+3 dimeric sandwich) + 4 central K+ square-antiprism ions
        self.assertEqual(len(res.g_tetrads), 6)
        for tet in res.g_tetrads:
            self.assertEqual(len(tet.nucleotide_uids), 4)
            self.assertLess(tet.planarity_rmsd, 0.5)
        k_ions = [m for m in res.metals if m.element == "K"]
        self.assertEqual(len(k_ions), 4)
        self.assertTrue(all(m.geometry == "square-antiprism" for m in k_ions))

        # Symmetry-copy capping loop residues (T1*, A2*, T13*, A14*) captured in binding pocket
        self.assertTrue({"A*:1", "A*:2", "B*:13", "B*:14"}.issubset(set(res.pocket_nt_uids)))

        # Explicit --assembly asu preserves single-quadruplex ASU monomer (3 tetrads, 2 K+ ions)
        res_asu = analyze_complex(STRUCTURES_DIR / "3CE5.pdb", assembly="asu")
        self.assertEqual(res_asu.assembly_used, "asu")
        self.assertEqual(len(res_asu.g_tetrads), 3)
        self.assertEqual(len([m for m in res_asu.metals if m.element == "K"]), 2)

        # Thymine C5-methyl contacts detected
        c5m = [ix for ix in res.interactions if ix.interaction_type == InteractionType.C5_METHYL]
        self.assertGreaterEqual(len(c5m), 1)

    def test_3ce5_atlas_no_out_of_bounds_ion_labels(self) -> None:
        import matplotlib.pyplot as plt
        from ribomap.atlas import render_pocket_atlas
        from ribomap.volumetric import compute_pocket_volume

        res = analyze_complex(STRUCTURES_DIR / "3CE5.pdb")
        vol = compute_pocket_volume(res)
        self.assertGreater(vol.telemetry.solid_angle_enclosure_pct, 75.0)
        fig = render_pocket_atlas(res, vol=vol)
        try:
            # First three axes are Panels a (XY), b (YZ), c (XZ): verify no data-coord text sits outside limits
            for ax in fig.axes[:3]:
                x0, x1 = sorted(ax.get_xlim())
                y0, y1 = sorted(ax.get_ylim())
                for txt in ax.texts:
                    if txt.get_transform() == ax.transData:
                        tx, ty = txt.get_position()
                        self.assertGreaterEqual(tx, x0)
                        self.assertLessEqual(tx, x1)
                        self.assertGreaterEqual(ty, y0)
                        self.assertLessEqual(ty, y1)
        finally:
            plt.close(fig)

    def test_1d12_doxorubicin_dna_intercalation(self) -> None:
        res = analyze_complex(STRUCTURES_DIR / "1D12.pdb")
        self.assertEqual(res.pdb_id, "1D12")
        self.assertEqual(res.na_type, NucleicAcidType.DNA)
        self.assertEqual(res.assembly_used, "bio1")  # Auto-expanded crystallographic half-duplex
        self.assertEqual(res.binding_mode, BindingMode.DNA_INTERCALATION)
        self.assertEqual(res.ligand.resname, "DM2")

        # Intercalation cavity step rise > 5.8 Å
        self.assertGreaterEqual(len(res.intercalation_sites), 1)
        self.assertGreater(res.intercalation_sites[0].step_rise, 5.8)

        # Direct H-bond to dG2 N3 (2.51 Å)
        dg2_hb = [
            ix
            for ix in res.interactions
            if ix.interaction_type == InteractionType.HYDROGEN_BOND
            and ix.nt_uid == "A*:2"
            and ix.nt_atom == "N3"
        ]
        self.assertEqual(len(dg2_hb), 1)
        self.assertAlmostEqual(dg2_hb[0].distance, 2.51, delta=0.1)

    def test_264d_hoechst_dna_minor_groove(self) -> None:
        res = analyze_complex(STRUCTURES_DIR / "264D.pdb")
        self.assertEqual(res.pdb_id, "264D")
        self.assertEqual(res.na_type, NucleicAcidType.DNA)
        self.assertEqual(res.binding_mode, BindingMode.DNA_MINOR_GROOVE)
        self.assertEqual(res.ligand.resname, "HT")
        self.assertEqual(len(res.base_pairs), 12)

        # Classic bifurcated minor-groove floor H-bonds (dT19 O2, dT7 O2, dT8 O2, dA18 N3)
        hb_nts = {
            ix.nt_uid
            for ix in res.interactions
            if ix.interaction_type == InteractionType.HYDROGEN_BOND
        }
        self.assertTrue({"B:19", "A:7", "A:8"}.issubset(hb_nts))


class TestMMCIFAndExports(unittest.TestCase):
    """Test mmCIF parsing, chemically modified oligos, all 5 themes, and file exports."""

    def test_mmcif_parser_and_modified_oligo(self) -> None:
        cif_content = """data_TESTCIF
_struct.title 'Synthetic 2-OMe RNA + Lig Complex'
loop_
_pdbx_struct_mod_residue.auth_asym_id
_pdbx_struct_mod_residue.auth_comp_id
_pdbx_struct_mod_residue.auth_seq_id
_pdbx_struct_mod_residue.parent_comp_id
A OMG 1 G
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 P P . OMG A 1 ? 0.000 0.000 0.000 1.0 10.0 1
ATOM 2 O OP1 . OMG A 1 ? 1.400 0.000 0.000 1.0 10.0 1
ATOM 3 C C1' . OMG A 1 ? 2.500 1.000 0.000 1.0 10.0 1
ATOM 4 O O2' . OMG A 1 ? 3.500 1.800 0.000 1.0 10.0 1
ATOM 5 N N9 . OMG A 1 ? 3.000 0.000 0.000 1.0 10.0 1
ATOM 6 C C8 . OMG A 1 ? 3.800 -1.000 0.000 1.0 10.0 1
ATOM 7 N N7 . OMG A 1 ? 5.100 -0.800 0.000 1.0 10.0 1
ATOM 8 C C5 . OMG A 1 ? 5.100 0.500 0.000 1.0 10.0 1
ATOM 9 C C4 . OMG A 1 ? 3.800 1.100 0.000 1.0 10.0 1
ATOM 10 C C6 . OMG A 1 ? 6.200 1.300 0.000 1.0 10.0 1
ATOM 11 O O6 . OMG A 1 ? 7.300 0.900 0.000 1.0 10.0 1
ATOM 12 N N1 . OMG A 1 ? 6.000 2.600 0.000 1.0 10.0 1
ATOM 13 C C2 . OMG A 1 ? 4.800 3.200 0.000 1.0 10.0 1
ATOM 14 N N2 . OMG A 1 ? 4.700 4.500 0.000 1.0 10.0 1
ATOM 15 N N3 . OMG A 1 ? 3.700 2.400 0.000 1.0 10.0 1
HETATM 16 C C1 . LIG A 99 ? 8.800 3.200 0.000 1.0 10.0 1
HETATM 17 C C2 . LIG A 99 ? 10.100 3.200 0.000 1.0 10.0 1
HETATM 18 C C3 . LIG A 99 ? 10.800 2.000 0.000 1.0 10.0 1
HETATM 19 C C4 . LIG A 99 ? 10.100 0.800 0.000 1.0 10.0 1
HETATM 20 C C5 . LIG A 99 ? 8.800 0.800 0.000 1.0 10.0 1
HETATM 21 N N1 . LIG A 99 ? 8.200 2.000 0.000 1.0 10.0 1
HETATM 22 O O1 . LIG A 99 ? 7.900 4.100 0.000 1.0 10.0 1
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "test_mod.cif"
            p.write_text(cif_content, encoding="utf-8")
            res = analyze_complex(p)
            self.assertEqual(res.pdb_id, "TESTCIF")
            self.assertEqual(res.na_type, NucleicAcidType.RNA)
            nt = res.nucleotides["A:1"]
            self.assertTrue(nt.is_modified)
            self.assertEqual(nt.modification_tag, "2'-OMe")
            # Direct H-bond between LIG N1/O1 and OMG N1/O6
            hb = [ix for ix in res.interactions if ix.interaction_type == InteractionType.HYDROGEN_BOND]
            self.assertGreaterEqual(len(hb), 1)

    def test_all_themes_and_export_formats(self) -> None:
        res = analyze_complex(STRUCTURES_DIR / "2GDI.pdb")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            # Test all 5 themes + 'nature' alias
            for theme_name in (*THEMES.keys(), "nature"):
                out_png = tmp_dir / f"2gdi_{theme_name}.png"
                fig = render_complex(res, output_path=out_png, theme=theme_name, diagrams="both", dpi=100)
                plt.close(fig)
                self.assertTrue(out_png.exists() and out_png.stat().st_size > 10_000)

            # Test all standalone diagrams + 2x3 plate + atlas + section + lattice + selectivity + SVG/PDF
            for diag in (
                "modern",
                "pharmacophore",
                "contour",
                "chord",
                "energy",
                "fold",
                "plate",
                "atlas",
                "section",
                "lattice",
                "selectivity",
            ):
                out_svg = tmp_dir / f"2gdi_{diag}.svg"
                fig = render_complex(res, output_path=out_svg, theme="publication", diagrams=diag)
                plt.close(fig)
                self.assertIn("<svg", out_svg.read_text(encoding="utf-8"))

            # Test synchronized 3-axis crosshair interactive Pocket Atlas HTML + volumetric telemetry
            vol = compute_pocket_volume(res)
            self.assertGreater(vol.telemetry.solid_angle_enclosure_pct, 50.0)
            atlas_html = export_atlas_html(res, tmp_dir / "2gdi_atlas.html", theme="publication", vol=vol)
            atlas_txt = atlas_html.read_text(encoding="utf-8")
            self.assertIn("renderCrosshairs", atlas_txt)
            self.assertIn("vp-xy", atlas_txt)
            self.assertIn("vp-yz", atlas_txt)
            self.assertIn("vp-xz", atlas_txt)

            out_pdf = tmp_dir / "2gdi_plate.pdf"
            fig_pdf = render_complex(res, output_path=out_pdf, theme="nature", diagrams="plate")
            plt.close(fig_pdf)
            self.assertTrue(out_pdf.exists() and out_pdf.stat().st_size > 10_000)

            # Test 3-mode DNA & G-Quadruplex comparison sheet (Nature 183 mm double-column)
            r_3ce5 = analyze_complex(STRUCTURES_DIR / "3CE5.pdb")
            r_264d = analyze_complex(STRUCTURES_DIR / "264D.pdb")
            r_1d12 = analyze_complex(STRUCTURES_DIR / "1D12.pdb")
            out_sheet_svg = tmp_dir / "dna_g4_showcase.svg"
            fig_s = render_dna_g4_sheet([r_3ce5, r_264d, r_1d12], output_path=out_sheet_svg, theme="nature")
            plt.close(fig_s)
            self.assertIn("<svg", out_sheet_svg.read_text(encoding="utf-8"))

            # Test Cross-Architecture Binding Selectivity Matrix & Linked 3D+2D HTML Explorer
            out_mat_svg = tmp_dir / "selectivity_matrix.svg"
            fig_m = render_selectivity_matrix([res, r_3ce5, r_264d, r_1d12], output_path=out_mat_svg, theme="nature")
            plt.close(fig_m)
            self.assertIn("<svg", out_mat_svg.read_text(encoding="utf-8"))

            v3d_path = export_viewer3d_html([res, r_3ce5], tmp_dir / "viewer3d.html", theme="nature")
            v3d_txt = v3d_path.read_text(encoding="utf-8")
            self.assertIn("canvas3d", v3d_txt)
            self.assertIn("selectResidue", v3d_txt)

            # Test PandaMap-format custom JSON palette override
            custom_json = tmp_dir / "custom_palette.json"
            custom_json.write_text(
                json.dumps(
                    {
                        "colours": {"hydrogen_bonds": "#1b7837", "water_bridges": "#2166ac"},
                        "atom_colours": {"N": "#2166ac", "O": "#b2182b"},
                        "ink": "#222222",
                        "paper": "#ffffff",
                    }
                ),
                encoding="utf-8",
            )
            custom_png = tmp_dir / "2gdi_custom.png"
            fig_c = render_complex(res, output_path=custom_png, theme=str(custom_json), diagrams="modern", dpi=100)
            plt.close(fig_c)
            self.assertTrue(custom_png.exists() and custom_png.stat().st_size > 10_000)

            j_path = export_json(res, tmp_dir / "out.json")
            payload = json.loads(j_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["pdb_id"], "2GDI")
            self.assertGreater(len(payload["interactions"]), 10)

            c_path = export_csv(res, tmp_dir / "out.csv")
            self.assertIn("hydrogen_bond", c_path.read_text(encoding="utf-8"))

            h_path = export_interactive_html(res, tmp_dir / "out.html")
            html_txt = h_path.read_text(encoding="utf-8")
            self.assertIn("<svg", html_txt)
            self.assertIn("panel-pharmacophore", html_txt)
            self.assertIn("panel-chord", html_txt)
            self.assertIn("panel-energy", html_txt)

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_png = pathlib.Path(tmp) / "cli_264d.png"
            out_json = pathlib.Path(tmp) / "cli_264d.json"
            rc = cli_main(
                [
                    str(STRUCTURES_DIR / "264D.pdb"),
                    "-o",
                    str(out_png),
                    "--theme",
                    "publication",
                    "--diagrams",
                    "both",
                    "--dpi",
                    "120",
                    "--json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_png.exists())
            self.assertTrue(out_json.exists())


if __name__ == "__main__":
    unittest.main()
