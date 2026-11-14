
import streamlit as st
import pandas as pd
import py3Dmol
import streamlit.components.v1 as components

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Draw, AllChem
import base64
from io import BytesIO
from xml.sax.saxutils import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as PDFImage, Flowable


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Molecular AI Studio",
    page_icon="🧪",
    layout="wide"
)
# =========================================================
# PAGE BACKGROUND FUNCTION
# =========================================================

def set_page_background(image_name):
    app_dir = Path(__file__).resolve().parent
    image_candidates = [
        app_dir / "assets" / image_name,
        Path.cwd() / "assets" / image_name,
        app_dir.parent / "assets" / image_name,
        Path.cwd() / image_name,
    ]
    image_path = next((candidate for candidate in image_candidates if candidate.is_file()), None)

    if image_path is not None:
        mime_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(image_path.suffix.lower(), "image/png")
        encoded_image = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        page_background = (
            "linear-gradient(rgba(3, 13, 30, 0.60), rgba(3, 13, 30, 0.72)), "
            f"url('data:{mime_type};base64,{encoded_image}')"
        )
    else:
        # Keep the app styled even when the optional image assets are absent.
        page_background = (
            "radial-gradient(ellipse at 18% 18%, rgba(0, 180, 255, 0.20), transparent 38%), "
            "radial-gradient(ellipse at 82% 78%, rgba(67, 97, 238, 0.16), transparent 42%), "
            "linear-gradient(135deg, #071426 0%, #102b46 52%, #081729 100%)"
        )

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: {page_background};
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            background-repeat: no-repeat;
        }}

        section[data-testid="stSidebar"] {{
            background: rgba(3, 13, 30, 0.96);
            border-right: 1px solid rgba(0, 180, 255, 0.35);
        }}

        h1, h2, h3 {{
            color: #eaf7ff;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 2. MOLECULE LIBRARY
# =========================================================

molecules = {
    "Ethanol": "CCO",
    "Water": "O",
    "Methane": "C",
    "Methanol": "CO",
    "Acetic Acid": "CC(=O)O",
    "Benzene": "c1ccccc1",
    "Glucose": "C(C1C(C(C(C(O1)O)O)O)O)O",
    "Acetone": "CC(=O)C",
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "Lactic Acid": "CC(O)C(=O)O",
    "Glycine": "NCC(=O)O",
    "Cyclohexane": "C1CCCCC1",
    "Toluene": "Cc1ccccc1",
    "Urea": "NC(=O)N",
    "Formaldehyde": "C=O",
    "Ammonia": "N",
    "Vitamin C (Ascorbic Acid)": "O=C1OC(C(O)CO)C(O)=C1O"
}


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def calculate_properties(mol):
    """Calculate the molecular descriptors shown in the project report."""
    if mol is None:
        raise ValueError("Molecule input is required to calculate properties.")
    if mol.GetNumAtoms() == 0:
        raise ValueError("Molecule must contain at least one atom.")

    explicit_h_mol = Chem.AddHs(mol)
    sigma_bonds = explicit_h_mol.GetNumBonds()
    pi_bonds = 0.0
    heavy_atom_bonds = 0
    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        if bond_type == Chem.BondType.DOUBLE:
            pi_bonds += 1
        elif bond_type == Chem.BondType.TRIPLE:
            pi_bonds += 2
        elif bond.GetIsAromatic():
            pi_bonds += 0.5
        if (bond.GetBeginAtom().GetAtomicNum() > 1 and
                bond.GetEndAtom().GetAtomicNum() > 1):
            heavy_atom_bonds += 1

    logp = Descriptors.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    ring_count = rdMolDescriptors.CalcNumRings(mol)
    aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    aliphatic_rings = rdMolDescriptors.CalcNumAliphaticRings(mol)
    return {
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular Weight": round(Descriptors.MolWt(mol), 3),
        "Exact Molecular Weight": round(Descriptors.ExactMolWt(mol), 4),
        "LogP": round(logp, 3),
        "TPSA": round(tpsa, 2),
        "H-Bond Donors": rdMolDescriptors.CalcNumHBD(mol),
        "H-Bond Acceptors": rdMolDescriptors.CalcNumHBA(mol),
        "Rotatable Bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Aromatic Rings": aromatic_rings,
        "Aliphatic Rings": aliphatic_rings,
        "Number of Atoms": mol.GetNumAtoms(),
        "Heavy Atoms": mol.GetNumHeavyAtoms(),
        "Heavy Atom Bonds": heavy_atom_bonds,
        "Sigma Bonds": sigma_bonds,
        "Pi Bonds": round(pi_bonds, 2),
        "Total Bonds": round(sigma_bonds + pi_bonds, 2),
        "Fraction Csp3": round(rdMolDescriptors.CalcFractionCSP3(mol), 3),
        "Molar Refractivity": round(Descriptors.MolMR(mol), 2),
        "Ring Count": ring_count,
    }


class Molecule3DFlowable(Flowable):
    """Draw a compact ball-and-stick projection from an RDKit conformer."""

    def __init__(self, mol, width=78 * mm, height=56 * mm):
        super().__init__()
        self.mol = mol
        self.width = width
        self.height = height

    def wrap(self, available_width, available_height):
        return self.width, self.height

    def draw(self):
        if self.mol is None or self.mol.GetNumAtoms() == 0:
            return
        conf = self.mol.GetConformer()
        if conf is None:
            return

        points = []
        for atom in self.mol.GetAtoms():
            pos = conf.GetAtomPosition(atom.GetIdx())
            points.append((pos.x - 0.42 * pos.y, pos.z + 0.24 * pos.y))
        min_x, max_x = min(p[0] for p in points), max(p[0] for p in points)
        min_y, max_y = min(p[1] for p in points), max(p[1] for p in points)
        span_x = max(max_x - min_x, 0.1)
        span_y = max(max_y - min_y, 0.1)
        scale = min((self.width - 20) / span_x, (self.height - 20) / span_y)
        mapped = [
            (10 + (x - min_x) * scale + (self.width - 20 - span_x * scale) / 2,
             10 + (y - min_y) * scale + (self.height - 20 - span_y * scale) / 2)
            for x, y in points
        ]
        canvas = self.canv
        canvas.setStrokeColor(colors.HexColor("#657786"))
        canvas.setLineWidth(1.4)
        for bond in self.mol.GetBonds():
            x1, y1 = mapped[bond.GetBeginAtomIdx()]
            x2, y2 = mapped[bond.GetEndAtomIdx()]
            canvas.line(x1, y1, x2, y2)
        palette = {6: "#333333", 7: "#3159B5", 8: "#D43F3A", 9: "#3F9B55", 16: "#D0A000", 17: "#2A9D62"}
        for atom, (x, y) in zip(self.mol.GetAtoms(), mapped):
            color = colors.HexColor(palette.get(atom.GetAtomicNum(), "#8055A5"))
            canvas.setFillColor(color)
            canvas.setStrokeColor(colors.white)
            canvas.circle(x, y, 3.3 if atom.GetAtomicNum() != 1 else 2.0, fill=1, stroke=1)
            if atom.GetAtomicNum() not in (1, 6):
                canvas.setFillColor(colors.black)
                canvas.setFont("Helvetica", 6)
                canvas.drawCentredString(x, y + 5, atom.GetSymbol())


PROPERTY_INTERPRETATIONS = {
    "Molecular Formula": "Shows the elemental composition and basic chemical makeup of the molecule.",
    "Molecular Weight": "Average molecular mass; it can influence diffusion, formulation and physical behavior.",
    "Exact Molecular Weight": "Monoisotopic mass, useful when comparing high-resolution mass-spectrometry data.",
    "LogP": "Estimates preference for non-polar versus aqueous environments; lower values generally indicate greater hydrophilicity.",
    "TPSA": "Estimates polar surface area and helps describe molecular polarity and possible permeability.",
    "Hydrogen Bond Donors": "Counts groups that can donate hydrogen in hydrogen-bond interactions.",
    "Hydrogen Bond Acceptors": "Counts atoms that can accept hydrogen in hydrogen-bond interactions.",
    "Rotatable Bonds": "Estimates conformational flexibility from freely rotatable bonds.",
    "Aromatic Rings": "Counts aromatic ring systems, which contain delocalized pi electrons.",
    "Aliphatic Rings": "Counts non-aromatic cyclic systems.",
    "Number of Atoms": "Counts atoms explicitly represented in the submitted SMILES; implicit hydrogens are not included.",
    "Heavy Atoms": "Counts non-hydrogen atoms and provides a measure of molecular size.",
    "Heavy Atom Bonds": "Counts bonds between non-hydrogen atoms in the molecular graph.",
    "Sigma Bonds": "Counts the single-bond framework; each connected atom pair contributes one sigma bond.",
    "Pi Bonds": "Estimated contributions from double, triple and aromatic bonds.",
    "Total Bonds": "Sum of sigma and pi bond contributions, including bonds to hydrogen atoms.",
    "Fraction Csp3": "Fraction of carbon atoms that are sp3 hybridized; higher values indicate more saturated carbon environments.",
    "Molar Refractivity": "A calculated measure related to molecular volume and electronic polarizability.",
    "Ring Count": "Counts ring systems and contributes to the description of molecular shape and rigidity.",
}


def build_molecule_pdf(student, molecule_name, smiles, mol, properties, mol_3d=None):
    """Create a detailed molecular report matching the supplied reference."""
    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4,
        rightMargin=20 * mm, leftMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#1C3D68"), fontName="Helvetica-Bold", fontSize=19, spaceAfter=12)
    subtitle_style = ParagraphStyle(
        "ReportSubtitle", parent=styles["Normal"], alignment=TA_LEFT,
        textColor=colors.HexColor("#1C3D68"), fontName="Helvetica-Bold", fontSize=14, spaceAfter=12
    )
    section_style = ParagraphStyle(
        "SectionHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        textColor=colors.HexColor("#1C3D68"), fontSize=13, spaceBefore=10, spaceAfter=7
    )
    body_style = ParagraphStyle("ReportBody", parent=styles["BodyText"], fontSize=8.5, leading=11)
    table_style = ParagraphStyle("ReportTable", parent=body_style, fontSize=7.1, leading=8.5)
    story = [
        Paragraph("CHEMINFORMATICS VIRTUAL LABORATORY", title_style),
        Paragraph("FINAL STUDENT MOLECULAR ANALYSIS REPORT", subtitle_style),
    ]
    student_rows = [
        ["Student Name", escape(student["name"])],
        ["Registration Number", escape(student["register"])],
        ["Department", "CSE W/S AIML"],
        ["Class", escape(student["class"])],
        ["Input SMILES", escape(smiles)],
        ["Canonical SMILES", escape(Chem.MolToSmiles(mol))],
        ["Molecular Formula", escape(str(properties["Formula"]))],
    ]
    student_table = Table(student_rows, colWidths=[43*mm, 127*mm])
    student_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EAF0F7")),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#8A8A8A")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([student_table, Spacer(1, 9), Paragraph("1. Molecular Structures", section_style)])

    structure_image = Draw.MolToImage(mol, size=(420, 320))
    image_buffer = BytesIO()
    structure_image.save(image_buffer, format="PNG")
    image_buffer.seek(0)
    image_buffer.seek(0)
    if mol_3d is None:
        mol_3d, _ = generate_3d_molecule(smiles, show_hydrogens=True)
    structure_cells = [PDFImage(image_buffer, width=77*mm, height=56*mm, kind="proportional")]
    if mol_3d is not None:
        structure_cells.append(Molecule3DFlowable(mol_3d, width=77*mm, height=56*mm))
    else:
        structure_cells.append(Paragraph("3D geometry could not be generated for this SMILES.", body_style))
    structures = Table([[structure_cells[0], structure_cells[1]],
                        [Paragraph("2D molecular connectivity", table_style),
                         Paragraph("3D molecular structure (ball-and-stick)", table_style)]],
                       colWidths=[83*mm, 83*mm])
    structures.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                    ("ALIGN", (0, 1), (-1, 1), "CENTER"),
                                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                                    ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story.extend([structures, Spacer(1, 6), Paragraph(
        f"<b>Figure 1.</b> Left: 2D molecular connectivity. Right: computed 3D ball-and-stick geometry. Molecule: {escape(molecule_name)}.",
        body_style), Spacer(1, 4), Paragraph("2. Complete Molecular Properties and Interpretation", section_style)])

    label_aliases = {"Formula": "Molecular Formula", "H-Bond Donors": "Hydrogen Bond Donors",
                     "H-Bond Acceptors": "Hydrogen Bond Acceptors", "Fraction Csp3": "Fraction Csp3"}
    value_suffix = {"Molecular Weight": " g/mol", "Exact Molecular Weight": " Da",
                    "TPSA": " A^2", "Molar Refractivity": " cm^3/mol"}
    property_rows = [[Paragraph("Property", table_style), Paragraph("Value", table_style),
                      Paragraph("Interpretation", table_style)]]
    for key, value in properties.items():
        label = label_aliases.get(key, key)
        display_value = f"{value}{value_suffix.get(key, '')}"
        property_rows.append([Paragraph(escape(label), table_style),
                              Paragraph(escape(str(display_value)), table_style),
                              Paragraph(escape(PROPERTY_INTERPRETATIONS.get(label, "Calculated molecular descriptor.")), table_style)])
    property_table = Table(property_rows, colWidths=[42*mm, 23*mm, 101*mm], repeatRows=1, splitByRow=1)
    property_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#365F9D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6F8")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#888888")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(property_table)
    story.extend([Spacer(1, 8), Paragraph("3. Point-wise Molecular Interpretation", section_style),
                  Paragraph("The following points summarize key structural and physicochemical features calculated from the submitted SMILES.", body_style)])
    p = properties
    formula = escape(str(p["Formula"]))
    points = [
        ("Molecular identity", f"The submitted structure has formula <b>{formula}</b> and molecular weight <b>{p['Molecular Weight']} g/mol</b> (exact mass {p['Exact Molecular Weight']} Da)."),
        ("Lipophilicity", f"LogP = <b>{p['LogP']}</b>; lower values generally indicate greater preference for aqueous environments."),
        ("Molecular polarity", f"TPSA = <b>{p['TPSA']} A^2</b>, an estimate of polar surface area."),
        ("Hydrogen bonding", f"The structure has <b>{p['H-Bond Donors']}</b> donor(s) and <b>{p['H-Bond Acceptors']}</b> acceptor(s)."),
        ("Flexibility", f"There are <b>{p['Rotatable Bonds']}</b> rotatable bond(s)."),
        ("Cyclic and aromatic character", f"The molecule contains <b>{p['Ring Count']}</b> ring(s), including {p['Aromatic Rings']} aromatic and {p['Aliphatic Rings']} aliphatic ring(s)."),
        ("Bonding pattern", f"The calculated structure has {p['Sigma Bonds']} sigma and {p['Pi Bonds']} pi bond contributions, with {p['Total Bonds']} total bond components, including bonds to hydrogen atoms."),
        ("Three-dimensional character", f"Fraction Csp3 = <b>{p['Fraction Csp3']}</b>; molar refractivity = {p['Molar Refractivity']} cm^3/mol."),
        ("Overall conclusion", "Interpret these calculated descriptors together with the 2D connectivity and generated 3D geometry to understand molecular composition, polarity, flexibility and structure."),
    ]
    for label, description in points:
        story.append(Paragraph(f"&#8226; <b>{label}:</b> {description}", body_style))
        story.append(Spacer(1, 4))
    story.extend([Paragraph("4. Learning Note", section_style), Paragraph(
        "The numerical descriptors in this report are computed from the submitted molecular structure using RDKit. They support molecular comparison and cheminformatics learning; experimental measurements can differ with conditions and methodology.", body_style)])
    document.build(story)
    return output.getvalue()


def generate_3d_molecule(smiles, show_hydrogens=True):
    """Create and optimize a 3D molecule from a SMILES string."""

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None, "Invalid SMILES string."

    # Add hydrogens before generating 3D coordinates.
    mol = Chem.AddHs(mol)

    # Generate initial 3D coordinates.
    result = AllChem.EmbedMolecule(
        mol,
        randomSeed=42
    )

    if result == -1:
        # Retry with a different embedding approach.
        result = AllChem.EmbedMolecule(
            mol,
            randomSeed=123,
            useRandomCoords=True
        )

    if result == -1:
        return None, "RDKit could not generate 3D coordinates."

    # Optimize the geometry using an available force field.
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(
                mol,
                maxIters=200
            )
        else:
            AllChem.UFFOptimizeMolecule(
                mol,
                maxIters=200
            )
    except Exception as error:
        return None, f"Geometry optimization failed: {error}"

    # Remove hydrogens only after generating and optimizing
    # the 3D geometry, if the user does not want to display them.
    if not show_hydrogens:
        mol = Chem.RemoveHs(mol)

    return mol, None


def show_3d_viewer(mol, display_style):
    """Render a molecule using the selected py3Dmol style."""

    mol_block = Chem.MolToMolBlock(mol)

    viewer = py3Dmol.view(
        width=800,
        height=500
    )

    viewer.addModel(mol_block, "mol")

    if display_style == "Ball and Stick":
        viewer.setStyle({
            "stick": {
                "radius": 0.18,
                "colorscheme": "Jmol"
            },
            "sphere": {
                "scale": 0.30,
                "colorscheme": "Jmol"
            }
        })

    elif display_style == "Stick":
        viewer.setStyle({
            "stick": {
                "radius": 0.22,
                "colorscheme": "Jmol"
            }
        })

    elif display_style == "Space Filling":
        viewer.setStyle({
            "sphere": {
                "scale": 0.9,
                "colorscheme": "Jmol"
            }
        })

    elif display_style == "Wireframe":
        viewer.setStyle({
            "line": {
                "linewidth": 1,
                "colorscheme": "Jmol"
            }
        })

    viewer.setBackgroundColor("#FFFFFF")
    viewer.zoomTo()

    components.html(
        viewer._make_html(),
        height=520,
        scrolling=False
    )


# =========================================================
# 4. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.title("🧪 Molecular AI")
    st.caption("Molecular Analysis Workbench")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🧬 Single Molecule",
            "📊 Batch Analysis",
            "🧊 3D Viewer",
            "📝 Report",
           
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("Powered by RDKit and Streamlit")
    # =========================================================
# APPLY DIFFERENT BACKGROUND TO EACH PAGE
# =========================================================

page_backgrounds = {
    "🏠 Dashboard": "dashboard_lab.png",
    "🧬 Single Molecule": "molecular_pattern.png",
    "📊 Batch Analysis": "molecule_closeup.png",
    "🧊 3D Viewer": "holographic_lab.png",
    "📝 Report": "molecular_pattern.png"
}

set_page_background(page_backgrounds[page])


# =========================================================
# 5. DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    st.title("🧪 Molecular AI Studio")
    st.subheader("Welcome to My Chemistry Project")

    st.markdown("""
    ### 👨‍🎓 Developed by

    **PRAGADEESWARAN T**

    Student

    SRM Institute of Science and Technology, Tiruchirappalli

    **For queries, contact:** pragadeeswaran1324@gmail.com
    """)

    st.divider()

    st.header("Project Overview")

    st.write(
        "Molecular AI Studio is a chemistry application for "
        "exploring molecular structures, calculating molecular "
        "descriptors, analyzing SMILES, and visualizing molecules."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Molecule Library",
        len(molecules)
    )

    col2.metric(
        "Chemistry Engine",
        "RDKit"
    )

    col3.metric(
        "AI Prediction",
        "In Development"
    )

    st.divider()

    st.header("Available Tools")

    tool_col1, tool_col2 = st.columns(2)

    with tool_col1:
        st.markdown("""
        - 🧬 Single-molecule analysis
        - 📊 Batch SMILES analysis
        - 🧊 Interactive 3D visualization
        """)

    with tool_col2:
        st.markdown("""
        - 🧪 Molecular property calculations
        """)

    st.info(
        "AI prediction and molecule generation require additional "
        "models and are not yet implemented in this version."
    )



# =========================================================
# 6. MOLECULE REPORT
# =========================================================

elif page == "📝 Report":

    st.title("📝 Molecule Report")
    st.write("Enter your details and the molecule SMILES to create a downloadable PDF report.")

    with st.form("molecule_report_form"):
        student_name = st.text_input("Student name")
        register_number = st.text_input("Register number")
        student_class = st.text_input("Class")
        report_smiles = st.text_input("Molecule SMILES", placeholder="Example: CC(=O)O")
        submitted = st.form_submit_button("Create Report", type="primary")

    if submitted:
        if not all(value.strip() for value in [student_name, register_number, student_class, report_smiles]):
            st.error("Please fill in your name, register number, class, and molecule SMILES.")
            st.session_state.pop("molecule_report_data", None)
        else:
            report_mol = Chem.MolFromSmiles(report_smiles.strip())
            if report_mol is None:
                st.error("That SMILES string is invalid. Please check it and try again.")
                st.session_state.pop("molecule_report_data", None)
            else:
                report_name = "Custom molecule"
                for known_name, known_smiles in molecules.items():
                    if Chem.MolToSmiles(Chem.MolFromSmiles(known_smiles)) == Chem.MolToSmiles(report_mol):
                        report_name = known_name
                        break
                st.session_state["molecule_report_data"] = {
                    "student": {
                        "name": student_name.strip(),
                        "register": register_number.strip(),
                        "class": student_class.strip(),
                    },
                    "smiles": report_smiles.strip(),
                    "name": report_name,
                }

    report_data = st.session_state.get("molecule_report_data")
    if report_data:
        report_mol = Chem.MolFromSmiles(report_data["smiles"])
        report_properties = calculate_properties(report_mol)
        st.success("Your report is ready.")
        st.subheader("Student Details")
        st.write(f"**Name:** {report_data['student']['name']}")
        st.write(f"**Register Number:** {report_data['student']['register']}")
        st.write("**Department:** CSE W/S AIML")
        st.write(f"**Class:** {report_data['student']['class']}")
        st.subheader(f"1. Molecule Details: {report_data['name']}")
        st.write(f"**Input SMILES:** {report_data['smiles']}")
        st.write(f"**Canonical SMILES:** {Chem.MolToSmiles(report_mol)}")
        st.write(f"**Molecular Formula:** {report_properties['Formula']}")
        structure_col_2d, structure_col_3d = st.columns(2)
        with structure_col_2d:
            st.image(Draw.MolToImage(report_mol, size=(450, 350)), caption="2D molecular connectivity", use_container_width=True)
        with structure_col_3d:
            report_mol_3d, geometry_error = generate_3d_molecule(report_data["smiles"], show_hydrogens=True)
            if report_mol_3d is not None:
                st.caption("3D molecular structure (computed ball-and-stick geometry)")
                show_3d_viewer(report_mol_3d, "Ball and Stick")
            else:
                st.info(geometry_error or "3D geometry could not be generated.")
        st.subheader("2. Complete Molecular Properties and Interpretation")
        st.dataframe(
            pd.DataFrame([{"Property": key, "Value": value} for key, value in report_properties.items()]),
            use_container_width=True,
            hide_index=True,
        )
        pdf_data = build_molecule_pdf(
            report_data["student"], report_data["name"],
            report_data["smiles"], report_mol, report_properties, report_mol_3d
        )
        safe_name = "_".join(report_data["student"]["name"].split()) or "student"
        st.download_button(
            "Download Molecule Report (PDF)",
            data=pdf_data,
            file_name=f"{safe_name}_molecule_report.pdf",
            mime="application/pdf",
            type="primary",
        )

# =========================================================
# 7. SINGLE MOLECULE ANALYSIS
# =========================================================

elif page == "🧬 Single Molecule":

    st.title("🧬 Single Molecule Analysis")
    st.write("Choose a molecule or enter your own SMILES string.")

    col_search, col_select = st.columns(2)

    with col_search:
        search_smiles = st.text_input(
            "Enter SMILES",
            placeholder="Example: CC(=O)O",
            key="single_smiles"
        )

    with col_select:
        selected_name = st.selectbox(
            "Choose a molecule",
            list(molecules.keys()),
            key="single_molecule"
        )

    if search_smiles.strip():
        smiles = search_smiles.strip()
        molecule_name = "Custom molecule"
    else:
        smiles = molecules[selected_name]
        molecule_name = selected_name

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        st.error(
            "Invalid SMILES string. Check the input and try again."
        )

    else:
        st.success(f"Valid structure: {molecule_name}")

        left, right = st.columns(2)

        with left:
            st.subheader("2D Molecular Structure")

            image = Draw.MolToImage(
                mol,
                size=(450, 350)
            )

            st.image(
                image,
                caption=molecule_name,
                use_container_width=True
            )

        with right:
            st.subheader("Molecular Information")

            st.write(f"**Name:** {molecule_name}")
            st.code(smiles, language=None)

            properties = calculate_properties(mol)

            st.write(f"**Formula:** {properties['Formula']}")
            st.write(
                f"**Molecular Weight:** "
                f"{properties['Molecular Weight']} g/mol"
            )
            st.write(f"**LogP:** {properties['LogP']}")
            st.write(f"**TPSA:** {properties['TPSA']} Å²")
            st.write(
                f"**Hydrogen Bond Donors:** "
                f"{properties['H-Bond Donors']}"
            )
            st.write(
                f"**Hydrogen Bond Acceptors:** "
                f"{properties['H-Bond Acceptors']}"
            )
            st.write(
                f"**Rotatable Bonds:** "
                f"{properties['Rotatable Bonds']}"
            )
            st.write(f"**Heavy Atoms:** {properties['Heavy Atoms']}")
            st.write(f"**Ring Count:** {properties['Ring Count']}")

        report = pd.DataFrame(
            [{"Molecule": molecule_name, "SMILES": smiles, **properties}]
        )

        st.download_button(
            "Download Molecule Report (CSV)",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="molecule_report.csv",
            mime="text/csv"
        )


# =========================================================
# 7. BATCH MOLECULE ANALYSIS
# =========================================================

elif page == "📊 Batch Analysis":

    st.title("📊 Batch Molecule Analysis")
    st.write("Enter one SMILES string per line.")

    examples = "CCO\nCC(=O)O\nc1ccccc1"

    text = st.text_area(
        "Molecule list",
        value=examples,
        height=160
    )

    if st.button("Analyze Molecules"):

        rows = []

        for line in text.splitlines():

            smiles_value = line.strip()

            if not smiles_value:
                continue

            mol = Chem.MolFromSmiles(smiles_value)

            if mol is None:
                rows.append({
                    "SMILES": smiles_value,
                    "Status": "Invalid"
                })
                continue

            rows.append({
                "SMILES": smiles_value,
                "Status": "Valid",
                **calculate_properties(mol)
            })

        if rows:
            df = pd.DataFrame(rows)

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Results as CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="molecule_properties.csv",
                mime="text/csv"
            )

            valid_count = sum(
                row["Status"] == "Valid" for row in rows
            )

            invalid_count = len(rows) - valid_count

            st.success(
                f"Processed {len(rows)} entries: "
                f"{valid_count} valid, {invalid_count} invalid."
            )

        else:
            st.warning("Please enter at least one SMILES string.")


# =========================================================
# 8. INTERACTIVE 3D MOLECULE VIEWER
# =========================================================

elif page == "🧊 3D Viewer":

    st.title("🧊 Interactive 3D Molecule Viewer")

    st.write(
        "Generate a 3D molecular geometry and explore it "
        "using different visualization styles."
    )

    col1, col2 = st.columns(2)

    with col1:
        viewer_name = st.selectbox(
            "Choose a molecule",
            list(molecules.keys()),
            key="viewer_molecule"
        )

    with col2:
        display_style = st.selectbox(
            "Visualization style",
            [
                "Ball and Stick",
                "Stick",
                "Space Filling",
                "Wireframe"
            ],
            key="viewer_style"
        )

    custom_3d_smiles = st.text_input(
        "Or enter a custom SMILES string (optional)",
        placeholder="Example: CCO",
        key="custom_3d_smiles"
    )

    show_hydrogens = st.checkbox(
        "Show hydrogen atoms",
        value=True,
        key="viewer_hydrogens"
    )

    if custom_3d_smiles.strip():
        smiles_3d = custom_3d_smiles.strip()
        name_3d = "Custom molecule"
    else:
        smiles_3d = molecules[viewer_name]
        name_3d = viewer_name

    if st.button("Generate 3D Structure", type="primary"):

        with st.spinner("Generating and optimizing 3D geometry..."):

            mol_3d, error_message = generate_3d_molecule(
                smiles_3d,
                show_hydrogens=show_hydrogens
            )

            if error_message:
                st.error(error_message)

            elif mol_3d is not None:

                st.subheader(f"3D Structure: {name_3d}")

                try:
                    show_3d_viewer(
                        mol_3d,
                        display_style
                    )

                    st.success(
                        f"3D structure generated using "
                        f"the {display_style} style."
                    )

                    st.caption(
                        "Rotate the molecule by dragging it, "
                        "and zoom using your mouse wheel. "
                        "This is a computed molecular geometry, "
                        "not an experimentally determined structure."
                    )

                    mol_block = Chem.MolToMolBlock(mol_3d)

                    st.download_button(
                        "Download 3D Structure (.mol)",
                        data=mol_block,
                        file_name="molecule_3d.mol",
                        mime="chemical/x-mdl-molfile"
                    )

                except Exception as error:
                    st.error(
                        f"Unable to display the 3D structure: {error}"
                    )
                    
# =========================================================
# 9. FOOTER
# =========================================================

st.divider()

st.caption(
    "Molecular AI Studio | Molecular descriptors calculated "
    "using RDKit. Calculated descriptors are approximate and may vary based on the "
    "molecule, environment, and calculation method."
)


