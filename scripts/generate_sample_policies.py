"""Generate two short FICTIONAL sample health insurance policy PDFs for testing.

Usage:
    python scripts/generate_sample_policies.py

Outputs:
    sample_docs/sample_policy_a_aurora_shield.pdf  (includes numbered clauses)
    sample_docs/sample_policy_b_horizon_care.pdf   (plain headings, no clause numbers)
"""
from pathlib import Path

from fpdf import FPDF

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


class PolicyPDF(FPDF):
    """Simple readable PDF template with a fictional-sample watermark header."""

    def __init__(self, policy_title: str):
        super().__init__()
        self.policy_title = policy_title
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(140, 40, 40)
        self.cell(
            0,
            6,
            "FICTIONAL SAMPLE POLICY - FOR SOFTWARE TESTING ONLY (NOT A REAL INSURANCE CONTRACT)",
            align="C",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        self.set_font("Helvetica", "", 8)
        self.set_text_color(90, 90, 90)
        self.cell(0, 5, self.policy_title, align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
        self.set_text_color(20, 20, 20)

    def footer(self):
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def add_section_heading(self, text: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 50, 95)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(20, 20, 20)
        self.ln(1)

    def add_body(self, text: str):
        self.set_font("Helvetica", "", 10.5)
        self.multi_cell(0, 6, text)
        self.ln(2)


def build_aurora_shield(out_path: Path):
    """Policy A: uses explicit clause numbers (Clause X.Y)."""
    pdf = PolicyPDF("Aurora Shield Basic Health Policy (Policy No: AS-TEST-001)")

    # Page 1: Coverage
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Aurora Shield Basic Health Policy", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Insurer: Aurora Sample Mutual (Fictional) | Sum Insured: USD 100,000 per year", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Annual Deductible: USD 1,000 | Co-pay: 20% for out-of-network care", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.add_section_heading("Section 1: Coverage and Benefits")
    pdf.add_body(
        "Clause 1.1 Inpatient Hospitalization. This policy covers medically necessary "
        "inpatient hospitalization for at least 24 continuous hours, including nursing fees, "
        "surgeon fees, operating theater charges, and prescribed inpatient medicines, up to "
        "the annual sum insured of USD 100,000."
    )
    pdf.add_body(
        "Clause 1.2 Room Rent Limit. Standard private room charges are covered up to "
        "USD 350 per day. Intensive Care Unit (ICU) charges are covered up to USD 800 per day. "
        "If the insured selects a higher room category, the difference is payable by the insured."
    )
    pdf.add_body(
        "Clause 1.3 Pre- and Post-Hospitalization. Eligible diagnostic tests and doctor "
        "consultations incurred up to 30 days before admission and 60 days after discharge "
        "for the same condition are reimbursed."
    )
    pdf.add_body(
        "Clause 1.4 Emergency Ambulance. Ground ambulance transport to the nearest equipped "
        "hospital is covered up to USD 500 per hospitalization event. Air ambulance is not covered."
    )

    # Page 2: Exclusions
    pdf.add_page()
    pdf.add_section_heading("Section 2: Exclusions")
    pdf.add_body(
        "Clause 2.1 Cosmetic and Aesthetic Procedures. Any surgery or treatment primarily "
        "for cosmetic, aesthetic, or weight-loss purposes is excluded, unless required due "
        "to an accidental injury covered under this policy."
    )
    pdf.add_body(
        "Clause 2.2 Dental and Vision Care. Routine dental treatments, braces, eyeglasses, "
        "contact lenses, and refractive eye surgeries are excluded, except emergency dental "
        "treatment caused by a documented accident."
    )
    pdf.add_body(
        "Clause 2.3 Hazardous Activities. Injuries resulting from participation in "
        "professional sports, skydiving, scuba diving below 10 meters, or racing of motorized "
        "vehicles are excluded."
    )
    pdf.add_body(
        "Clause 2.4 Experimental Treatments. Unproven, experimental, or investigational "
        "therapies not approved by the relevant national medical authority are excluded."
    )

    # Page 3: Waiting Periods & Claim Conditions
    pdf.add_page()
    pdf.add_section_heading("Section 3: Waiting Periods")
    pdf.add_body(
        "Clause 3.1 Initial Waiting Period. A general waiting period of 30 days applies "
        "from the policy start date for all illnesses. Accidental injuries are covered from day one."
    )
    pdf.add_body(
        "Clause 3.2 Pre-Existing Conditions. Any illness or condition diagnosed or treated "
        "within 48 months prior to policy inception is subject to a waiting period of 36 months "
        "of continuous coverage."
    )
    pdf.add_body(
        "Clause 3.3 Specified Procedures. A waiting period of 24 months applies to cataract "
        "surgery, knee replacement, hernia repair, and kidney stone procedures."
    )

    pdf.add_section_heading("Section 4: Claim Conditions")
    pdf.add_body(
        "Clause 4.1 Notice of Claim. For planned hospitalizations, the insured must notify "
        "the insurer at least 72 hours prior to admission. For emergencies, notification must "
        "be made within 48 hours of admission."
    )
    pdf.add_body(
        "Clause 4.2 Document Submission Deadline. Completed claim forms, itemized hospital "
        "bills, discharge summaries, and diagnostic reports must be submitted within 30 days "
        "after hospital discharge. Late submissions without written justification may be declined."
    )
    pdf.add_body(
        "Clause 4.3 Claim Settlement Timeline. Valid claims with complete documentation are "
        "settled within 21 business days of receipt."
    )

    pdf.output(str(out_path))


def build_horizon_care(out_path: Path):
    """Policy B: intentionally uses plain unnumbered headings (no clause numbers)."""
    pdf = PolicyPDF("Horizon Care Plus Health Policy (Policy No: HC-TEST-002)")

    # Page 1: Coverage
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Horizon Care Plus Health Policy", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Insurer: Horizon Sample Assurance (Fictional) | Annual Limit: USD 250,000", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, "Annual Deductible: USD 500 | Co-pay: 10% for out-of-network care", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.add_section_heading("Coverage Overview")
    pdf.add_body(
        "Hospitalization Benefits. Horizon Care Plus pays for medically necessary inpatient "
        "hospital care lasting 12 hours or longer, including nursing, surgeon fees, anesthesia, "
        "operating room expenses, and prescription medications given during the stay, up to "
        "the annual limit of USD 250,000."
    )
    pdf.add_body(
        "Room and Intensive Care. Single private rooms have no daily dollar cap up to the "
        "standard hospital tariff. Intensive Care Unit expenses are covered in full within "
        "the annual limit."
    )
    pdf.add_body(
        "Recovery and Follow-Up Care. Covered outpatient diagnostics and doctor visits are "
        "reimbursed for 45 days before admission and 90 days after discharge when directly "
        "linked to the hospitalized condition."
    )
    pdf.add_body(
        "Ambulance Services. Ground ambulance is covered up to USD 1,000 per event. "
        "Emergency air ambulance is covered up to USD 10,000 per policy year when approved "
        "by the medical assistance team."
    )
    pdf.add_body(
        "Maternity Benefit. Routine and surgical maternity care is covered up to USD 5,000 "
        "per policy year after completing the applicable waiting period."
    )

    # Page 2: Exclusions
    pdf.add_page()
    pdf.add_section_heading("What Is Not Covered")
    pdf.add_body(
        "Cosmetic Surgery. Elective cosmetic procedures and non-medical enhancements are "
        "not covered. Reconstructive surgery after an accident or cancer surgery is eligible."
    )
    pdf.add_body(
        "Dental Coverage. Routine cleanings, fillings, and orthodontics are excluded. "
        "Hospital-based oral surgery following accidental injury is covered."
    )
    pdf.add_body(
        "Adventure Sports. Competitive racing, hang-gliding, and uncertified scuba diving "
        "are excluded. Recreational hiking and certified scuba diving down to 18 meters are covered."
    )
    pdf.add_body(
        "Self-Inflicted Injury and Substance Abuse. Treatment arising from intentional "
        "self-harm, alcohol misuse, or illegal drug use is not covered."
    )

    # Page 3: Waiting Periods & Claim Process
    pdf.add_page()
    pdf.add_section_heading("Waiting Periods")
    pdf.add_body(
        "General Waiting Period. Illnesses are subject to a 15-day waiting period after the "
        "effective date. Accidental injuries have no waiting period."
    )
    pdf.add_body(
        "Pre-Existing Medical Conditions. Conditions diagnosed or treated within 36 months "
        "before enrollment are covered after 24 months of uninterrupted coverage."
    )
    pdf.add_body(
        "Maternity Waiting Period. Maternity benefits require 12 months of continuous "
        "coverage before delivery expenses become eligible."
    )
    pdf.add_body(
        "Specific Surgical Waiting Period. Cataract, hernia, and joint replacement surgeries "
        "have a 12-month waiting period from initial enrollment."
    )

    pdf.add_section_heading("How to File a Claim")
    pdf.add_body(
        "Pre-Authorization Notice. Planned admissions require pre-authorization at least "
        "48 hours in advance. Emergency admissions must be reported within 24 hours."
    )
    pdf.add_body(
        "Claim Filing Window. Policyholders have 60 days from the discharge date to submit "
        "the signed claim form, itemized invoices, discharge summary, and payment receipts."
    )
    pdf.add_body(
        "Processing Time. Complete claims are reviewed and paid within 10 business days "
        "via electronic bank transfer."
    )

    pdf.output(str(out_path))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p1 = OUT_DIR / "sample_policy_a_aurora_shield.pdf"
    p2 = OUT_DIR / "sample_policy_b_horizon_care.pdf"
    build_aurora_shield(p1)
    build_horizon_care(p2)
    print(f"Created {p1}")
    print(f"Created {p2}")


if __name__ == "__main__":
    main()
