"""Generate realistic PDF and CSV datasets for the two ForgeAI demonstrations."""
from __future__ import annotations

import csv
from pathlib import Path


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_text_pdf(path: Path, pages: list[list[str]], title: str) -> None:
    """Write a clean, multi-page searchable PDF using standard Helvetica Type1 font."""
    path.parent.mkdir(parents=True, exist_ok=True)
    objects: list[bytes] = []

    def add_obj(body: str) -> int:
        objects.append(body.encode("latin-1", errors="replace"))
        return len(objects)

    catalog_id = add_obj("")  # placeholder 1
    pages_id = add_obj("")    # placeholder 2
    font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    bold_font_id = add_obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: list[int] = []
    for p_idx, lines in enumerate(pages, start=1):
        stream_cmds = ["BT", "/F2 13 Tf", "50 755 Td", f"({_pdf_escape(title)} - Page {p_idx}) Tj", "/F1 10 Tf", "0 -24 Td"]
        for line in lines:
            wrapped = _wrap_line(line, max_chars=88)
            for w in wrapped:
                stream_cmds.append(f"({_pdf_escape(w)}) Tj")
                stream_cmds.append("0 -14 Td")
            stream_cmds.append("0 -4 Td")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1", errors="replace")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n{stream_bytes.decode('latin-1')}\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R /F2 {bold_font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1")
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(f"{idx} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n")

    xref_offset = sum(len(p) for p in pdf_parts)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref.append(f"{off:010d} 00000 n \n")
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    pdf_parts.append("".join(xref).encode("latin-1"))
    pdf_parts.append(trailer.encode("latin-1"))
    path.write_bytes(b"".join(pdf_parts))


def _wrap_line(line: str, max_chars: int = 88) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    words = line.split(" ")
    out: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = f"{cur} {w}".strip()
        else:
            if cur:
                out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out or [""]


def build_hr_docs(root: Path) -> None:
    hr_dir = root / "demo_hr_docs"
    hr_dir.mkdir(parents=True, exist_ok=True)

    write_text_pdf(
        hr_dir / "shore_leave_and_rotation_policy.pdf",
        title="OceanLine Maritime - Shore Staff Leave & Rotation Policy (HR-POL-01)",
        pages=[
            [
                "1. Purpose and Eligibility",
                "This policy applies to all permanent full-time shore staff employed across OceanLine Maritime Services regional offices (Operations, Crewing, Finance, HSSE, and Technical).",
                "2. Annual Paid Leave",
                "Permanent shore staff accrue 24 working days of paid annual leave per calendar year (2.0 days per month). Probationary employees accrue leave from day one but may only take annual leave after completing 90 days of service unless approved by HR.",
                "Up to 5 unused annual leave days may be carried forward into Q1 of the following year and must be used on or before March 31. Any carried-over days unused after March 31 expire automatically without cash payout.",
                "3. Sick and Medical Leave",
                "Shore staff are entitled to 12 days of paid sick leave per year. For absences of 1 to 2 consecutive working days, self-certification in the HR portal is sufficient. Absences of 3 or more consecutive working days require a licensed physician's medical certificate submitted within 48 hours of returning to work.",
            ],
            [
                "4. Parental and Bereavement Leave",
                "Primary caregivers receive 16 weeks of 100% paid parental leave within 12 months of birth or adoption. Secondary caregivers receive 4 weeks of paid parental leave. Employees receive 5 working days of paid bereavement leave for immediate family members.",
                "5. Shore-to-Vessel Inspection Rotation Allowance",
                "Technical superintendents and shore auditors required to board active vessels in port or at anchorage for more than 4 consecutive days receive 1 compensatory day off in lieu for every weekend or public holiday spent onboard, to be redeemed within 60 days.",
                "Expenses incurred during vessel boarding assignments (meals, port transfers, lodging) are governed by the Travel and Expense Reimbursement Policy (HR-POL-02).",
                "6. Public Holiday Substitution",
                "Shore staff required by a department head to cover live vessel emergencies on a gazetted public holiday receive both 1.5x overtime credit (for non-exempt grades) and 1 substitute day off.",
            ],
        ],
    )

    write_text_pdf(
        hr_dir / "travel_and_expense_reimbursement.pdf",
        title="OceanLine Maritime - Travel & Expense Reimbursement Policy (HR-POL-02)",
        pages=[
            [
                "1. Scope and Pre-Approval",
                "All business travel for shore staff exceeding $300 total estimated cost requires written manager pre-approval at least 5 business days prior to departure, except urgent vessel breakdown dispatches approved verbally by the Fleet Director and logged within 24 hours.",
                "2. Per-Diem Meal Ceilings",
                "Reimbursement is based on actual itemized receipts up to daily caps: $65 USD per day for domestic travel and $95 USD per day for international travel. Alcoholic beverages, minibar charges, and tobacco are strictly non-reimbursable.",
                "3. Lodging Ceilings",
                "Standard hotel reimbursement ceiling is $180 USD per night including taxes. For designated Tier-1 Maritime Hub cities (Singapore, Rotterdam, London, Tokyo, and Houston), the nightly hotel ceiling is $260 USD.",
            ],
            [
                "4. Air and Rail Transport",
                "Flights with scheduled duration under 6 hours must be booked in Economy Class. Premium Economy is permitted for single-leg flights of 6 hours or longer. Business Class is restricted to VP-grade and above or medical exemptions approved by HR.",
                "5. Submission Deadlines and Payout",
                "All expense claims with legible itemized receipts must be submitted in the Expense Portal within 14 calendar days of trip completion. Claims submitted later than 30 days require CFO sign-off. Approved claims are paid in the next bi-weekly payroll cycle.",
                "6. Vessel Inspection Travel Overlap",
                "When shore staff travel for vessel boarding inspections covered under HR-POL-01, port launch fees and safety PPE rentals are fully reimbursable as operational expenses separate from the daily meal cap.",
            ],
        ],
    )

    write_text_pdf(
        hr_dir / "remote_work_and_conduct_policy.pdf",
        title="OceanLine Maritime - Hybrid Work & Code of Conduct (HR-POL-03)",
        pages=[
            [
                "1. Hybrid Work Schedule",
                "Shore staff follow a 3-2 hybrid model: Tuesday, Wednesday, and Thursday are mandatory in-office collaboration days at the assigned shore office. Monday and Friday may be worked remotely with manager alignment, except during quarterly audit weeks.",
                "2. Home Office Ergonomic Stipend",
                "Confirmed shore staff are eligible for a one-time ergonomic equipment stipend of up to $450 USD every 24 months for a desk chair, external monitor, or keyboard. Claims require itemized receipts and are processed through the HR-POL-02 Expense Portal.",
                "3. Information Security While Remote",
                "Staff working remotely must connect via the corporate WireGuard VPN, lock screens when unattended, and never store crew personal data or vessel manifests on personal USB drives or unapproved cloud storage.",
            ],
            [
                "4. Conflict of Interest and Gifts",
                "Employees must disclose any financial interest, family relationship, or side consultancy involving marine suppliers, port agents, or shipyards in writing to Compliance within 10 business days. Gifts or hospitality valued above $50 USD from vendors must be declined or surrendered to HR.",
                "5. Disciplinary Escalation",
                "Policy breaches follow three escalation tiers: Tier 1 (verbal coaching), Tier 2 (formal written warning active for 12 months), and Tier 3 (suspension or termination for gross misconduct such as falsifying expense receipts, data exfiltration, or safety violations).",
            ],
        ],
    )


def build_spares_docs(root: Path) -> None:
    sp_dir = root / "demo_spares_docs"
    sp_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        ["part_id", "part_name", "subsystem", "unit_price_usd", "stock_qty", "min_reorder_qty", "lead_time_days", "supplier_id", "supplier_name", "hazmat_class"],
        ["SP-101", "Main Engine Fuel Injector Nozzle", "Propulsion", "245.00", "14", "6", "7", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
        ["SP-102", "Cylinder Head Gasket Kit", "Propulsion", "380.00", "5", "4", "10", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
        ["SP-103", "Turbocharger Thrust Bearing Set", "Propulsion", "1120.00", "2", "2", "14", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
        ["SP-104", "Piston Ring Compression Set", "Propulsion", "490.00", "8", "4", "9", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
        ["SP-201", "Bilge Pump Bronze Impeller", "Aux Machinery", "165.00", "19", "8", "5", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-202", "Ballast Butterfly Valve Actuator", "Ballast System", "640.00", "4", "3", "12", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-203", "Cooling Sea Water Pump Mechanical Seal", "Aux Machinery", "88.50", "28", "10", "4", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-204", "Lube Oil Duplex Filter Cartridge", "Lubrication", "42.00", "45", "20", "3", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-205", "Steering Gear Hydraulic Hose Assembly", "Deck & Steering", "310.00", "6", "4", "6", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-301", "Refrigerant R404A Cylinder 10kg", "HVAC & Reefer", "195.00", "7", "5", "8", "SUP-PACIFIC", "Pacific Marine Supply", "Class 2.2"],
        ["SP-302", "Lithium Battery Pack for GMDSS EPIRB", "Navigation & Safety", "275.00", "9", "4", "11", "SUP-PACIFIC", "Pacific Marine Supply", "Class 9"],
        ["SP-303", "CO2 Fire Suppression Pilot Solenoid", "Fire Safety", "415.00", "3", "2", "10", "SUP-PACIFIC", "Pacific Marine Supply", "Class 2.2"],
        ["SP-304", "Radar Magnetron X-Band 25kW", "Navigation & Safety", "1850.00", "1", "2", "18", "SUP-PACIFIC", "Pacific Marine Supply", "None"],
        ["SP-305", "Oily Water Separator Coalescer Element", "Environmental", "225.00", "11", "6", "6", "SUP-PACIFIC", "Pacific Marine Supply", "None"],
        ["SP-306", "Emergency Generator AVR Module", "Electrical", "530.00", "3", "2", "9", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
        ["SP-307", "Boiler Sight Glass High-Pressure Kit", "Steam & Boiler", "135.00", "12", "5", "5", "SUP-BALTIC", "Baltic Valve & Pump Co", "None"],
        ["SP-308", "Marine Anti-Seize Copper Compound 5kg", "Consumables", "78.00", "16", "6", "4", "SUP-PACIFIC", "Pacific Marine Supply", "Class 3"],
        ["SP-309", "Shaft Line Stern Tube Lip Seal", "Propulsion", "960.00", "2", "2", "15", "SUP-NORDIC", "Nordic Marine Engineering", "None"],
    ]

    with (sp_dir / "spares_catalogue.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    write_text_pdf(
        sp_dir / "supplier_terms_and_sla.pdf",
        title="OceanLine Procurement - Approved Supplier Terms & SLA (PROC-SLA-01)",
        pages=[
            [
                "1. Approved Supplier Commercial Terms",
                "SUP-NORDIC (Nordic Marine Engineering): Payment terms Net-30. Orders with gross merchandise subtotal of $2,500 USD or more qualify for a 5% volume discount. Standard OEM warranty is 12 months from vessel delivery.",
                "SUP-BALTIC (Baltic Valve & Pump Co): Payment terms Net-45. Ordering 10 or more units of the same SKU in a single PO qualifies for a 3% unit-price discount. Standard warranty is 12 months on valves/actuators and 6 months on elastomeric seals.",
                "SUP-PACIFIC (Pacific Marine Supply): Payment terms Net-30. No standard volume discount. Urgent air-freight expedite service reduces standard lead time by 50% (rounded up) for a mandatory 12% expedite surcharge on merchandise subtotal.",
            ],
            [
                "2. Dangerous Goods and Hazmat Handling",
                "Any line item in spares_catalogue.csv with a hazmat_class other than 'None' (such as Class 2.2, Class 3, or Class 9) incurs a flat $120 USD Dangerous Goods documentation and port-handling fee per purchase order, regardless of supplier.",
                "3. Warranty Claims and Defective Returns",
                "Defective spares discovered within warranty must be reported with photographs and Chief Engineer log extract within 15 days. Suppliers must ship replacement units within 5 business days at supplier cost.",
            ],
        ],
    )

    write_text_pdf(
        sp_dir / "vessel_procurement_sop.pdf",
        title="OceanLine Procurement - Vessel Spares Purchase SOP (PROC-SOP-02)",
        pages=[
            [
                "1. Purchase Order Approval Authority Matrix",
                "Total Purchase Order value (after discounts and including hazmat/expedite fees) determines required sign-off:",
                "- Up to $3,000 USD: Marine Superintendent approval.",
                "- $3,001 to $15,000 USD: Fleet Technical Manager approval.",
                "- Above $15,000 USD: VP of Fleet Operations approval.",
                "2. Competitive Quoting Rule",
                "Any non-emergency purchase order exceeding $5,000 USD requires at least 3 competitive vendor quotes attached in the ERP, unless the part is classified as sole-source OEM propulsion or navigation equipment.",
            ],
            [
                "3. Emergency Vessel Off-Hire Priority",
                "If a vessel faces imminent port state detention or off-hire due to a missing critical spare (stock_qty below min_reorder_qty or zero onboard spares), the Fleet Technical Manager may authorize immediate single-source procurement and air-freight expediting up to $15,000 USD.",
                "4. Port Receiving Inspection Rules",
                "Shore logistics coordinators must verify class certificates (DNV, Lloyd's Register, or ABS where applicable) and intact OEM tamper seals before signing delivery notes. Shipments missing class documentation or with broken seals must be quarantined and rejected.",
            ],
        ],
    )


def build_spares_v2_for_regression(root: Path) -> None:
    """Create an updated spares folder (simulating price + policy change) for regression mode testing."""
    v2_dir = root / "demo_spares_docs_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    src_dir = root / "demo_spares_docs"
    for item in src_dir.iterdir():
        if item.name == "spares_catalogue.csv":
            txt = item.read_text(encoding="utf-8")
            # Simulate price increase & stock drop on SP-101 and SP-201
            txt = txt.replace("SP-101,Main Engine Fuel Injector Nozzle,Propulsion,245.00,14", "SP-101,Main Engine Fuel Injector Nozzle,Propulsion,295.00,3")
            txt = txt.replace("SP-201,Bilge Pump Bronze Impeller,Aux Machinery,165.00,19", "SP-201,Bilge Pump Bronze Impeller,Aux Machinery,190.00,12")
            (v2_dir / item.name).write_text(txt, encoding="utf-8")
        else:
            (v2_dir / item.name).write_bytes(item.read_bytes())


if __name__ == "__main__":
    data_root = Path(__file__).resolve().parent
    build_hr_docs(data_root)
    build_spares_docs(data_root)
    build_spares_v2_for_regression(data_root)
    print("Generated demo_hr_docs, demo_spares_docs, and demo_spares_docs_v2.")
