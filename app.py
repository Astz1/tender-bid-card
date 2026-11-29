import io
import os
import tempfile
from typing import List, Optional, Literal

import fitz  # PyMuPDF
import streamlit as st
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# =====================================================================
# 1. PYDANTIC SCHEMA (Enforced via Gemini response_schema)
# =====================================================================

class CitedField(BaseModel):
    value: str = Field(
        description="Clean extracted value, amount, or rule. Use 'Not Specified' if absent."
    )
    page_number: Optional[int] = Field(
        default=None,
        description="1-indexed PDF page number where this fact appears."
    )
    clause_ref: Optional[str] = Field(
        default=None,
        description="Section, clause, or table column reference (e.g., 'NIT Col 6' or 'Cl 4.2')."
    )
    verbatim_quote: Optional[str] = Field(
        default=None,
        description="Exact 8-20 word quote from the PDF proving this value."
    )
    box_2d: Optional[List[int]] = Field(
        default=None,
        description="2D bounding box [ymin, xmin, ymax, xmax] on a 0 to 1000 scale locating this exact value/row on the page."
    )
    confidence: Literal["HIGH", "MEDIUM", "LOW_BLURRY_SCAN"] = Field(
        description="Set to LOW_BLURRY_SCAN if a stamp overlaps or the scan is blurry."
    )


class HeaderSummary(BaseModel):
    tender_id_or_nit_no: str = Field(description="Official Tender ID, NIT Number, or GeM Bid Number.")
    issuing_authority: str = Field(description="Department, PSU, or Ministry issuing the tender.")
    work_title: str = Field(description="Concise summary of the Name of Work or items to be supplied.")
    location_of_work: str = Field(description="City, district, or site location.")
    tender_category: Literal["WORKS", "GOODS_SUPPLY", "SERVICES", "COMPOSITE"]
    estimated_cost_inr: CitedField = Field(description="Estimated tender value in INR.")
    bid_submission_deadline: CitedField = Field(description="Exact date and time for final online submission.")
    pre_bid_meeting_date: Optional[str] = Field(default=None, description="Date/time of pre-bid meeting if applicable.")
    contract_duration: str = Field(description="Completion period in days or months.")


class QuickBadges(BaseModel):
    msme_emd_exemption: Literal["ALLOWED", "NOT_ALLOWED_WORKS_TENDER", "NOT_MENTIONED"] = Field(
        description="Whether MSME/Udyam exemption applies to EMD."
    )
    physical_hardcopy_required: bool = Field(
        description="True if bidder must physically submit/courier original EMD, affidavit, or documents."
    )
    mandatory_site_visit: bool = Field(
        description="True if a signed site visit certificate is mandatory."
    )
    oem_maf_required: bool = Field(
        description="True if Manufacturer Authorization Form (MAF) or dealership certificate is required."
    )
    jv_consortium_allowed: Literal["YES", "NO", "NOT_MENTIONED"]


class FinancialEligibility(BaseModel):
    emd_amount: CitedField = Field(description="Earnest Money Deposit amount in INR and percentage.")
    emd_payment_modes: List[str] = Field(description="Allowed modes: e.g., FDR, BG, DD, NEFT, Online Portal.")
    emd_payable_to: str = Field(description="Exact designation/account in whose favour EMD is made.")
    tender_fee: CitedField = Field(description="Non-refundable tender document fee.")
    min_average_annual_turnover: CitedField = Field(description="Minimum required average annual turnover and applicable FYs.")
    solvency_or_net_worth: CitedField = Field(description="Bank solvency amount or net worth requirement.")
    bid_capacity_formula_required: bool = Field(description="True if Bid Capacity formula (A*N*2 - B) is required.")
    performance_security_percent: str = Field(description="Performance Bank Guarantee (PBG) + Security Deposit percentage.")


class ExperienceCriteria(BaseModel):
    similar_work_definition: CitedField = Field(description="Exact definition of what qualifies as 'Similar Work'.")
    lookback_period_years: str = Field(description="Number of past years considered (e.g., 'Last 7 years').")
    one_work_value: Optional[str] = Field(default=None, description="80% rule value or single work threshold.")
    two_works_value: Optional[str] = Field(default=None, description="50% or 60% rule value for two works.")
    three_works_value: Optional[str] = Field(default=None, description="40% rule value for three works.")
    private_work_experience_accepted: Literal["YES", "NO_GOVT_PSU_ONLY", "UNCLEAR"]


class MandatoryDocument(BaseModel):
    document_name: str = Field(description="Name of required certificate, annexure, or registration.")
    special_instruction: str = Field(description="Format rule, e.g., 'On ₹100 stamp paper', 'CA UDIN required'.")
    page_number: int


class RedFlagTrap(BaseModel):
    trap_category: Literal[
        "HARDCOPY_SUBMISSION",
        "SAMPLE_APPROVAL",
        "STRICT_OEM_LOCKIN",
        "LONG_WARRANTY_DLP",
        "LOCAL_OFFICE_MANDATE",
        "HEAVY_LIQUIDATED_DAMAGES",
        "PRICE_ESCALATION_BLOCKED",
        "OTHER"
    ]
    headline: str = Field(description="3-5 word warning title.")
    explanation: str = Field(description="Plain-English explanation of how this clause can disqualify or hurt margins.")
    page_number: int
    clause_ref: str
    box_2d: Optional[List[int]] = Field(
        default=None,
        description="2D bounding box [ymin, xmin, ymax, xmax] on a 0 to 1000 scale locating this clause on page_number."
    )


class TenderBidCard(BaseModel):
    header: HeaderSummary
    badges: QuickBadges
    financials: FinancialEligibility
    experience: ExperienceCriteria
    technical_cover_checklist: List[MandatoryDocument]
    red_flags_and_hidden_clauses: List[RedFlagTrap]
    boq_major_items_summary: List[str] = Field(
        description="Top 3 to 5 major items or scope deliverables with quantities if visible."
    )


# =====================================================================
# 2. PDF PAGE RENDERING & BOUNDING-BOX CROPPING ENGINE
# =====================================================================

@st.cache_data(show_spinner=False)
def render_cropped_verification(
    pdf_bytes: bytes,
    page_number: Optional[int],
    box_2d: Optional[List[int]] = None,
    pad_y_ratio: float = 0.08
) -> Optional[bytes]:
    """
    Renders the cited 1-indexed PDF page, draws a red highlight box around box_2d
    ([ymin, xmin, ymax, xmax] normalized 0-1000), and crops a full-width horizontal
    band so the user can read the entire table row or clause in context.
    """
    if not page_number or page_number < 1:
        return None

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if page_number > len(doc):
            return None

        page = doc[page_number - 1]
        # Render at 2x resolution for crisp text on blurry scans
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        w, h = img.size

        if box_2d and len(box_2d) == 4:
            ymin, xmin, ymax, xmax = box_2d
            # Validate normalized coordinates (0 to 1000)
            if 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000:
                x1, y1 = int((xmin / 1000.0) * w), int((ymin / 1000.0) * h)
                x2, y2 = int((xmax / 1000.0) * w), int((ymax / 1000.0) * h)

                # Draw red verification box around exact target figure/clause
                draw = ImageDraw.Draw(img)
                draw.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline="#DC2626", width=4)

                # Crop full page width with vertical padding for complete table row context
                pad_px = int(h * pad_y_ratio)
                crop_y1 = max(0, y1 - pad_px)
                crop_y2 = min(h, y2 + pad_px)
                img = img.crop((0, crop_y1, w, crop_y2))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        doc.close()
        return buf.getvalue()
    except Exception:
        return None


# =====================================================================
# 3. GEMINI API EXTRACTION PIPELINE
# =====================================================================

SYSTEM_PROMPT = """
You are an expert Indian Public Procurement & Tender Analyst specializing in CPPP (eProcure), GeM Custom Bids, CPWD, State PWD, and MES tenders.
Analyze the uploaded tender PDF and extract a 100% accurate TenderBidCard JSON.

CRITICAL INDIAN TENDER RULES:
1. NIT & SCC Override GCC: Always prioritize specific figures in the Notice Inviting Tender (NIT), Tender Data Sheet, and Special Conditions of Contract (SCC) over generic blanks in General Conditions of Contract (GCC).
2. Works vs. Goods MSME Rule: Under Indian procurement rules, MSME/Udyam EMD exemption normally applies only to Goods and Services, NOT to Works Contracts unless explicitly allowed in the NIT. Flag this accurately in `msme_emd_exemption`.
3. Anti-Hallucination & Bounding Boxes:
   - Never guess a number. Every CitedField and RedFlagTrap MUST include the 1-indexed `page_number` and `box_2d` ([ymin, xmin, ymax, xmax] on a 0 to 1000 scale) pointing to the exact row or paragraph on that page.
   - If a rubber stamp overlaps a number or the scan is smudged, set `confidence` to `LOW_BLURRY_SCAN` and state both possible readings in `value`.
"""

def analyze_tender_pdf(pdf_bytes: bytes, api_key: str, model_name: str) -> TenderBidCard:
    client = genai.Client(api_key=api_key)
    file_size_mb = len(pdf_bytes) / (1024 * 1024)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=TenderBidCard,
        temperature=0.1,
    )

    # Use direct inline bytes for PDFs under 15 MB; use File API for larger scans
    if file_size_mb <= 15.0:
        pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
        response = client.models.generate_content(
            model=model_name,
            contents=[
                pdf_part,
                "Extract the complete 1-Page Bid Eligibility Card with exact page numbers and 2D bounding boxes."
            ],
            config=config,
        )
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        try:
            uploaded_file = client.files.upload(
                file=tmp_path,
                config=types.UploadFileConfig(mime_type="application/pdf")
            )
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    uploaded_file,
                    "Extract the complete 1-Page Bid Eligibility Card with exact page numbers and 2D bounding boxes."
                ],
                config=config,
            )
            client.files.delete(name=uploaded_file.name)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    return TenderBidCard.model_validate_json(response.text)


# =====================================================================
# 4. UI HELPERS: VERIFICATION WIDGET & EXPORTS
# =====================================================================

def render_cited_field(label: str, field: CitedField, pdf_bytes: bytes):
    """Displays a key financial/eligibility metric with an inline cropped scan viewer."""
    conf_badge = (
        "🟢 High Confidence" if field.confidence == "HIGH"
        else "🟡 Medium Confidence" if field.confidence == "MEDIUM"
        else "🔴 Blurry Scan — Check Image!"
    )
    cite_str = f"Pg {field.page_number or '?'} | {field.clause_ref or 'Ref'}"

    st.markdown(f"**{label}:** `{field.value}`  \n*[{cite_str}] • {conf_badge}*")
    if field.verbatim_quote:
        st.caption(f"❝ {field.verbatim_quote} ❞")

    if field.page_number:
        with st.expander(f"🔍 View Scan Proof (Page {field.page_number})"):
            crop_bytes = render_cropped_verification(pdf_bytes, field.page_number, field.box_2d)
            if crop_bytes:
                st.image(crop_bytes, caption=f"Page {field.page_number} ({field.clause_ref}) — Red box marks extracted figure", use_container_width=True)
            else:
                st.info("Page preview unavailable.")


def generate_whatsapp_text(card: TenderBidCard) -> str:
    """Creates a clean WhatsApp-ready summary for contractors and CAs."""
    flags = "\n".join(
        [f"  ⚠️ *{f.headline}* (Pg {f.page_number}): {f.explanation}" for f in card.red_flags_and_hidden_clauses]
    ) or "  ✅ No unusual traps detected."
    docs = "\n".join(
        [f"  • {d.document_name} ({d.special_instruction}) [Pg {d.page_number}]" for d in card.technical_cover_checklist]
    )
    return f"""📋 *1-PAGE TENDER ELIGIBILITY CARD*
*Authority:* {card.header.issuing_authority}
*Tender ID:* {card.header.tender_id_or_nit_no}
*Work:* {card.header.work_title}
*Location:* {card.header.location_of_work}

💰 *KEY FINANCIALS*
• *Est. Cost:* {card.header.estimated_cost_inr.value} (Pg {card.header.estimated_cost_inr.page_number})
• *EMD:* {card.financials.emd_amount.value} (Pg {card.financials.emd_amount.page_number})
• *Min Turnover:* {card.financials.min_average_annual_turnover.value} (Pg {card.financials.min_average_annual_turnover.page_number})
• *Deadline:* {card.header.bid_submission_deadline.value}

⚡ *QUICK CHECKS*
• MSME EMD Exemption: *{card.badges.msme_emd_exemption}*
• Physical Hardcopy Drop: *{"YES (Mandatory)" if card.badges.physical_hardcopy_required else "No"}*
• Mandatory Site Visit: *{"YES" if card.badges.mandatory_site_visit else "No"}*

🚨 *RED FLAGS & TRAPS*
{flags}

📂 *COVER-1 CHECKLIST*
{docs}"""


def generate_printable_html(card: TenderBidCard) -> str:
    """Generates a standalone 1-page printable HTML card."""
    rows_docs = "".join(
        f"<li><b>{d.document_name}</b> — {d.special_instruction} <i>[Pg {d.page_number}]</i></li>"
        for d in card.technical_cover_checklist
    )
    rows_flags = "".join(
        f"<div style='margin-bottom:6px;padding:6px;background:#FEF2F2;border-left:4px solid #DC2626;'>"
        f"<b>⚠️ {f.headline} [Pg {f.page_number} | {f.clause_ref}]:</b> {f.explanation}</div>"
        for f in card.red_flags_and_hidden_clauses
    )
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Tender Card - {card.header.tender_id_or_nit_no}</title>
<style>
  body {{ font-family: Arial, sans-serif; font-size: 12px; color: #111; max-width: 820px; margin: 20px auto; }}
  .header {{ border-bottom: 2px solid #111; padding-bottom: 8px; margin-bottom: 10px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px; }}
  .box {{ border: 1px solid #ccc; padding: 8px; border-radius: 4px; }}
  h2 {{ margin: 0 0 4px 0; font-size: 16px; }}
  h3 {{ margin: 8px 0 4px 0; font-size: 13px; background: #f3f4f6; padding: 4px; }}
  .badge {{ display: inline-block; padding: 3px 8px; margin-right: 6px; border-radius: 4px; font-weight: bold; background: #e5e7eb; }}
  @media print {{ .no-print {{ display: none; }} }}
</style>
</head>
<body>
  <button class="no-print" onclick="window.print()" style="padding:8px 14px;margin-bottom:12px;cursor:pointer;">🖨️ Print / Save as 1-Page PDF</button>
  <div class="header">
    <h2>{card.header.issuing_authority} — {card.header.tender_id_or_nit_no}</h2>
    <div><b>Work:</b> {card.header.work_title} ({card.header.location_of_work})</div>
  </div>
  <div style="margin-bottom:10px;">
    <span class="badge">Est. Cost: {card.header.estimated_cost_inr.value}</span>
    <span class="badge">EMD: {card.financials.emd_amount.value}</span>
    <span class="badge">Deadline: {card.header.bid_submission_deadline.value}</span>
    <span class="badge">MSME Exemption: {card.badges.msme_emd_exemption}</span>
    <span class="badge">Hardcopy Drop: {"REQUIRED" if card.badges.physical_hardcopy_required else "NO"}</span>
  </div>
  <div class="grid">
    <div class="box">
      <h3>1. Financial Eligibility</h3>
      <b>Turnover:</b> {card.financials.min_average_annual_turnover.value} [Pg {card.financials.min_average_annual_turnover.page_number}]<br>
      <b>Solvency/Net Worth:</b> {card.financials.solvency_or_net_worth.value} [Pg {card.financials.solvency_or_net_worth.page_number}]<br>
      <b>Tender Fee:</b> {card.financials.tender_fee.value} | <b>PBG:</b> {card.financials.performance_security_percent}<br>
      <b>EMD Modes:</b> {", ".join(card.financials.emd_payment_modes)}
    </div>
    <div class="box">
      <h3>2. Past Experience (CVC 80-60-40)</h3>
      <b>Similar Work:</b> {card.experience.similar_work_definition.value} [Pg {card.experience.similar_work_definition.page_number}]<br>
      <b>1 Work (80%):</b> {card.experience.one_work_value or "N/A"}<br>
      <b>2 Works (60%):</b> {card.experience.two_works_value or "N/A"}<br>
      <b>3 Works (40%):</b> {card.experience.three_works_value or "N/A"}
    </div>
  </div>
  <h3>3. Mandatory Cover-1 Document Checklist</h3>
  <ul>{rows_docs}</ul>
  <h3>4. Disqualification Traps & Hidden Clauses</h3>
  {rows_flags}
</body>
</html>"""


# =====================================================================
# 5. STREAMLIT MAIN APPLICATION
# =====================================================================

st.set_page_config(page_title="Scanned Tender Bid Card", page_icon="📑", layout="wide")

st.title("📑 Scanned Tender 1-Page Bid Eligibility Card")
st.caption("Upload any Indian e-Procurement, PWD, GeM, or MES scanned tender PDF to extract verified eligibility criteria with cropped page proof.")

with st.sidebar:
    st.header("⚙️ Configuration")
    default_key = st.secrets.get("GEMINI_API_KEY", "") if "GEMINI_API_KEY" in st.secrets else os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input("Gemini API Key", value=default_key, type="password")
    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-2.5-flash", "gemini-2.0-flash"],
        index=0,
        help="gemini-2.5-flash is recommended for fast multimodal table reading and bounding box detection."
    )

uploaded_pdf = st.file_uploader("Upload Tender NIT / Bid Document (PDF)", type=["pdf"])

if uploaded_pdf is not None:
    # Read bytes once via getvalue() to prevent empty stream HTTP 400 errors on reruns
    pdf_bytes = uploaded_pdf.getvalue()
    st.info(f"Loaded **{uploaded_pdf.name}** ({len(pdf_bytes) / 1024:.1f} KB)")

    if st.button("🚀 Generate Verified 1-Page Bid Card", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Gemini API Key in the sidebar.")
        else:
            with st.spinner("Scanning tender tables, eligibility clauses, and cropping page proofs..."):
                try:
                    st.session_state["tender_card"] = analyze_tender_pdf(pdf_bytes, api_key, model_name)
                    st.session_state["pdf_bytes"] = pdf_bytes
                except Exception as e:
                    st.error(f"Extraction failed: {e}")

# Render Output Card if present in session_state
if "tender_card" in st.session_state and "pdf_bytes" in st.session_state:
    card: TenderBidCard = st.session_state["tender_card"]
    raw_pdf: bytes = st.session_state["pdf_bytes"]

    st.divider()

    # Header Banner
    st.subheader(f"🏛️ {card.header.issuing_authority} — `{card.header.tender_id_or_nit_no}`")
    st.markdown(f"**Work:** {card.header.work_title}  \n**Location:** {card.header.location_of_work} | **Category:** `{card.header.tender_category}` | **Duration:** `{card.header.contract_duration}`")

    # Quick Status Badges Row
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("MSME EMD Exemption", card.badges.msme_emd_exemption)
    b2.metric("Physical Hardcopy Drop", "🔴 REQUIRED" if card.badges.physical_hardcopy_required else "🟢 Online Only")
    b3.metric("Mandatory Site Visit", "🟡 YES" if card.badges.mandatory_site_visit else "🟢 No")
    b4.metric("OEM MAF Required", "🟡 YES" if card.badges.oem_maf_required else "🟢 No")

    st.divider()

    # Section 1 & 2: Financials & Experience Side-by-Side
    col_fin, col_exp = st.columns(2)

    with col_fin:
        st.markdown("### 💰 1. Money & Financial Eligibility")
        render_cited_field("Estimated Tender Cost", card.header.estimated_cost_inr, raw_pdf)
        render_cited_field("Bid Submission Deadline", card.header.bid_submission_deadline, raw_pdf)
        render_cited_field("EMD Amount", card.financials.emd_amount, raw_pdf)
        st.markdown(f"**Allowed EMD Modes:** {', '.join(card.financials.emd_payment_modes)}  \n**Payable To:** {card.financials.emd_payable_to}")
        render_cited_field("Min Avg Annual Turnover", card.financials.min_average_annual_turnover, raw_pdf)
        render_cited_field("Solvency / Net Worth", card.financials.solvency_or_net_worth, raw_pdf)
        render_cited_field("Tender Fee", card.financials.tender_fee, raw_pdf)

    with col_exp:
        st.markdown("### 🏗️ 2. Past Experience (CVC 80-60-40)")
        render_cited_field("Definition of Similar Work", card.experience.similar_work_definition, raw_pdf)
        st.markdown(
            f"- **Lookback Period:** {card.experience.lookback_period_years}\n"
            f"- **Option A (1 Work - 80%):** `{card.experience.one_work_value or 'Not Specified'}`\n"
            f"- **Option B (2 Works - 60%):** `{card.experience.two_works_value or 'Not Specified'}`\n"
            f"- **Option C (3 Works - 40%):** `{card.experience.three_works_value or 'Not Specified'}`\n"
            f"- **Private Sector Work Accepted:** `{card.experience.private_work_experience_accepted}`"
        )

        st.markdown("### 📦 Major BOQ / Scope Items")
        for item in card.boq_major_items_summary:
            st.markdown(f"- {item}")

    st.divider()

    # Section 3 & 4: Checklist & Red Flags
    col_chk, col_flag = st.columns(2)

    with col_chk:
        st.markdown("### 📂 3. Technical Cover-1 Checklist")
        for idx, doc_item in enumerate(card.technical_cover_checklist):
            st.checkbox(
                f"**{doc_item.document_name}** — {doc_item.special_instruction} *(Pg {doc_item.page_number})*",
                key=f"doc_chk_{idx}"
            )

    with col_flag:
        st.markdown("### 🚨 4. Disqualification Traps & Hidden Clauses")
        if not card.red_flags_and_hidden_clauses:
            st.success("No unusual disqualification traps detected.")
        for flag in card.red_flags_and_hidden_clauses:
            with st.container(border=True):
                st.markdown(f"#### ⚠️ {flag.headline} `[{flag.trap_category}]`")
                st.write(flag.explanation)
                st.caption(f"Source: Page {flag.page_number} | {flag.clause_ref}")
                with st.expander(f"🔍 Verify Clause on Page {flag.page_number}"):
                    flag_crop = render_cropped_verification(raw_pdf, flag.page_number, flag.box_2d)
                    if flag_crop:
                        st.image(flag_crop, use_container_width=True)

    st.divider()

    # Export & Share Bar
    st.markdown("### 📤 Share & Export Bid Card")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        html_bytes = generate_printable_html(card).encode("utf-8")
        st.download_button(
            "🖨️ Download Printable 1-Page Card (HTML/PDF)",
            data=html_bytes,
            file_name=f"BidCard_{card.header.tender_id_or_nit_no}.html",
            mime="text/html",
            use_container_width=True
        )
    with exp_col2:
        with st.expander("📲 Copy WhatsApp Summary for Partner / CA"):
            st.code(generate_whatsapp_text(card), language="markdown")