from pathlib import Path
from fpdf import FPDF
from app.schemas.forensics import ForensicReportSchema

def build_pdf_report(report: ForensicReportSchema, pdf_path: Path) -> Path:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "SENTINEL CORE - FORENSIC ANALYSIS REPORT", ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Analysis ID : {report.analysis_id}", ln=True)
    pdf.cell(0, 6, f"Timestamp   : {report.created_at.isoformat()}", ln=True)
    pdf.cell(0, 6, f"Media Type  : {report.media_type}", ln=True)
    pdf.cell(0, 6, f"SHA-256     : {report.sha256_hash}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Assessment: {report.final_assessment.value}", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, report.confidence_note)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Detector Outputs:", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for d in report.detector_outputs:
        pdf.cell(0, 6, f"- {d.model_name} ({d.model_version}) [{d.task}]: {d.raw_score:.4f}", ln=True)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    for item in report.limitations:
        pdf.multi_cell(0, 5, f"Note: {item}")

    pdf.output(str(pdf_path))
    return pdf_path