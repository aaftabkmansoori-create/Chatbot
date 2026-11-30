import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

def clean_txt(t):
    if not isinstance(t, str):
        return ""
    t = (
        t.replace("\x83?\x9c", "->")
        .replace("\x83?\x9d", '"')
        .replace("\x83??", "'")
        .strip()
    )
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def generate_faq_pdf():
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, "faq_dataset.csv")
    pdf_path = os.path.join(base_dir, "faq_dataset.pdf")

    if not os.path.exists(csv_path):
        print("CSV dataset not found at", csv_path)
        return

    df = pd.read_csv(csv_path, encoding="latin-1")

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=44,
        rightMargin=44,
        topMargin=44,
        bottomMargin=44
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#0f172a"),
        alignment=1,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        "DocSubTitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#64748b"),
        alignment=1,
        spaceAfter=18
    )

    q_style = ParagraphStyle(
        "QuestionStyle",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        leading=14.5,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=True
    )

    a_style = ParagraphStyle(
        "AnswerStyle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6
    )

    story = []
    story.append(Paragraph("Python Programming FAQ Knowledge Base", title_style))
    story.append(Paragraph(f"Official Dataset • {len(df)} Q&amp;A Pairs • Knowledge Base Reference", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1"), spaceAfter=12))

    for i, row in df.iterrows():
        q = clean_txt(row.get("Question", ""))
        a = clean_txt(row.get("Answer", ""))
        story.append(Paragraph(f"<b>Q{i+1}:</b> {q}", q_style))
        story.append(Paragraph(f"{a}", a_style))
        if (i + 1) % 5 == 0 and (i + 1) < len(df):
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#e2e8f0"), spaceBefore=3, spaceAfter=6))

    doc.build(story)
    print(f"Generated {pdf_path} ({os.path.getsize(pdf_path)} bytes)")

if __name__ == "__main__":
    generate_faq_pdf()
