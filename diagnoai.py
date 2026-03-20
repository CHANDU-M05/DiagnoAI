"""
DiagnoAI — Medical Imaging Diagnosis Agent
Multi-model, structured output, PDF export, session history.
"""

import os
import json
import tempfile
from pathlib import Path
from datetime import datetime
from typing import Optional

import streamlit as st
from PIL import Image as PILImage
from pydantic import BaseModel
from fpdf import FPDF

from agno.agent import Agent
from agno.models.google import Gemini
from agno.media import Image as AgnoImage
from agno.tools.duckduckgo import DuckDuckGoTools

# ── Page config ──
st.set_page_config(
    page_title="DiagnoAI — Medical Imaging",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Pydantic schema for structured output ──
# WHY: Raw LLM text is unparseable. Pydantic gives us a validated
# structure we can render, export, and compare across models.
class DiagnosisReport(BaseModel):
    image_type: str = ""
    anatomical_region: str = ""
    image_quality: str = ""
    key_findings: list[str] = []
    primary_diagnosis: str = ""
    confidence_level: str = ""
    differential_diagnoses: list[str] = []
    severity: str = ""
    patient_explanation: str = ""
    recommendations: list[str] = []
    urgent: bool = False


# ── Sidebar ──
with st.sidebar:
    st.markdown("## DiagnoAI")
    st.caption("AI-powered medical imaging analysis")

    # Provider selection
    provider = st.selectbox("AI Model", ["Gemini 2.0 Flash", "GPT-4o Vision"])

    if provider == "Gemini 2.0 Flash":
        api_key = st.text_input("Google API Key", type="password",
                                value=os.getenv("GEMINI_API_KEY", ""))
    else:
        api_key = st.text_input("OpenAI API Key", type="password",
                                value=os.getenv("OPENAI_API_KEY", ""))

    second_opinion = st.toggle("Second opinion mode",
                               help="Run analysis with both models and compare results.")

    if second_opinion:
        api_key_2 = st.text_input("Second model API Key", type="password")
    else:
        api_key_2 = None

    st.markdown("---")
    st.warning(
        "DISCLAIMER: DiagnoAI is for educational purposes only. "
        "All analyses must be reviewed by qualified healthcare professionals. "
        "Never make medical decisions based solely on AI analysis."
    )

    if st.button("Clear session history"):
        st.session_state.history = []
        st.rerun()


# ── Session state ──
if "history" not in st.session_state:
    st.session_state.history = []


# ── Build agent ──
ANALYSIS_PROMPT = """
You are a highly skilled medical imaging expert with extensive knowledge in radiology and diagnostic imaging.

Analyze the uploaded medical image and provide a thorough structured response covering:

### 1. Image Type & Region
- Imaging modality (X-ray/MRI/CT/Ultrasound/etc.)
- Anatomical region and patient positioning
- Image quality and technical adequacy

### 2. Key Findings
- Primary observations listed systematically
- Any abnormalities with precise descriptions
- Location, size, shape, and characteristics
- Severity rating: Normal / Mild / Moderate / Severe

### 3. Diagnostic Assessment
- Primary diagnosis with confidence level (Low/Medium/High)
- Differential diagnoses in order of likelihood
- Evidence supporting each diagnosis
- Flag any URGENT or critical findings

### 4. Patient-Friendly Explanation
- Explain findings in simple language
- Avoid or define medical jargon
- Address common patient concerns

### 5. Recommendations
- Suggested next steps
- Follow-up imaging if needed
- Specialist referral recommendations

### 6. Research Context
Use DuckDuckGo to find:
- Recent literature on similar cases
- Standard treatment protocols
- 2-3 relevant medical references with links

Format with clear markdown headers. Be thorough but concise.
"""


def build_agent(model_name: str, key: str) -> Optional[Agent]:
    if not key:
        return None
    try:
        if "Gemini" in model_name:
            model = Gemini(id="gemini-2.0-flash", api_key=key)
        else:
            from agno.models.openai import OpenAIChat
            model = OpenAIChat(id="gpt-4o", api_key=key)

        return Agent(
            model=model,
            tools=[DuckDuckGoTools()],
            markdown=True,
        )
    except Exception as e:
        st.error(f"Failed to initialize agent: {e}")
        return None


def analyze_image(agent: Agent, image_path: str) -> str:
    agno_image = AgnoImage(filepath=image_path)
    response = agent.run(ANALYSIS_PROMPT, images=[agno_image])
    return response.content


def parse_report(raw_text: str, filename: str) -> DiagnosisReport:
    """
    Best-effort extraction of structured fields from raw markdown.
    Not perfect — but gives us something to render and export cleanly.
    """
    report = DiagnosisReport()

    lines = raw_text.lower().split('\n')
    for i, line in enumerate(lines):
        if 'x-ray' in line: report.image_type = "X-Ray"
        elif 'mri' in line: report.image_type = "MRI"
        elif 'ct' in line or 'computed tomography' in line: report.image_type = "CT Scan"
        elif 'ultrasound' in line: report.image_type = "Ultrasound"

        if 'urgent' in line or 'critical' in line or 'immediate' in line:
            report.urgent = True

        if 'normal' in line and 'severity' in line: report.severity = "Normal"
        elif 'mild' in line and 'severity' in line: report.severity = "Mild"
        elif 'moderate' in line and 'severity' in line: report.severity = "Moderate"
        elif 'severe' in line and 'severity' in line: report.severity = "Severe"

    # Store full text in patient explanation for export
    report.patient_explanation = raw_text
    return report


def generate_pdf(raw_text: str, filename: str, model_name: str) -> bytes:
    """Generate a downloadable PDF report."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "DiagnoAI — Medical Imaging Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Model: {model_name}", ln=True, align="C")
    pdf.cell(0, 8, f"Image: {filename}", ln=True, align="C")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)

    # Write content — strip markdown symbols
    clean_text = raw_text.replace("###", "").replace("**", "").replace("*", "").replace("#", "")
    for line in clean_text.split('\n'):
        line = line.strip()
        if not line:
            pdf.ln(3)
            continue
        try:
            pdf.multi_cell(0, 5, line)
        except Exception:
            pass

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4,
        "DISCLAIMER: This report is generated by AI for educational purposes only. "
        "It must be reviewed by a qualified healthcare professional. "
        "Do not make medical decisions based solely on this analysis."
    )
    return bytes(pdf.output())


# ── Main UI ──
st.title("🏥 DiagnoAI — Medical Imaging Diagnosis")
st.caption("Upload medical images for AI-powered analysis. Supports X-Ray, MRI, CT, Ultrasound.")

tab_analyze, tab_history = st.tabs(["Analyze", "Session history"])

with tab_analyze:
    uploaded_files = st.file_uploader(
        "Upload medical image(s)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Supported: JPG, JPEG, PNG"
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.markdown(f"---\n**{uploaded_file.name}**")
            col1, col2 = st.columns([1, 2])

            with col1:
                image = PILImage.open(uploaded_file)
                st.image(image, caption=uploaded_file.name, use_container_width=True)

            with col2:
                if not api_key:
                    st.error("Add your API key in the sidebar to continue.")
                    continue

                if st.button(f"Analyze {uploaded_file.name}", type="primary", key=f"btn_{uploaded_file.name}"):
                    agent = build_agent(provider, api_key)
                    if not agent:
                        st.error("Could not initialize agent. Check your API key.")
                        continue

                    with st.spinner("Analyzing... this may take 20-30 seconds."):
                        try:
                            # Save to temp file
                            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                                image.save(tmp.name)
                                tmp_path = tmp.name

                            # Primary analysis
                            raw_result = analyze_image(agent, tmp_path)

                            # Second opinion
                            second_result = None
                            if second_opinion and api_key_2:
                                second_provider = "GPT-4o Vision" if "Gemini" in provider else "Gemini 2.0 Flash"
                                agent_2 = build_agent(second_provider, api_key_2)
                                if agent_2:
                                    second_result = analyze_image(agent_2, tmp_path)

                            # Parse structured report
                            report = parse_report(raw_result, uploaded_file.name)

                            # Store in history
                            st.session_state.history.append({
                                "filename": uploaded_file.name,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "model": provider,
                                "result": raw_result,
                                "second_result": second_result,
                                "urgent": report.urgent,
                            })

                            # Show urgent flag
                            if report.urgent:
                                st.error("URGENT: Critical findings detected. Seek immediate medical attention.")

                            # Display results
                            if second_result:
                                r1, r2 = st.columns(2)
                                with r1:
                                    st.markdown(f"#### {provider}")
                                    st.markdown(raw_result)
                                with r2:
                                    second_provider = "GPT-4o Vision" if "Gemini" in provider else "Gemini 2.0 Flash"
                                    st.markdown(f"#### {second_provider}")
                                    st.markdown(second_result)
                            else:
                                st.markdown("#### Analysis Results")
                                st.markdown(raw_result)

                            # PDF download
                            pdf_bytes = generate_pdf(raw_result, uploaded_file.name, provider)
                            st.download_button(
                                "Download PDF report",
                                data=pdf_bytes,
                                file_name=f"diagnoai_{uploaded_file.name}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                                mime="application/pdf",
                            )

                            # Cleanup temp file
                            os.unlink(tmp_path)

                        except Exception as e:
                            st.error(f"Analysis failed: {e}")

    else:
        st.info("Upload one or more medical images to begin analysis.")


with tab_history:
    st.markdown("### Session history")
    if not st.session_state.history:
        st.info("No analyses yet this session.")
    else:
        for i, entry in enumerate(reversed(st.session_state.history)):
            urgent_tag = " 🚨 URGENT" if entry.get("urgent") else ""
            with st.expander(f"{entry['filename']}{urgent_tag} — {entry['timestamp']} — {entry['model']}"):
                st.markdown(entry["result"])
                if entry.get("second_result"):
                    st.markdown("---")
                    st.markdown("#### Second opinion")
                    st.markdown(entry["second_result"])
                pdf_bytes = generate_pdf(entry["result"], entry["filename"], entry["model"])
                st.download_button(
                    "Download PDF",
                    data=pdf_bytes,
                    file_name=f"diagnoai_{entry['filename']}_{i}.pdf",
                    mime="application/pdf",
                    key=f"pdf_{i}"
                )
