# DiagnoAI — Medical Imaging Diagnosis Agent

An AI-powered medical imaging analysis tool that supports X-Ray, MRI, CT, and Ultrasound images. Built with multi-model support, structured output, PDF report generation, and session history.

![Python](https://img.shields.io/badge/Python-3.12+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)

---

## Features

- **Multi-model** — Gemini 2.0 Flash or GPT-4o Vision
- **Second opinion mode** — run both models side by side and compare findings
- **PDF export** — download a formatted diagnosis report
- **Session history** — all analyses from current session in one place
- **Urgent flag** — automatically detects and highlights critical findings
- **Batch analysis** — upload and analyze multiple images at once

---

## What it analyzes

- Image type identification (X-Ray, MRI, CT, Ultrasound)
- Anatomical region and positioning
- Key findings and abnormalities
- Primary diagnosis with confidence level
- Differential diagnoses
- Patient-friendly explanation
- Recommendations and next steps
- Relevant medical literature via DuckDuckGo search

---

## Setup
```bash
git clone https://github.com/CHANDU-M05/DiagnoAI
cd DiagnoAI
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your API keys to .env
streamlit run diagnoai.py
```

---

## Usage

1. Add your Gemini or OpenAI API key in the sidebar
2. Upload one or more medical images (JPG, PNG)
3. Click Analyze
4. Download the PDF report
5. Enable second opinion mode to compare two models

---

## DISCLAIMER

DiagnoAI is for educational and informational purposes only. All analyses must be reviewed by qualified healthcare professionals. Never make medical decisions based solely on AI analysis.

---

## Built by

Chandu — [GitHub](https://github.com/CHANDU-M05)
