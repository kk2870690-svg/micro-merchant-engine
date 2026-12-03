# ðŸ›’ Local Micro-Merchant Credit Assessment Engine

An offline-first, enterprise-grade multi-modal AI underwriting tool designed for micro-finance field officers. It cross-checks a merchant's verbal revenue claims against physical shelf inventory density using Computer Vision, Audio Transcription, and a Local Small Language Model (SLM).

---

## ðŸš€ Key Features
* **Vision Audit (YOLOv8 & ONNX):** Scans retail shelves, applies low-light CLAHE enhancement, and counts stock items dynamically.
* **Voice Interview (OpenAI Whisper):** Transcribes local audio interviews to capture merchant revenue claims.
* **SLM Cross-Checking (Ollama / Qwen2.5):** Performs automated financial profiling, risk scoring (300-850), and loan limit calculation locally.
* **Instant PDF Export (`fpdf2`):** Generates and downloads official bank-ready credit assessment reports.
* **100% Offline & Private:** Runs entirely on local hardware with zero paid cloud API dependencies.

---

## ðŸ› ï¸ Tech Stack
* **Frontend/UI:** Streamlit
* **Computer Vision:** YOLOv8 (ONNX Runtime)
* **Audio Processing:** OpenAI Whisper (Local)
* **LLM Engine:** Ollama (Qwen2.5-1.5b-instruct)
* **Reporting:** fpdf2

---

## âš™ï¸ Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.10+**, **FFmpeg** (required for Whisper audio processing), and **Ollama** installed on your PC.

### 2. Clone / Download Repository
Open your terminal in the project directory.

### 3. Install Dependencies
```bash
pip install -r requirements.txt

