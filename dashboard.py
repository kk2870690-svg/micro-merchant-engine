import os
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
import whisper
import tempfile
import requests
import json
from fpdf import FPDF

# Page Configuration
st.set_page_config(page_title="Micro-Merchant Credit Assessment Engine", page_icon="🛒", layout="wide")

# --- CUSTOM ENTERPRISE CSS STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stCard {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 20px;
        border: 1px solid #e5e7eb;
    }
    .metric-container {
        background-color: #f3f4f6;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛒 Enterprise Micro-Merchant Credit Assessment Engine")
st.markdown("AI-powered local multi-modal risk evaluation platform using **Computer Vision (YOLO)**, **Voice Transcription (Whisper)**, and **Local SLM Cross-Checking (Ollama)**.")

# --- SIDEBAR: ADVANCED VISION & MODEL TUNING ---
st.sidebar.header("⚙️ Configuration & Tuning")
ollama_model_name = st.sidebar.text_input("Active Ollama Model:", value="qwen2.5:1.5b-instruct")

st.sidebar.markdown("---")
st.sidebar.subheader("Computer Vision Parameters")
CONF_THRESHOLD = st.sidebar.slider("Confidence Threshold", min_value=0.05, max_value=0.90, value=0.30, step=0.05)
NMS_THRESHOLD = st.sidebar.slider("NMS Overlap Threshold", min_value=0.05, max_value=0.90, value=0.35, step=0.05)
enhance_lighting = st.sidebar.checkbox("Enhance Low-Light Contrast", value=True)

# Paths & Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")
INPUT_SIZE = 640

@st.cache_resource
def load_onnx_model():
    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("tiny")

session = load_onnx_model()
whisper_model = load_whisper_model()
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Create two main columns for layout structure
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    # --- SECTION 1: VISUAL INVENTORY AUDIT ---
    st.markdown("### 1. Shelf Inventory Computer Vision Audit")
    uploaded_file = st.file_uploader("Upload store shelf image...", type=["jpg", "jpeg", "png"])

    final_count = 0
    status = "Pending"
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        orig_h, orig_w, _ = image.shape

        if enhance_lighting:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            image = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        img_resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        blob = np.expand_dims(np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)

        outputs = session.run([output_name], {input_name: blob})
        preds = np.squeeze(outputs[0])
        if len(preds.shape) == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes = []
        confidences = []

        for row in preds:
            conf = float(np.max(row[4:])) if len(row) > 4 else float(row[4])
            if conf > CONF_THRESHOLD:
                x_center = row[0]
                y_center = row[1]
                w = row[2]
                h = row[3]
                
                xmin = int((x_center - w / 2) * (orig_w / INPUT_SIZE))
                ymin = int((y_center - h / 2) * (orig_h / INPUT_SIZE))
                xmax = int((x_center + w / 2) * (orig_w / INPUT_SIZE))
                ymax = int((y_center + h / 2) * (orig_h / INPUT_SIZE))
                
                boxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
                confidences.append(conf)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=CONF_THRESHOLD, nms_threshold=NMS_THRESHOLD)

        if len(indices) > 0:
            for i in indices.flatten():
                final_count += 1
                x, y, w, h = boxes[i]
                conf = confidences[i]
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(image, f"{conf:.2f}", (x, max(y - 6, 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

        if final_count > 30:
            status = "Well Stocked"
            status_color = "green"
        elif final_count > 15:
            status = "Moderate Stock"
            status_color = "orange"
        else:
            status = "Low Stock / Restock Needed"
            status_color = "red"

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric(label="Detected Stock Count", value=final_count)
        with m_col2:
            st.markdown(f"**Inventory Health:**\n\n :{status_color}[{status}]")

        result_image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        st.image(result_image_rgb, caption=f"Analyzed Shelf Grid ({final_count} items)", use_container_width=True)

    # --- SECTION 2: VOICE INTERVIEW TRANSCRIPTION ---
    st.markdown("---")
    st.markdown("### 2. Merchant Audio Interview")
    audio_file = st.file_uploader("Upload voice note (.mp3, .wav, .m4a)", type=["mp3", "wav", "m4a"])

    transcript_text = ""
    if audio_file is not None:
        st.audio(audio_file)
        
        with st.spinner("Transcribing audio locally via Whisper..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                tmp.write(audio_file.read())
                tmp_path = tmp.name
                
            try:
                result = whisper_model.transcribe(tmp_path)
                transcript_text = result.get("text", "").strip()
                st.success("Transcription Verified")
                st.text_area("Merchant Transcript:", transcript_text, height=90)
            except Exception as e:
                st.error(f"Error during transcription: {e}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

with col_right:
    # --- SECTION 3: LOCAL SLM CREDIT RISK & FINANCIAL PROFILER ---
    st.markdown("### 3. AI Risk & Revenue Cross-Check Report")
    
    if uploaded_file is not None and transcript_text:
        if st.button("🚀 Generate Credit Assessment Report", type="primary", use_container_width=True):
            with st.spinner(f"Running local SLM inference via Ollama ({ollama_model_name})..."):
                
                prompt = f"""
                You are an expert micro-finance credit risk officer. Analyze the following audit data for an informal micro-merchant:
                - Physical Inventory Count (detected via Computer Vision on shelves): {final_count} items.
                - Shelf Stock Status: {status}
                - Merchant Spoken Interview (transcribed via Whisper): "{transcript_text}"

                Perform a revenue cross-check. Compare the merchant's verbal statements against the physical stock density. 
                Provide your output strictly in valid JSON format with the following keys:
                - "credit_score": integer between 300 and 850
                - "risk_level": string ("Low Risk", "Medium Risk", "High Risk")
                - "revenue_alignment": string explaining if the spoken revenue aligns with the physical inventory density
                - "risk_breakdown": string summarizing key observations
                - "recommended_loan_limit": string with suggested loan limit amount
                """
                
                try:
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": ollama_model_name,
                            "prompt": prompt,
                            "stream": False,
                            "format": "json"
                        },
                        timeout=60
                    )
                    
                    if response.status_code == 200:
                        res_json = response.json()
                        raw_output = res_json.get("response", "{}")
                        raw_output = raw_output.replace("```json", "").replace("```", "").strip()
                        assessment = json.loads(raw_output)
                        
                        st.session_state["assessment"] = assessment
                        st.session_state["final_count"] = final_count
                        st.session_state["status"] = status
                        st.session_state["transcript_text"] = transcript_text
                        
                    else:
                        st.error(f"Ollama server error: Status code {response.status_code}. Response: {response.text}")
                except json.JSONDecodeError:
                    st.error("Model output was not valid JSON:")
                    st.code(raw_output)
                except Exception as ex:
                    st.error(f"Could not connect to Ollama (`ollama serve`). Error: {ex}")

    # Display Results & PDF Export Card
    if "assessment" in st.session_state:
        assessment = st.session_state["assessment"]
        score = assessment.get("credit_score", 500)
        risk = assessment.get("risk_level", "Unknown")
        
        st.markdown("---")
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Calculated Credit Score", value=score, delta="300-850 Range")
        with res_col2:
            st.markdown(f"**Risk Category:**\n\n`{risk}`")
            
        st.markdown("#### Financial Profiling & Analysis")
        st.info(f"**Revenue Alignment:** {assessment.get('revenue_alignment')}")
        st.warning(f"**Risk Breakdown:** {assessment.get('risk_breakdown')}")
        st.success(f"**Recommended Loan Limit:** {assessment.get('recommended_loan_limit')}")
        
        # PDF Generation
        class PDFReport(FPDF):
            def header(self):
                self.set_font("helvetica", "B", 16)
                self.cell(0, 10, "Micro-Merchant Credit Assessment Report", align="C", new_x="LMARGIN", new_y="NEXT")
                self.set_font("helvetica", "", 10)
                self.cell(0, 6, "AI-Powered Vision, Voice & SLM Risk Evaluation", align="C", new_x="LMARGIN", new_y="NEXT")
                self.ln(5)

            def footer(self):
                self.set_y(-15)
                self.set_font("helvetica", "I", 8)
                self.cell(0, 10, f"Generated locally via Ollama & Streamlit | Page {self.page_no()}", align="C")

        def create_pdf():
            pdf = PDFReport()
            pdf.add_page()
            pdf.set_font("helvetica", size=11)
            
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "1. Inventory Audit Results", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 11)
            pdf.cell(0, 6, f"- Total Detected Items: {st.session_state['final_count']}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 6, f"- Shelf Stock Status: {st.session_state['status']}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)
            
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "2. Merchant Interview Transcript", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 10)
            pdf.multi_cell(0, 6, f'"{st.session_state["transcript_text"]}"')
            pdf.ln(4)
            
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 8, "3. Credit Risk Assessment Summary", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 11)
            pdf.cell(0, 6, f"- Credit Score (300-850): {assessment.get('credit_score')}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 6, f"- Risk Level: {assessment.get('risk_level')}", new_x="LMARGIN", new_y="NEXT")
            pdf.cell(0, 6, f"- Recommended Loan Limit: {assessment.get('recommended_loan_limit')}", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            
            pdf.set_font("helvetica", "B", 11)
            pdf.cell(0, 6, "Revenue Alignment:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 10)
            pdf.multi_cell(0, 6, f"{assessment.get('revenue_alignment')}")
            pdf.ln(2)
            
            pdf.set_font("helvetica", "B", 11)
            pdf.cell(0, 6, "Risk Breakdown:", new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("helvetica", "", 10)
            pdf.multi_cell(0, 6, f"{assessment.get('risk_breakdown')}")
            
            return pdf.output(dest='S').encode('latin1')

        pdf_bytes = create_pdf()
        st.download_button(
            label="📥 Download Official Credit Report (PDF)",
            data=pdf_bytes,
            file_name="micro_merchant_credit_report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    else:
        if not uploaded_file or not transcript_text:
            st.info("👈 Upload a shelf image and transcription audio on the left to unlock the enterprise credit report panel.")