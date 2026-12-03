import base64
import json
import os
import tempfile
import cv2
import numpy as np
import onnxruntime as ort
import requests
import whisper
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

app = Flask(__name__, template_folder=".", static_folder=".")
CORS(app)

# Load ONNX Model (640x640 configuration)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")
INPUT_SIZE = 640
OLLAMA_URL = "http://localhost:11434/api/generate"

print(f"Loading ONNX model from: {MODEL_PATH}")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

whisper_model = None


def get_whisper_model():
    global whisper_model
    if whisper_model is None:
        whisper_model = whisper.load_model("tiny")
    return whisper_model


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        conf_threshold = float(request.form.get("conf", 0.30))
        nms_threshold = float(request.form.get("nms", 0.35))

        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return jsonify({"error": "Invalid or corrupted image file"}), 400

        orig_h, orig_w, _ = image.shape

        img_resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        blob = np.expand_dims(
            np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1)),
            axis=0,
        )

        outputs = session.run([output_name], {input_name: blob})
        preds = np.squeeze(outputs[0])
        if len(preds.shape) == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T

        boxes = []
        confidences = []

        for row in preds:
            conf = float(np.max(row[4:])) if len(row) > 4 else float(row[4])
            if conf > conf_threshold:
                x_center, y_center, w, h = row[0], row[1], row[2], row[3]
                xmin = int((x_center - w / 2) * (orig_w / INPUT_SIZE))
                ymin = int((y_center - h / 2) * (orig_h / INPUT_SIZE))
                xmax = int((x_center + w / 2) * (orig_w / INPUT_SIZE))
                ymax = int((y_center + h / 2) * (orig_h / INPUT_SIZE))

                xmin = max(0, min(xmin, orig_w - 1))
                ymin = max(0, min(ymin, orig_h - 1))
                xmax = max(0, min(xmax, orig_w - 1))
                ymax = max(0, min(ymax, orig_h - 1))

                boxes.append([xmin, ymin, max(1, xmax - xmin), max(1, ymax - ymin)])
                confidences.append(conf)

        indices = cv2.dnn.NMSBoxes(
            boxes,
            confidences,
            score_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )

        final_count = 0
        if len(indices) > 0:
            for i in indices.flatten():
                final_count += 1
                x, y, w, h = boxes[i]
                conf = confidences[i]
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    f"{conf:.2f}",
                    (x, max(y - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    2,
                )

        status = (
            "Well Stocked"
            if final_count > 30
            else ("Moderate Stock" if final_count > 15 else "Low Stock / Restock Needed")
        )

        _, buffer = cv2.imencode(".jpg", image)
        img_base64 = base64.b64encode(buffer).decode("utf-8")

        return jsonify({
            "count": final_count,
            "status": status,
            "image": f"data:image/jpeg;base64,{img_base64}",
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/transcribe", methods=["POST"])
def transcribe():
    tmp_path = None
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file uploaded"}), 400

        audio_file = request.files["audio"]
        suffix = os.path.splitext(audio_file.filename or "audio.wav")[1] or ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        model = get_whisper_model()
        result = model.transcribe(tmp_path)
        transcript = result.get("text", "").strip()

        return jsonify({"transcript": transcript})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route("/assess", methods=["POST"])
def assess():
    try:
        data = request.get_json(silent=True) or {}
        count = int(data.get("count", 0))
        status = str(data.get("status", "Pending"))
        transcript = str(data.get("transcript", "")).strip()
        model_name = str(data.get("model", "qwen2.5:1.5b-instruct")).strip()

        if not transcript:
            transcript = "No merchant voice interview provided."

        prompt = f"""
You are a micro-finance credit risk officer evaluating an informal retail micro-merchant.
Cross-check the physical shelf inventory against the merchant's spoken interview.

Audit Data:
- Detected Shelf Items: {count}
- Shelf Stock Health: {status}
- Merchant Interview Transcript: "{transcript}"

Return ONLY valid JSON with these exact keys:
- "credit_score": integer from 300 to 850
- "risk_level": "Low Risk", "Moderate Risk", or "High Risk"
- "revenue_alignment": concise explanation comparing spoken business/revenue claims with physical shelf density
- "risk_breakdown": concise summary of inventory, cash-flow, or verification risks
- "recommended_loan_limit": concise suggested loan limit (e.g., "INR 25,000 - INR 50,000")
""".strip()

        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
            timeout=90,
        )

        if resp.status_code != 200:
            return jsonify({
                "error": f"Ollama returned status {resp.status_code}: {resp.text}"
            }), 502

        raw_text = resp.json().get("response", "{}").strip()
        raw_text = raw_text.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw_text)

        return jsonify({
            "credit_score": int(parsed.get("credit_score", 550)),
            "risk_level": str(parsed.get("risk_level", "Moderate Risk")),
            "revenue_alignment": str(parsed.get("revenue_alignment", "")),
            "risk_breakdown": str(parsed.get("risk_breakdown", "")),
            "recommended_loan_limit": str(parsed.get("recommended_loan_limit", "Not specified")),
        })
    except json.JSONDecodeError:
        return jsonify({"error": "Ollama did not return valid JSON."}), 500
    except requests.RequestException as e:
        return jsonify({
            "error": f"Could not connect to Ollama at {OLLAMA_URL}. Make sure 'ollama serve' is running. Details: {e}"
        }), 503
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)