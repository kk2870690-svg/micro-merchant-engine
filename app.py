import os
import cv2
import numpy as np
import onnxruntime as ort
import base64
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__, template_folder=".", static_folder=".")
CORS(app)

# Load ONNX Model (640x640 configuration)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")
INPUT_SIZE = 640

print(f"Loading ONNX model from: {MODEL_PATH}")
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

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
        
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        orig_h, orig_w, _ = image.shape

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
            if conf > conf_threshold:
                x_center, y_center, w, h = row[0], row[1], row[2], row[3]
                xmin = int((x_center - w / 2) * (orig_w / INPUT_SIZE))
                ymin = int((y_center - h / 2) * (orig_h / INPUT_SIZE))
                xmax = int((x_center + w / 2) * (orig_w / INPUT_SIZE))
                ymax = int((y_center + h / 2) * (orig_h / INPUT_SIZE))
                boxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
                confidences.append(conf)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=conf_threshold, nms_threshold=0.35)

        final_count = 0
        if len(indices) > 0:
            for i in indices.flatten():
                final_count += 1
                x, y, w, h = boxes[i]
                conf = confidences[i]
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(image, f"{conf:.2f}", (x, max(y - 6, 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

        status = "Well Stocked" if final_count > 30 else ("Moderate Stock" if final_count > 15 else "Low Stock / Restock Needed")

        _, buffer = cv2.imencode('.jpg', image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            "count": final_count,
            "status": status,
            "image": f"data:image/jpeg;base64,{img_base64}"
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)