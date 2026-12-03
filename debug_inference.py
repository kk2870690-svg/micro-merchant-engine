import cv2
import numpy as np
import onnxruntime as ort
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")
IMAGE_PATH = os.path.join(BASE_DIR, "test_images", "shelf_test.jpg")
INPUT_SIZE = 416

print("=== STARTING MODEL DIAGNOSTICS ===")
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found at {MODEL_PATH}")
    exit()
if not os.path.exists(IMAGE_PATH):
    print(f"ERROR: Image not found at {IMAGE_PATH}")
    exit()

# Load model
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name
print(f"Model loaded successfully. Input: {input_name}, Output: {output_name}")

# Read image & preprocess
image = cv2.imread(IMAGE_PATH)
h, w, _ = image.shape
print(f"Image dimensions: width={w}, height={h}")

img_resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
blob = np.expand_dims(np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)

# Run inference
outputs = session.run([output_name], {input_name: blob})
preds = outputs[0]
print(f"Raw ONNX output shape: {preds.shape}")

# Analyze predictions
preds_squeezed = np.squeeze(preds)
if len(preds_squeezed.shape) == 2:
    if preds_squeezed.shape[0] < preds_squeezed.shape[1]:
        preds_squeezed = preds_squeezed.T
    
    confidences = []
    for row in preds_squeezed:
        conf = float(np.max(row[4:])) if len(row) > 4 else float(row[4])
        confidences.append(conf)
    
    top_confs = sorted(confidences, reverse=True)[:5]
    print(f"Maximum confidence found across any anchor: {max(confidences):.6f}")
    print(f"Top 5 highest confidence scores: {top_confs}")
else:
    print(f"Unexpected shape format: {preds_squeezed.shape}")

print("=== DIAGNOSTICS COMPLETE ===")