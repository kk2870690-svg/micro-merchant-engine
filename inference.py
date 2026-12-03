import cv2
import numpy as np
import onnxruntime as ort
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")

# Allow passing a custom image name as an argument, or default to shelf_test.jpg
image_name = sys.argv[1] if len(sys.argv) > 1 else "shelf_test.jpg"
IMAGE_PATH = os.path.join(BASE_DIR, "test_images", image_name)

INPUT_SIZE = 640  # Matches your 640px model export

# Define your dataset class names here (Update if your Roboflow dataset has specific names)
# If it's a single class, leave it as ["grocery_item"]
CLASS_NAMES = ["grocery_item"] 

# Load ONNX model
session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

image = cv2.imread(IMAGE_PATH)
if image is None:
    print(f"Error: Could not load image at {IMAGE_PATH}")
    sys.exit(1)

orig_h, orig_w, _ = image.shape

# Preprocess image (Resize to 640x640 and normalize)
img_resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
blob = np.expand_dims(np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)

# Run Inference
outputs = session.run([output_name], {input_name: blob})
preds = np.squeeze(outputs[0])
if len(preds.shape) == 2 and preds.shape[0] < preds.shape[1]:
    preds = preds.T

boxes = []
confidences = []
class_ids = []
CONF_THRESHOLD = 0.25  # Threshold to filter false positives

for row in preds:
    if len(row) > 4:
        scores = row[4:]
        class_id = int(np.argmax(scores))
        conf = float(scores[class_id])
    else:
        conf = float(row[4])
        class_id = 0

    if conf > CONF_THRESHOLD:
        x_center, y_center, w, h = row[0], row[1], row[2], row[3]
        
        # Map normalized 640-grid coordinates back to original image dimensions
        xmin = int((x_center - w / 2) * (orig_w / INPUT_SIZE))
        ymin = int((y_center - h / 2) * (orig_h / INPUT_SIZE))
        xmax = int((x_center + w / 2) * (orig_w / INPUT_SIZE))
        ymax = int((y_center + h / 2) * (orig_h / INPUT_SIZE))
        
        boxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
        confidences.append(conf)
        class_ids.append(class_id)

indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=CONF_THRESHOLD, nms_threshold=0.45)

final_count = 0
if len(indices) > 0:
    for i in indices.flatten():
        final_count += 1
        x, y, w, h = boxes[i]
        conf = confidences[i]
        cls_id = class_ids[i]
        
        label_text = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else "item"
        
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, f"{label_text} {conf:.2f}", (x, max(y - 5, 10)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

output_image_path = os.path.join(BASE_DIR, "test_images", f"result_{image_name}")
cv2.imwrite(output_image_path, image)

print(f"--- Micro-Merchant Assessment Results ({image_name}) ---")
print(f"Total Detected Shelf Items: {final_count}")
if final_count > 30:
    status = "Well Stocked"
elif final_count > 15:
    status = "Moderate Stock"
else:
    status = "Low Stock / Restock Needed"
print(f"Stock Density Status: {status}")
print(f"Saved visual inspection map to: {output_image_path}")