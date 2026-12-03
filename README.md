# Micro-Merchant Credit Assessment Engine

A multi-modal AI credit assessment and micro-auditing tool for rural banks and micro-finance institutions. It evaluates informal retail merchants by pairing physical shelf inventory counts from computer vision with merchant voice interviews and local Small Language Model (SLM) risk scoring.

## Architecture & Stack
- **Backend & Web UI:** Flask + Flask-CORS serving `index.html` on `http://127.0.0.1:5000` (with Tailwind CSS and Lucide icons loaded in the browser)
- **Shelf Inventory Vision:** YOLOv8 ONNX model (`model/best.onnx`, `640x640` input) executed via `onnxruntime` and OpenCV NMS, classifying stock health into `Well Stocked`, `Moderate Stock`, and `Low Stock / Restock Needed`
- **Voice & Credit Scoring (Planned / Local):** Local speech transcription via Whisper and structured JSON risk scoring (`300-850` scale, risk tier, revenue cross-check, and facility recommendation) via Ollama (`qwen2.5:1.5b-instruct` on `http://localhost:11434`)

## Project Structure
```text
micro-merchant-engine/
├── app.py
├── index.html
├── inference.py
├── get_image.py
├── dashboard.py
├── requirements.txt
├── README.md
└── model/
    └── best.onnx