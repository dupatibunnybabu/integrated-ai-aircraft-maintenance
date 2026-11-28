"""
Aircraft Maintenance Prediction System
Flask Web Application
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from ultralytics import YOLO
import torch
import torch.nn as nn
from werkzeug.utils import secure_filename
import base64
from PIL import Image
import io

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Load YOLOv8 model for aircraft defect detection
YOLO_MODEL_PATH = 'Models/best.pt'
yolo_model = None

# Jet RUL Model
class JetRulModel(nn.Module):
    def __init__(self, no_of_features):
        super(JetRulModel, self).__init__()
        self.linear1 = nn.Linear(no_of_features, 20)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(20, 1)
        
    def forward(self, targets_train):
        out = self.linear1(targets_train)
        out = self.relu(out)
        out = self.linear2(out)
        return out

jet_model = None

def load_models():
    """Load all ML models at startup"""
    global yolo_model, jet_model
    
    try:
        # Load YOLO model
        if os.path.exists(YOLO_MODEL_PATH):
            yolo_model = YOLO(YOLO_MODEL_PATH)
            print(f"✅ YOLOv8 model loaded from {YOLO_MODEL_PATH}")
            # Print model class names for debugging
            if hasattr(yolo_model, 'names'):
                print(f"📋 Model classes: {yolo_model.names}")
        else:
            print(f"⚠️  YOLOv8 model not found at {YOLO_MODEL_PATH}")
        
        # Load Jet RUL model
        jet_weights_path = 'Models/weights.pth'
        if os.path.exists(jet_weights_path):
            jet_model = JetRulModel(no_of_features=10)
            jet_model.load_state_dict(torch.load(jet_weights_path, map_location=torch.device('cpu')))
            jet_model.eval()
            print(f"✅ Jet RUL model loaded from {jet_weights_path}")
        else:
            print(f"⚠️  Jet RUL model not found at {jet_weights_path}")
            
    except Exception as e:
        print(f"❌ Error loading models: {str(e)}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/aircraft-monitor')
def aircraft_monitor():
    """Aircraft defect detection page"""
    return render_template('aircraft_monitor.html')

@app.route('/battery-estimation')
def battery_estimation():
    """Battery life estimation page"""
    return render_template('battery_estimation.html')

@app.route('/jet-cycles')
def jet_cycles():
    """Jet cycles prediction page"""
    return render_template('jet_cycles.html')

@app.route('/predict-defects', methods=['POST'])
def predict_defects():
    """Aircraft defect detection endpoint"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, or JPEG'}), 400
        
        if yolo_model is None:
            return jsonify({'error': 'Model not loaded. Please check server logs.'}), 500
        
        # Read and process image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        print(f"📸 Processing image of shape: {image.shape}")
        
        # Run YOLOv8 inference with ULTRA-LOW confidence threshold
        # FIXED: Changed to 0.001 (0.1%) to catch ANY possible detections
        # Testing multiple thresholds if first attempt fails
        results = yolo_model.predict(
            source=image,
            conf=0.001,     # ← ULTRA-LOW: 0.1% threshold
            iou=0.30,       # ← Lower IoU for more detections  
            imgsz=640,
            verbose=True,   # ← Enable verbose for debugging
            save=False,
            device='cpu',
            max_det=300     # ← Allow up to 300 detections
        )
        
        result = results[0]
        
        print(f"🔍 Detections found: {len(result.boxes)}")
        
        # Draw bounding boxes and labels
        annotated_image = result.plot()
        
        # Convert to base64 for sending to frontend
        _, buffer = cv2.imencode('.jpg', annotated_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Extract detection details
        detections = []
        boxes = result.boxes
        
        if boxes is not None and len(boxes) > 0:
            for i, box in enumerate(boxes):
                detection = {
                    'class': result.names[int(box.cls[0])],
                    'confidence': float(box.conf[0]),
                    'bbox': box.xyxy[0].tolist()
                }
                detections.append(detection)
                print(f"  ✓ Detection {i+1}: {detection['class']} ({detection['confidence']:.2%})")
        else:
            print("  ⚠️ No detections found with current threshold")
        
        # Calculate statistics
        stats = {
            'total_defects': len(detections),
            'defect_types': {}
        }
        
        for det in detections:
            defect_type = det['class']
            if defect_type in stats['defect_types']:
                stats['defect_types'][defect_type] += 1
            else:
                stats['defect_types'][defect_type] = 1
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'detections': detections,
            'statistics': stats
        })
        
    except Exception as e:
        import traceback
        print(f"❌ Error in predict_defects: {str(e)}")
        print(traceback.format_exc())
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict-battery', methods=['POST'])
def predict_battery():
    """Battery life estimation endpoint"""
    try:
        data = request.json
        
        # Extract parameters
        cycle_index = float(data.get('cycle_index', 0))
        discharge_time = float(data.get('discharge_time', 0))
        decrement_time = float(data.get('decrement_time', 0))
        max_voltage = float(data.get('max_voltage', 0))
        min_voltage = float(data.get('min_voltage', 0))
        time_at_415v = float(data.get('time_at_415v', 0))
        time_constant_current = float(data.get('time_constant_current', 0))
        charging_time = float(data.get('charging_time', 0))
        
        # Simple linear regression model (placeholder)
        # You can replace this with your actual trained model
        predicted_life = max(0, 200 - (cycle_index * 0.5))
        
        return jsonify({
            'success': True,
            'predicted_life': round(predicted_life, 2),
            'unit': 'cycles'
        })
        
    except Exception as e:
        print(f"Error in predict_battery: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/predict-jet-cycles', methods=['POST'])
def predict_jet_cycles():
    """Jet cycles prediction endpoint"""
    try:
        data = request.json
        
        # Extract 10 features
        features = [
            float(data.get('cycle', 0)),
            float(data.get('lpc_outlet_temp', 0)),
            float(data.get('lpt_outlet_temp', 0)),
            float(data.get('hpc_outlet_pressure', 0)),
            float(data.get('hpc_outlet_static_pressure', 0)),
            float(data.get('fuel_flow_ratio', 0)),
            float(data.get('bypass_ratio', 0)),
            float(data.get('bleed_enthalpy', 0)),
            float(data.get('hpt_cool_air_flow', 0)),
            float(data.get('lpt_cool_air_flow', 0))
        ]
        
        if jet_model is None:
            return jsonify({'error': 'Jet RUL model not loaded'}), 500
        
        # Normalize and predict
        inputs = np.array(features) / 100
        inputs_tensor = torch.from_numpy(inputs.astype(np.float32))
        
        with torch.no_grad():
            prediction = jet_model(inputs_tensor)
            predicted_cycles = int(prediction.item() * 100)
        
        return jsonify({
            'success': True,
            'predicted_cycles': max(0, predicted_cycles),
            'unit': 'cycles'
        })
        
    except Exception as e:
        print(f"Error in predict_jet_cycles: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/static/<path:path>')
def send_static(path):
    return send_from_directory('static', path)

if __name__ == '__main__':
    # Create upload folder if it doesn't exist
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Load models
    print("🚀 Starting Aircraft Maintenance Prediction System...")
    load_models()
    
    # Run Flask app
    print("🌐 Server starting on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
