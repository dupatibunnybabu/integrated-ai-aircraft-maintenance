"""
Setup Script for Aircraft Maintenance Prediction System
Run this script to copy required model files from the old project
"""

import os
import shutil
from pathlib import Path

# Define paths
OLD_PROJECT = r"C:\Users\VAIBHAVRAI\OneDrive\Desktop\Aircraft_maintenance"
NEW_PROJECT = r"C:\Users\VAIBHAVRAI\OneDrive\Desktop\AircraftFinal"

def setup_models():
    """Copy model files from old project to new project"""
    
    print("="*60)
    print("Aircraft Maintenance System - Setup")
    print("="*60)
    
    # Create Models directory if it doesn't exist
    models_dir = os.path.join(NEW_PROJECT, "Models")
    os.makedirs(models_dir, exist_ok=True)
    print(f"\n✓ Models directory: {models_dir}")
    
    # Files to copy
    files_to_copy = {
        'weights.pth': {
            'source': os.path.join(OLD_PROJECT, 'weights.pth'),
            'dest': os.path.join(models_dir, 'weights.pth'),
            'description': 'Jet Engine RUL Model'
        }
    }
    
    # Copy files
    print("\n" + "="*60)
    print("Copying Model Files")
    print("="*60)
    
    for filename, info in files_to_copy.items():
        source = info['source']
        dest = info['dest']
        desc = info['description']
        
        print(f"\n📄 {desc} ({filename})")
        print(f"   Source: {source}")
        print(f"   Dest:   {dest}")
        
        if os.path.exists(source):
            try:
                shutil.copy2(source, dest)
                print(f"   ✅ Copied successfully")
            except Exception as e:
                print(f"   ❌ Error: {str(e)}")
        else:
            print(f"   ⚠️  Source file not found")
    
    # Check YOLOv8 model
    print("\n" + "="*60)
    print("Checking YOLOv8 Model")
    print("="*60)
    
    yolo_models = [
        os.path.join(models_dir, 'best.pt'),
        os.path.join(models_dir, 'best (3).pt')
    ]
    
    yolo_found = False
    for model_path in yolo_models:
        if os.path.exists(model_path):
            size_mb = os.path.getsize(model_path) / (1024 * 1024)
            print(f"\n✅ Found: {os.path.basename(model_path)}")
            print(f"   Size: {size_mb:.2f} MB")
            yolo_found = True
    
    if not yolo_found:
        print("\n⚠️  YOLOv8 model not found!")
        print("   Please ensure 'best.pt' is in the Models/ directory")
        print("   Download from the training notebook or use existing model")
    
    # Create __init__.py in utils
    utils_dir = os.path.join(NEW_PROJECT, "utils")
    os.makedirs(utils_dir, exist_ok=True)
    
    init_file = os.path.join(utils_dir, '__init__.py')
    with open(init_file, 'w') as f:
        f.write('"""Utility modules for Aircraft Maintenance System"""\n')
    
    print("\n" + "="*60)
    print("Setup Complete!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Ensure YOLOv8 model (best.pt) is in Models/ directory")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Run the application: python app.py")
    print("4. Open browser: http://localhost:5000")
    print("\n" + "="*60)

if __name__ == "__main__":
    setup_models()
