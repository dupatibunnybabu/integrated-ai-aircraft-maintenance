"""
Jet Engine RUL Prediction Utility
PyTorch Neural Network Model
"""

import torch
import torch.nn as nn
import numpy as np
import os

class JetRulModel(nn.Module):
    """Jet Engine Remaining Useful Life Prediction Model"""
    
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

def load_jet_model(weights_path='Models/weights.pth'):
    """
    Load the pre-trained jet RUL model
    
    Args:
        weights_path: Path to the model weights file
        
    Returns:
        Loaded model in evaluation mode
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")
    
    model = JetRulModel(no_of_features=10)
    model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
    model.eval()
    return model

def predict_jet_cycles(model, inputs):
    """
    Predict remaining cycles using the jet model
    
    Args:
        model: Loaded JetRulModel
        inputs: List of 10 sensor parameters
        
    Returns:
        Predicted remaining cycles (integer)
    """
    if len(inputs) != 10:
        raise ValueError("Expected 10 input parameters")
    
    # Normalize inputs
    inputs_array = np.array(inputs, dtype=np.float32) / 100
    inputs_tensor = torch.from_numpy(inputs_array)
    
    # Predict
    with torch.no_grad():
        prediction = model(inputs_tensor)
        predicted_cycles = int(prediction.item() * 100)
    
    return max(0, predicted_cycles)

if __name__ == "__main__":
    # Test the model loading
    try:
        model = load_jet_model()
        print("✅ Jet RUL model loaded successfully")
        
        # Test prediction with dummy data
        test_inputs = [50, 1500, 1400, 500, 100, 0.5, 8.5, 400, 50, 25]
        result = predict_jet_cycles(model, test_inputs)
        print(f"Test prediction: {result} cycles")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
