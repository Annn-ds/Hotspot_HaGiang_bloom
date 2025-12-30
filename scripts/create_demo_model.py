"""
Create Demo Model for Testing Pipeline
Tạo model.pt giả để test pipeline (không cần training thật)
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
sys.path.append('.')

from src.models.model1_unet import UNetFlowerDetector

def create_demo_model():
    """Tạo model với random weights để test pipeline"""
    print("Creating demo model.pt (random weights)...")
    
    # Initialize model
    model = UNetFlowerDetector(in_channels=7, classes=1)
    
    # Save
    output_path = Path('models/pretrained/model.pt')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(model.state_dict(), output_path)
    
    print(f"✅ Demo model saved: {output_path}")
    print(f"   Size: {output_path.stat().st_size / 1e6:.1f} MB")
    print(f"   Note: This is for TESTING ONLY - random weights!")
    print(f"\n📝 Next: Run inference pipeline to test full workflow")

if __name__ == "__main__":
    create_demo_model()
