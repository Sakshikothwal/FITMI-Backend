#!/usr/bin/env python3
"""
FITMI Backend Setup Script
Automatically sets up the virtual try-on environment
"""

import os
import sys
import subprocess
import urllib.request
import zipfile
from pathlib import Path

def install_dependencies():
    """Install required Python packages"""
    print("📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def download_viton_hd_checkpoints():
    """Download VITON-HD model checkpoints"""
    print("🔄 Setting up VITON-HD checkpoints...")
    
    checkpoint_dir = Path("data/viton_hd/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Note: In a real implementation, you would download the actual checkpoints
    # For now, we'll create placeholder files
    checkpoint_files = ["seg_final.pth", "gmm_final.pth", "alias_final.pth"]
    
    for checkpoint in checkpoint_files:
        checkpoint_path = checkpoint_dir / checkpoint
        if not checkpoint_path.exists():
            print(f"⚠️  Creating placeholder for {checkpoint}")
            # Create empty file as placeholder
            checkpoint_path.touch()
    
    print("💡 Note: You need to download the actual VITON-HD checkpoints from:")
    print("   https://drive.google.com/drive/folders/0B8kXrnobEVh9fnJHX3lCZzEtd20yUVAtTk5HdWk2OVV0RGl6YXc0NWhMOTlvb1FKX3Z1OUk?resourcekey=0-OIXHrDwCX8ChjypUbJo4fQ&usp=sharing")
    
    return True

def setup_directories():
    """Create necessary directories"""
    print("📁 Setting up directory structure...")
    
    directories = [
        "uploads",
        "temp", 
        "cache",
        "logs",
        "embeddings",
        "data/viton_hd/checkpoints",
        "data/viton_hd/datasets",
        "results"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   Created: {directory}")
    
    print("✅ Directory structure created!")
    return True

def create_test_images():
    """Create sample test images for testing"""
    print("🖼️  Creating test images...")
    
    try:
        from PIL import Image, ImageDraw
        import numpy as np
        
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Create a realistic person image
        person_img = Image.new('RGB', (768, 1024), color='white')
        person_array = np.array(person_img)
        
        # Draw a simple human figure
        h, w = person_array.shape[:2]
        
        # Head (circle)
        center_x, center_y = w // 2, h // 6
        head_radius = min(w, h) // 12
        
        for i in range(h):
            for j in range(w):
                # Head
                if (i - center_y)**2 + (j - center_x)**2 < head_radius**2:
                    person_array[i, j] = [220, 180, 140]  # Skin color
                
                # Body
                elif (h//4 < i < h*3//4 and w//3 < j < w*2//3):
                    person_array[i, j] = [100, 150, 200]  # Current clothing
                
                # Arms
                elif (h//3 < i < h*2//3 and (w//6 < j < w//3 or w*2//3 < j < w*5//6)):
                    person_array[i, j] = [220, 180, 140]  # Skin color
        
        person_img = Image.fromarray(person_array)
        person_img.save(uploads_dir / "sample_person.jpg")
        
        # Create a garment image
        garment_img = Image.new('RGB', (768, 1024), color='white')
        garment_array = np.array(garment_img)
        
        # Add a t-shirt pattern
        for i in range(h//6, h*2//3):
            for j in range(w//4, w*3//4):
                # Main garment area
                if h//4 < i < h//2:
                    garment_array[i, j] = [255, 100, 100]  # Red shirt
                elif h//2 < i < h*2//3:
                    garment_array[i, j] = [200, 80, 80]  # Darker red
        
        garment_img = Image.fromarray(garment_array)
        garment_img.save(uploads_dir / "sample_garment.jpg")
        
        print(f"✅ Test images created in {uploads_dir}")
        print(f"   - sample_person.jpg")
        print(f"   - sample_garment.jpg")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to create test images: {e}")
        return False

def check_gpu_availability():
    """Check if GPU is available for PyTorch"""
    print("🖥️  Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"✅ GPU available: {gpu_name}")
            print(f"   CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠️  No GPU detected. Will use CPU (slower performance)")
            return False
    except ImportError:
        print("❌ PyTorch not installed")
        return False

def create_env_file():
    """Create environment configuration file"""
    print("⚙️  Creating environment configuration...")
    
    env_content = """# FITMI Backend Environment Configuration
# Copy this to .env and update with your values

# Model settings
DEVICE=cuda
ENABLE_HALF_PRECISION=true
BATCH_SIZE=1

# Paths (adjust as needed)
VITON_HD_CHECKPOINTS_PATH=data/viton_hd/checkpoints
DRESS_CODE_PATH=data/dress_code

# API settings
API_HOST=0.0.0.0
API_PORT=8000
MAX_FILE_SIZE=50000000

# Performance settings
ENABLE_CACHING=true
MAX_CACHE_SIZE=100
TIMEOUT=30.0

# Feature flags
ENABLE_BODY_ANALYSIS=true
ENABLE_STYLE_ADVICE=true
ENABLE_MULTI_GARMENT=true
"""
    
    env_file = Path(".env.example")
    env_file.write_text(env_content)
    
    print("✅ Environment configuration created (.env.example)")
    print("💡 Copy .env.example to .env and customize settings")
    
    return True

def main():
    """Run complete setup"""
    print("🚀 FITMI Backend Setup")
    print("=" * 40)
    
    # Check current directory
    cwd = Path.cwd()
    print(f"📂 Current directory: {cwd}")
    
    # Step 1: Create directories
    setup_directories()
    
    # Step 2: Check GPU
    check_gpu_availability()
    
    # Step 3: Install dependencies
    install_dependencies()
    
    # Step 4: Setup model checkpoints
    download_viton_hd_checkpoints()
    
    # Step 5: Create environment file
    create_env_file()
    
    # Step 6: Create test images
    create_test_images()
    
    print("\n" + "=" * 40)
    print("🎉 Setup completed!")
    print("\n📋 Next steps:")
    print("1. Download VITON-HD model checkpoints and place them in data/viton_hd/checkpoints/")
    print("2. Run tests: python test_virtual_tryon.py")
    print("3. Start the server: python scripts/app/main.py")
    print("4. Test API at: http://localhost:8000")
    
    print("\n💡 Quick test command:")
    print("   python test_virtual_tryon.py")

if __name__ == "__main__":
    main()
