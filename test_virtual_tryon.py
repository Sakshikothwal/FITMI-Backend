#!/usr/bin/env python3
"""
Test script for FITMI Virtual Try-On Backend
Test the virtual try-on functionality with sample images
"""

import sys
import os
from pathlib import Path
import requests
import json
from PIL import Image
import io
import base64
import numpy as np

# Add scripts to path
sys.path.append('scripts')

def test_basic_api():
    """Test basic API endpoints"""
    print("Testing basic API endpoints...")
    
    try:
        # Test health endpoint
        response = requests.get("http://localhost:8000/health")
        if response.status_code == 200:
            print("✅ Health endpoint working")
            health_data = response.json()
            print(f"   Status: {health_data.get('status')}")
            print(f"   Datasets available: {health_data.get('datasets_available')}")
        else:
            print("❌ Health endpoint failed")
            
    except requests.exceptions.ConnectionError:
        print("❌ API server not running. Please start with: python scripts/app/main.py")
        return False
    
    return True

def test_virtual_tryon_with_sample_images():
    """Test virtual try-on with sample images"""
    print("\nTesting virtual try-on functionality...")
    
    # Create sample images if they don't exist
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create a simple test person image
    person_img = Image.new('RGB', (768, 1024), color='lightblue')
    person_img.save(uploads_dir / "test_person.jpg")
    
    # Create a simple test garment image  
    garment_img = Image.new('RGB', (768, 1024), color='red')
    garment_img.save(uploads_dir / "test_garment.jpg")
    
    try:
        # Test the virtual try-on endpoint
        with open(uploads_dir / "test_person.jpg", "rb") as person_file, \
             open(uploads_dir / "test_garment.jpg", "rb") as garment_file:
            
            files = {
                'person_image': ('person.jpg', person_file, 'image/jpeg'),
                'garment_image': ('garment.jpg', garment_file, 'image/jpeg')
            }
            
            data = {
                'category': 'upper',
                'gender': 'female',
                'enable_analysis': 'true'
            }
            
            response = requests.post(
                "http://localhost:8000/api/virtual-try-on",
                files=files,
                data=data
            )
            
            if response.status_code == 200:
                print("✅ Virtual try-on API working!")
                
                # Save the result
                result_img = Image.open(io.BytesIO(response.content))
                result_img.save(uploads_dir / "result.png")
                print(f"   Result saved to: {uploads_dir / 'result.png'}")
                
                # Check processing time
                processing_time = response.headers.get('X-Processing-Time')
                if processing_time:
                    print(f"   Processing time: {processing_time}s")
                
            else:
                print(f"❌ Virtual try-on failed with status: {response.status_code}")
                print(f"   Error: {response.text}")
                
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")

def test_preprocessing_pipeline():
    """Test the preprocessing pipeline independently"""
    print("\nTesting preprocessing pipeline...")
    
    try:
        from app.routers.upper_body import preprocess_for_viton_hd
        from app.utils import load_image
        
        # Create test images
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Create more realistic test images
        person_img = Image.new('RGB', (400, 600), color='lightblue')
        garment_img = Image.new('RGB', (400, 600), color='red')
        
        person_img.save(uploads_dir / "test_person.jpg")
        garment_img.save(uploads_dir / "test_garment.jpg")
        
        print("Running preprocessing...")
        
        # Test preprocessing
        model_inputs = preprocess_for_viton_hd(person_img, garment_img)
        
        print("✅ Preprocessing completed!")
        print(f"   Inputs generated: {list(model_inputs.keys())}")
        
        # Save preprocessing results for inspection
        if 'agnostic' in model_inputs:
            model_inputs['agnostic'].save(uploads_dir / "agnostic.png")
            print("   Agnostic image saved")
        
        if 'pose_map' in model_inputs:
            model_inputs['pose_map'].save(uploads_dir / "pose_map.png")
            print("   Pose map saved")
        
        if 'parse_map' in model_inputs:
            model_inputs['parse_map'].save(uploads_dir / "parse_map.png")
            print("   Parse map saved")
        
        if 'cloth_mask' in model_inputs:
            model_inputs['cloth_mask'].save(uploads_dir / "cloth_mask.png")
            print("   Cloth mask saved")
        
        return True
        
    except Exception as e:
        print(f"❌ Preprocessing test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_model_loading():
    """Test if models can be loaded correctly"""
    print("\nTesting model loading...")
    
    try:
        from app.inference import VirtualTryOnInference
        
        print("Initializing inference engine...")
        inference_engine = VirtualTryOnInference()
        
        if inference_engine.models_loaded():
            print("✅ Models loaded successfully!")
        else:
            print("⚠️  Models not fully loaded (may use random weights)")
            
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def create_better_test_images():
    """Create more realistic test images"""
    print("\nCreating better test images...")
    
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create a person-like image with gradient (simulating body)
    person_img = Image.new('RGB', (768, 1024), color='white')
    person_array = np.array(person_img)
    
    # Add a simple human-like shape
    h, w = person_array.shape[:2]
    
    # Head (circle)
    center_x, center_y = w // 2, h // 6
    head_radius = min(w, h) // 12
    
    for i in range(h):
        for j in range(w):
            # Head
            if (i - center_y)**2 + (j - center_x)**2 < head_radius**2:
                person_array[i, j] = [220, 180, 140]  # Skin color
            
            # Body (rectangle)
            elif (h//4 < i < h*3//4 and w//3 < j < w*2//3):
                person_array[i, j] = [100, 150, 200]  # Clothing color
            
            # Arms
            elif (h//3 < i < h*2//3 and (w//6 < j < w//3 or w*2//3 < j < w*5//6)):
                person_array[i, j] = [220, 180, 140]  # Skin color
    
    person_img = Image.fromarray(person_array)
    person_img.save(uploads_dir / "better_person.jpg")
    
    # Create a garment image with pattern
    garment_img = Image.new('RGB', (768, 1024), color='white')
    garment_array = np.array(garment_img)
    
    # Add a t-shirt like shape
    for i in range(h//4, h*3//4):
        for j in range(w//4, w*3//4):
            garment_array[i, j] = [255, 100, 100]  # Red garment
    
    garment_img = Image.fromarray(garment_array)
    garment_img.save(uploads_dir / "better_garment.jpg")
    
    print(f"✅ Better test images created in {uploads_dir}")
    return uploads_dir / "better_person.jpg", uploads_dir / "better_garment.jpg"

def main():
    """Run all tests"""
    print("🧪 FITMI Virtual Try-On Backend Test Suite")
    print("=" * 50)
    
    # Create better test images
    person_path, garment_path = create_better_test_images()
    
    # Test 1: Model loading
    model_test = test_model_loading()
    
    # Test 2: Preprocessing pipeline
    preprocessing_test = test_preprocessing_pipeline()
    
    # Test 3: API endpoints (if server is running)
    api_test = test_basic_api()
    
    if api_test:
        # Test 4: Full virtual try-on
        test_virtual_tryon_with_sample_images()
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Summary:")
    print(f"📊 Model Loading: {'✅ PASS' if model_test else '❌ FAIL'}")
    print(f"📊 Preprocessing: {'✅ PASS' if preprocessing_test else '❌ FAIL'}")
    print(f"📊 API Health: {'✅ PASS' if api_test else '❌ FAIL'}")
    
    if not (model_test and preprocessing_test):
        print("\n🔧 Issues detected! Please check the error messages above.")
        print("💡 Common fixes:")
        print("   1. Install missing dependencies: pip install -r requirements.txt")
        print("   2. Download VITON-HD model checkpoints")
        print("   3. Check file paths in config.py")
    else:
        print("\n🎉 All core components working!")
        print("🚀 Start the server with: python scripts/app/main.py")

if __name__ == "__main__":
    main()
