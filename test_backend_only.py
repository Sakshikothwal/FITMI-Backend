#!/usr/bin/env python3
"""
BACKEND ONLY TEST
=================
Simple test for the precise garment fitter without any frontend dependencies
"""

import os
import time
from PIL import Image
from pathlib import Path

# Import the precise garment fitter
from precise_garment_fitter import precise_garment_fit

def test_backend_garment_fitting():
    """Test the backend garment fitting with available images"""
    print("🔧 TESTING PRECISE GARMENT FITTER - BACKEND ONLY")
    print("=" * 50)
    
    # Look for test images
    uploads_dir = Path("uploads")
    if not uploads_dir.exists():
        print("❌ No uploads directory found")
        print("   Create 'uploads' folder and add person.jpg and garment.jpg")
        return
    
    # Find person and garment images
    person_img_path = None
    garment_img_path = None
    
    # Look for specific test files
    test_files = [
        ("test_person.jpg", "person"),
        ("demo_person_green_shirt.jpg", "person"), 
        ("test_garment_premium.jpg", "garment"),
        ("demo_red_tshirt.jpg", "garment"),
        ("test_garment_red.jpg", "garment")
    ]
    
    for filename, img_type in test_files:
        file_path = uploads_dir / filename
        if file_path.exists():
            if img_type == "person" and person_img_path is None:
                person_img_path = file_path
                print(f"📸 Found person image: {filename}")
            elif img_type == "garment" and garment_img_path is None:
                garment_img_path = file_path  
                print(f"👕 Found garment image: {filename}")
    
    # If specific files not found, look for any images
    if person_img_path is None or garment_img_path is None:
        all_images = list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png"))
        # Filter out result files
        clean_images = [img for img in all_images if "result" not in img.stem.lower()]
        
        if len(clean_images) >= 2:
            if person_img_path is None:
                person_img_path = clean_images[0]
                print(f"📸 Using as person: {person_img_path.name}")
            if garment_img_path is None:
                garment_img_path = clean_images[1] if clean_images[1] != person_img_path else clean_images[0]
                print(f"👕 Using as garment: {garment_img_path.name}")
    
    if person_img_path is None or garment_img_path is None:
        print("❌ Could not find both person and garment images")
        print("   Please add test images to the uploads/ folder")
        return
    
    try:
        # Load images
        print(f"\n🔄 Loading images...")
        person_img = Image.open(person_img_path).convert('RGB')
        garment_img = Image.open(garment_img_path).convert('RGB')
        
        print(f"   Person: {person_img.size}")
        print(f"   Garment: {garment_img.size}")
        
        # Process with precise garment fitter
        print(f"\n🎯 Processing with Precise Garment Fitter...")
        start_time = time.time()
        
        result = precise_garment_fit(person_img, garment_img)
        
        processing_time = time.time() - start_time
        print(f"✅ Processing completed in {processing_time:.2f} seconds")
        
        # Save result
        result_path = Path("backend_test_result.jpg")
        result.save(result_path, quality=95)
        
        print(f"💾 Result saved to: {result_path}")
        print(f"📊 Result size: {result.size}")
        
        # Success!
        print(f"\n🎉 BACKEND TEST SUCCESSFUL!")
        print(f"   Input person: {person_img_path.name}")
        print(f"   Input garment: {garment_img_path.name}")
        print(f"   Output result: {result_path}")
        print(f"   Processing time: {processing_time:.2f}s")
        
    except Exception as e:
        print(f"❌ Error during processing: {str(e)}")
        import traceback
        traceback.print_exc()

def test_api_server_imports():
    """Test that API server can import the precise garment fitter"""
    print("\n🔧 TESTING API SERVER IMPORTS")
    print("=" * 30)
    
    try:
        # Test import
        from precise_garment_fitter import precise_garment_fit
        print("✅ Precise garment fitter imported successfully")
        
        # Test that it's callable
        if callable(precise_garment_fit):
            print("✅ Function is callable")
        else:
            print("❌ Function is not callable")
            
    except Exception as e:
        print(f"❌ Import failed: {str(e)}")

if __name__ == "__main__":
    # Test imports first
    test_api_server_imports()
    
    # Test actual processing
    test_backend_garment_fitting()
    
    print(f"\n📋 NEXT STEPS:")
    print(f"   1. Start API server: python api_server.py")
    print(f"   2. Test endpoint: POST http://localhost:8002/api/simple-virtual-try-on")
    print(f"   3. Upload person and garment images via Postman")
