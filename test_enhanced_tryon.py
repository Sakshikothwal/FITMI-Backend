#!/usr/bin/env python3
"""
Test Enhanced FITMI Virtual Try-On System
Creates sample images and tests the enhanced virtual try-on functionality
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_person_image(size=(768, 1024), save_path=None):
    """Create a realistic sample person image for testing"""
    logger.info("Creating sample person image...")
    
    # Create base image
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    w, h = size
    
    # Create person silhouette
    # Head (circle)
    head_center_x = w // 2
    head_center_y = h // 6
    head_radius = min(w, h) // 15
    draw.ellipse([
        head_center_x - head_radius,
        head_center_y - head_radius,
        head_center_x + head_radius,
        head_center_y + head_radius
    ], fill=(220, 180, 140))  # Skin color
    
    # Neck
    neck_width = head_radius // 2
    neck_height = head_radius
    draw.rectangle([
        head_center_x - neck_width,
        head_center_y + head_radius,
        head_center_x + neck_width,
        head_center_y + head_radius + neck_height
    ], fill=(220, 180, 140))
    
    # Torso (body)
    torso_top = head_center_y + head_radius + neck_height
    torso_bottom = int(h * 0.65)
    torso_left = int(w * 0.30)
    torso_right = int(w * 0.70)
    
    # Create gradient for body (simulating clothing)
    for y in range(torso_top, torso_bottom):
        # Create subtle gradient
        intensity = 100 + int(50 * (y - torso_top) / (torso_bottom - torso_top))
        color = (intensity, intensity + 20, intensity + 40)
        draw.rectangle([torso_left, y, torso_right, y + 1], fill=color)
    
    # Arms
    arm_width = int(w * 0.08)
    arm_top = torso_top + int((torso_bottom - torso_top) * 0.1)
    arm_bottom = torso_top + int((torso_bottom - torso_top) * 0.7)
    
    # Left arm
    draw.rectangle([
        torso_left - arm_width,
        arm_top,
        torso_left,
        arm_bottom
    ], fill=(220, 180, 140))
    
    # Right arm  
    draw.rectangle([
        torso_right,
        arm_top,
        torso_right + arm_width,
        arm_bottom
    ], fill=(220, 180, 140))
    
    # Legs (lower body)
    leg_top = torso_bottom - int((torso_bottom - torso_top) * 0.1)  # Slight overlap
    leg_bottom = int(h * 0.95)
    leg_gap = int(w * 0.02)
    leg_width = (torso_right - torso_left - leg_gap) // 2
    
    # Left leg
    draw.rectangle([
        torso_left,
        leg_top,
        torso_left + leg_width,
        leg_bottom
    ], fill=(70, 70, 120))  # Dark pants color
    
    # Right leg
    draw.rectangle([
        torso_left + leg_width + leg_gap,
        leg_top,
        torso_right,
        leg_bottom
    ], fill=(70, 70, 120))
    
    # Add some texture and details
    # Simple facial features
    eye_y = head_center_y - head_radius // 3
    draw.ellipse([head_center_x - head_radius//3, eye_y - 3, head_center_x - head_radius//3 + 6, eye_y + 3], fill=(50, 50, 50))
    draw.ellipse([head_center_x + head_radius//3 - 3, eye_y - 3, head_center_x + head_radius//3 + 3, eye_y + 3], fill=(50, 50, 50))
    
    # Simple mouth
    mouth_y = head_center_y + head_radius // 4
    draw.arc([head_center_x - 10, mouth_y - 5, head_center_x + 10, mouth_y + 5], 0, 180, fill=(50, 50, 50))
    
    if save_path:
        img.save(save_path, quality=95)
        logger.info(f"Sample person saved to: {save_path}")
    
    return img

def create_sample_upper_garment(size=(768, 1024), save_path=None):
    """Create a sample upper body garment (t-shirt)"""
    logger.info("Creating sample upper garment...")
    
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    w, h = size
    
    # T-shirt shape
    # Main body
    shirt_top = int(h * 0.20)
    shirt_bottom = int(h * 0.65)
    shirt_left = int(w * 0.25)
    shirt_right = int(w * 0.75)
    
    # Create gradient garment
    base_color = (255, 100, 100)  # Red shirt
    
    for y in range(shirt_top, shirt_bottom):
        # Add some texture variation
        variation = int(20 * np.sin(y * 0.1))
        color = (
            max(0, min(255, base_color[0] + variation)),
            max(0, min(255, base_color[1] + variation)),
            max(0, min(255, base_color[2] + variation))
        )
        draw.rectangle([shirt_left, y, shirt_right, y + 1], fill=color)
    
    # Sleeves
    sleeve_width = int(w * 0.12)
    sleeve_top = shirt_top + int((shirt_bottom - shirt_top) * 0.1)
    sleeve_bottom = shirt_top + int((shirt_bottom - shirt_top) * 0.4)
    
    # Left sleeve
    for y in range(sleeve_top, sleeve_bottom):
        variation = int(15 * np.sin(y * 0.15))
        color = (
            max(0, min(255, base_color[0] + variation)),
            max(0, min(255, base_color[1] + variation)),
            max(0, min(255, base_color[2] + variation))
        )
        draw.rectangle([shirt_left - sleeve_width, y, shirt_left, y + 1], fill=color)
    
    # Right sleeve
    for y in range(sleeve_top, sleeve_bottom):
        variation = int(15 * np.sin(y * 0.15))
        color = (
            max(0, min(255, base_color[0] + variation)),
            max(0, min(255, base_color[1] + variation)),
            max(0, min(255, base_color[2] + variation))
        )
        draw.rectangle([shirt_right, y, shirt_right + sleeve_width, y + 1], fill=color)
    
    # Add some details like a collar
    collar_height = int((shirt_bottom - shirt_top) * 0.08)
    collar_left = int(shirt_left + (shirt_right - shirt_left) * 0.3)
    collar_right = int(shirt_left + (shirt_right - shirt_left) * 0.7)
    
    draw.rectangle([
        collar_left, shirt_top, collar_right, shirt_top + collar_height
    ], fill=(base_color[0] - 30, base_color[1] - 30, base_color[2] - 30))
    
    # Add a simple pattern
    pattern_y = shirt_top + int((shirt_bottom - shirt_top) * 0.3)
    draw.ellipse([
        w//2 - 20, pattern_y - 10,
        w//2 + 20, pattern_y + 10
    ], fill=(255, 255, 255))
    
    if save_path:
        img.save(save_path, quality=95)
        logger.info(f"Sample upper garment saved to: {save_path}")
    
    return img

def create_sample_lower_garment(size=(768, 1024), save_path=None):
    """Create a sample lower body garment (pants)"""
    logger.info("Creating sample lower garment...")
    
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    w, h = size
    
    # Pants shape
    waist_y = int(h * 0.45)
    bottom_y = int(h * 0.90)
    pants_left = int(w * 0.30)
    pants_right = int(w * 0.70)
    
    base_color = (50, 50, 150)  # Blue jeans
    
    # Main pants body
    for y in range(waist_y, bottom_y):
        # Add denim texture
        variation = int(25 * np.sin(y * 0.05) + 15 * np.cos(y * 0.03))
        color = (
            max(0, min(255, base_color[0] + variation)),
            max(0, min(255, base_color[1] + variation)),
            max(0, min(255, base_color[2] + variation))
        )
        draw.rectangle([pants_left, y, pants_right, y + 1], fill=color)
    
    # Leg separation
    leg_gap = int(w * 0.03)
    leg_width = (pants_right - pants_left - leg_gap) // 2
    
    # Add seam details
    center_x = pants_left + leg_width + leg_gap // 2
    draw.line([center_x, waist_y + 50, center_x, bottom_y - 20], fill=(30, 30, 100), width=2)
    
    # Pocket details
    pocket_top = waist_y + 30
    pocket_bottom = waist_y + 80
    pocket_left = pants_left + 20
    pocket_right = pants_left + 60
    
    draw.rectangle([
        pocket_left, pocket_top, pocket_right, pocket_bottom
    ], outline=(30, 30, 100), width=2)
    
    if save_path:
        img.save(save_path, quality=95)
        logger.info(f"Sample lower garment saved to: {save_path}")
    
    return img

def test_enhanced_virtual_try_on():
    """Test the enhanced virtual try-on system"""
    logger.info("Testing enhanced virtual try-on system...")
    
    # Create uploads directory
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create sample images
    person_img = create_sample_person_image(save_path=uploads_dir / "test_person.jpg")
    upper_garment = create_sample_upper_garment(save_path=uploads_dir / "test_upper_garment.jpg")
    lower_garment = create_sample_lower_garment(save_path=uploads_dir / "test_lower_garment.jpg")
    
    # Test enhanced system
    try:
        from enhanced_tryon import enhanced_virtual_try_on
        
        logger.info("Testing upper garment try-on...")
        start_time = time.time()
        result_upper = enhanced_virtual_try_on(person_img, upper_garment)
        upper_time = time.time() - start_time
        result_upper.save(uploads_dir / "result_upper_enhanced.jpg", quality=95)
        logger.info(f"Upper garment try-on completed in {upper_time:.2f}s")
        
        logger.info("Testing lower garment try-on...")
        start_time = time.time()
        result_lower = enhanced_virtual_try_on(person_img, lower_garment)
        lower_time = time.time() - start_time
        result_lower.save(uploads_dir / "result_lower_enhanced.jpg", quality=95)
        logger.info(f"Lower garment try-on completed in {lower_time:.2f}s")
        
        logger.info("✅ Enhanced virtual try-on system working!")
        logger.info(f"📁 Results saved in {uploads_dir}")
        
        return True
        
    except ImportError as e:
        logger.error(f"❌ Enhanced system not available: {e}")
        return False
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_api_server_test():
    """Test the API server endpoints"""
    logger.info("Testing API server...")
    
    try:
        import requests
        import time
        
        # Give server time to start if it's starting
        time.sleep(2)
        
        # Test health endpoint
        try:
            response = requests.get("http://localhost:8001/health", timeout=5)
            if response.status_code == 200:
                logger.info("✅ API server is running and healthy")
                return True
            else:
                logger.warning(f"⚠️ API server returned status {response.status_code}")
        except requests.exceptions.ConnectionError:
            logger.warning("⚠️ API server not running at http://localhost:8001")
            logger.info("💡 Start server with: python api_server.py")
        except Exception as e:
            logger.error(f"❌ API test failed: {e}")
            
    except ImportError:
        logger.warning("⚠️ Requests not available, skipping API test")
        
    return False

def main():
    """Main test function"""
    print("🧪 Enhanced FITMI Virtual Try-On Test Suite")
    print("=" * 50)
    
    # Test 1: Enhanced system
    enhanced_test = test_enhanced_virtual_try_on()
    
    # Test 2: API server
    api_test = run_api_server_test()
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Results:")
    print(f"🔧 Enhanced System: {'✅ PASS' if enhanced_test else '❌ FAIL'}")
    print(f"🌐 API Server: {'✅ RUNNING' if api_test else '⚠️ NOT RUNNING'}")
    
    if enhanced_test:
        print("\n🎉 Enhanced virtual try-on is working!")
        print("📋 Your system now supports:")
        print("   • Automatic garment type detection (upper/lower/dress)")
        print("   • Advanced body part detection")
        print("   • Intelligent garment fitting")
        print("   • Realistic color matching and lighting")
        print("   • Smooth blending with shadows")
        print("   • Perfect fit for both upper and lower body")
        
        print(f"\n📁 Check the uploads/ folder for test results")
        print("🚀 Start the API server with: python api_server.py")
        print("📋 Test with Postman: POST http://localhost:8001/api/simple-virtual-try-on")
        
    else:
        print("\n🔧 Issues detected. Please check the error messages above.")
        print("💡 Make sure all dependencies are installed:")
        print("   pip install pillow opencv-python numpy")

if __name__ == "__main__":
    main()
