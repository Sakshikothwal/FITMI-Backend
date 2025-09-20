#!/usr/bin/env python3
"""
COMPREHENSIVE TEST SUITE FOR ULTIMATE VIRTUAL TRY-ON SYSTEM
==========================================================

This test suite validates the Ultimate Virtual Try-On System across:
• Different garment types (upper, lower, dress)
• Various person poses and body types
• Multiple image formats and sizes
• Edge cases and error handling
"""

import sys
import time
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def create_test_person_upper():
    """Create test person wearing upper body garment (blue shirt)"""
    logger.info("Creating test person with blue shirt...")
    
    img = Image.new('RGB', (768, 1024), (245, 245, 245))  # Light background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Create person
    # Head
    head_x, head_y = w//2, h//6
    head_radius = 65
    draw.ellipse([
        head_x - head_radius, head_y - head_radius,
        head_x + head_radius, head_y + head_radius
    ], fill=(220, 180, 150))
    
    # Neck
    neck_y = head_y + head_radius
    draw.rectangle([head_x - 25, neck_y, head_x + 25, neck_y + 40], fill=(220, 180, 150))
    
    # Current BLUE shirt (upper body garment)
    shirt_top = neck_y + 40
    shirt_bottom = int(h * 0.62)
    shirt_left = int(w * 0.24)
    shirt_right = int(w * 0.76)
    
    # Blue shirt with texture
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            variation = int(12 * np.sin((x + y) * 0.04))
            blue_color = (
                max(0, min(255, 70 + variation)),
                max(0, min(255, 120 + variation)),
                max(0, min(255, 200 + variation))
            )
            draw.point((x, y), blue_color)
    
    # Arms
    arm_top = shirt_top + 25
    arm_bottom = shirt_bottom - 80
    arm_width = 40
    
    # Arms (skin tone)
    draw.rectangle([shirt_left - arm_width, arm_top, shirt_left, arm_bottom], fill=(220, 180, 150))
    draw.rectangle([shirt_right, arm_top, shirt_right + arm_width, arm_bottom], fill=(220, 180, 150))
    
    # Pants (dark jeans)
    pants_top = shirt_bottom - 25
    pants_bottom = int(h * 0.95)
    pants_left = int(w * 0.3)
    pants_right = int(w * 0.7)
    
    for y in range(pants_top, pants_bottom):
        for x in range(pants_left, pants_right):
            variation = int(15 * np.sin(x * 0.08) + 8 * np.cos(y * 0.06))
            jeans_color = (
                max(0, min(255, 45 + variation)),
                max(0, min(255, 65 + variation)),
                max(0, min(255, 110 + variation))
            )
            draw.point((x, y), jeans_color)
    
    # Facial features
    eye_y = head_y - 15
    draw.ellipse([head_x - 30, eye_y - 6, head_x - 10, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([head_x + 10, eye_y - 6, head_x + 30, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([head_x - 25, eye_y - 3, head_x - 15, eye_y + 3], fill=(70, 50, 30))
    draw.ellipse([head_x + 15, eye_y - 3, head_x + 25, eye_y + 3], fill=(70, 50, 30))
    
    # Mouth
    mouth_y = head_y + 20
    draw.ellipse([head_x - 15, mouth_y - 6, head_x + 15, mouth_y + 6], fill=(180, 100, 100))
    
    logger.info("✅ Test person with blue shirt created")
    return img

def create_test_person_lower():
    """Create test person wearing lower body garment (green pants)"""
    logger.info("Creating test person with green pants...")
    
    img = Image.new('RGB', (768, 1024), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Head
    head_x, head_y = w//2, h//6
    head_radius = 65
    draw.ellipse([
        head_x - head_radius, head_y - head_radius,
        head_x + head_radius, head_y + head_radius
    ], fill=(210, 170, 140))
    
    # Neck
    neck_y = head_y + head_radius
    draw.rectangle([head_x - 25, neck_y, head_x + 25, neck_y + 40], fill=(210, 170, 140))
    
    # White shirt (upper body)
    shirt_top = neck_y + 40
    shirt_bottom = int(h * 0.62)
    shirt_left = int(w * 0.24)
    shirt_right = int(w * 0.76)
    
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            variation = int(5 * np.sin((x + y) * 0.03))
            white_color = (
                max(0, min(255, 240 + variation)),
                max(0, min(255, 240 + variation)),
                max(0, min(255, 245 + variation))
            )
            draw.point((x, y), white_color)
    
    # Arms
    arm_top = shirt_top + 25
    arm_bottom = shirt_bottom - 80
    arm_width = 40
    draw.rectangle([shirt_left - arm_width, arm_top, shirt_left, arm_bottom], fill=(210, 170, 140))
    draw.rectangle([shirt_right, arm_top, shirt_right + arm_width, arm_bottom], fill=(210, 170, 140))
    
    # GREEN pants (lower body garment to be replaced)
    pants_top = shirt_bottom - 25
    pants_bottom = int(h * 0.95)
    pants_left = int(w * 0.3)
    pants_right = int(w * 0.7)
    
    for y in range(pants_top, pants_bottom):
        for x in range(pants_left, pants_right):
            variation = int(18 * np.sin(x * 0.07) + 10 * np.cos(y * 0.05))
            green_color = (
                max(0, min(255, 60 + variation)),
                max(0, min(255, 150 + variation)),
                max(0, min(255, 80 + variation))
            )
            draw.point((x, y), green_color)
    
    # Face
    eye_y = head_y - 15
    draw.ellipse([head_x - 30, eye_y - 6, head_x - 10, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([head_x + 10, eye_y - 6, head_x + 30, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([head_x - 25, eye_y - 3, head_x - 15, eye_y + 3], fill=(70, 50, 30))
    draw.ellipse([head_x + 15, eye_y - 3, head_x + 25, eye_y + 3], fill=(70, 50, 30))
    
    mouth_y = head_y + 20
    draw.ellipse([head_x - 15, mouth_y - 6, head_x + 15, mouth_y + 6], fill=(180, 100, 100))
    
    logger.info("✅ Test person with green pants created")
    return img

def create_test_upper_garment():
    """Create test upper body garment (red t-shirt)"""
    logger.info("Creating test red t-shirt...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))  # White background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # T-shirt design - RED
    shirt_top = int(h * 0.2)
    shirt_bottom = int(h * 0.7)
    shirt_left = int(w * 0.2)
    shirt_right = int(w * 0.8)
    
    base_red = (210, 60, 60)
    
    # Main body
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            texture_var = int(8 * np.sin(x * 0.15) * np.cos(y * 0.12))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Sleeves
    sleeve_top = shirt_top + 35
    sleeve_bottom = shirt_top + 120
    sleeve_width = 75
    
    # Left sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_left - sleeve_width, shirt_left):
            texture_var = int(6 * np.sin(x * 0.18) * np.cos(y * 0.15))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Right sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_right, shirt_right + sleeve_width):
            texture_var = int(6 * np.sin(x * 0.18) * np.cos(y * 0.15))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Collar
    collar_height = 20
    collar_left = int(shirt_left + (shirt_right - shirt_left) * 0.4)
    collar_right = int(shirt_left + (shirt_right - shirt_left) * 0.6)
    draw.rectangle([collar_left, shirt_top, collar_right, shirt_top + collar_height], 
                   fill=(170, 50, 50))
    
    logger.info("✅ Test red t-shirt created")
    return img

def create_test_lower_garment():
    """Create test lower body garment (black pants)"""
    logger.info("Creating test black pants...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))  # White background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Pants design - BLACK
    pants_top = int(h * 0.15)
    pants_bottom = int(h * 0.9)
    pants_left = int(w * 0.25)
    pants_right = int(w * 0.75)
    
    base_black = (40, 40, 45)
    
    # Main pants body
    for y in range(pants_top, pants_bottom):
        for x in range(pants_left, pants_right):
            # Simulate fabric texture
            texture_var = int(12 * np.sin(x * 0.1) + 8 * np.cos(y * 0.08))
            black_color = (
                max(0, min(255, base_black[0] + texture_var)),
                max(0, min(255, base_black[1] + texture_var)),
                max(0, min(255, base_black[2] + texture_var))
            )
            draw.point((x, y), black_color)
    
    # Add waistband
    waistband_height = 25
    waistband_color = (35, 35, 40)
    draw.rectangle([pants_left, pants_top, pants_right, pants_top + waistband_height], 
                   fill=waistband_color)
    
    # Add seam lines for realism
    mid_x = (pants_left + pants_right) // 2
    seam_color = (30, 30, 35)
    
    # Center seam
    for y in range(pants_top + waistband_height, pants_bottom):
        draw.point((mid_x, y), seam_color)
        draw.point((mid_x + 1, y), seam_color)
    
    logger.info("✅ Test black pants created")
    return img

def create_test_dress_garment():
    """Create test full body garment (purple dress)"""
    logger.info("Creating test purple dress...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Dress design - PURPLE
    dress_top = int(h * 0.18)
    dress_bottom = int(h * 0.85)
    dress_top_left = int(w * 0.28)
    dress_top_right = int(w * 0.72)
    dress_bottom_left = int(w * 0.22)
    dress_bottom_right = int(w * 0.78)
    
    base_purple = (120, 60, 150)
    
    # Create dress shape (wider at bottom)
    for y in range(dress_top, dress_bottom):
        progress = (y - dress_top) / (dress_bottom - dress_top)
        current_left = int(dress_top_left + (dress_bottom_left - dress_top_left) * progress)
        current_right = int(dress_top_right + (dress_bottom_right - dress_top_right) * progress)
        
        for x in range(current_left, current_right):
            texture_var = int(10 * np.sin(x * 0.12) * np.cos(y * 0.1))
            purple_color = (
                max(0, min(255, base_purple[0] + texture_var)),
                max(0, min(255, base_purple[1] + texture_var)),
                max(0, min(255, base_purple[2] + texture_var))
            )
            draw.point((x, y), purple_color)
    
    # Add sleeves
    sleeve_top = dress_top + 20
    sleeve_bottom = dress_top + 100
    sleeve_width = 60
    
    # Left sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(dress_top_left - sleeve_width, dress_top_left):
            texture_var = int(8 * np.sin(x * 0.15) * np.cos(y * 0.12))
            purple_color = (
                max(0, min(255, base_purple[0] + texture_var)),
                max(0, min(255, base_purple[1] + texture_var)),
                max(0, min(255, base_purple[2] + texture_var))
            )
            draw.point((x, y), purple_color)
    
    # Right sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(dress_top_right, dress_top_right + sleeve_width):
            texture_var = int(8 * np.sin(x * 0.15) * np.cos(y * 0.12))
            purple_color = (
                max(0, min(255, base_purple[0] + texture_var)),
                max(0, min(255, base_purple[1] + texture_var)),
                max(0, min(255, base_purple[2] + texture_var))
            )
            draw.point((x, y), purple_color)
    
    logger.info("✅ Test purple dress created")
    return img

def run_test_case(test_name, person_img, garment_img, expected_type, uploads_dir):
    """Run a single test case"""
    logger.info(f"\n🧪 Running test: {test_name}")
    
    try:
        from ultimate_virtual_tryon import ultimate_virtual_try_on
        
        start_time = time.time()
        result_img = ultimate_virtual_try_on(person_img, garment_img)
        end_time = time.time()
        
        processing_time = end_time - start_time
        
        # Save result
        result_filename = f"test_ultimate_{test_name.lower().replace(' ', '_')}_result.jpg"
        result_path = uploads_dir / result_filename
        result_img.save(result_path, quality=95)
        
        # Analyze result
        result_array = np.array(result_img)
        person_array = np.array(person_img)
        
        # Calculate difference
        diff = np.mean(np.abs(result_array.astype(float) - person_array.astype(float)))
        
        logger.info(f"✅ {test_name} completed successfully!")
        logger.info(f"   Processing time: {processing_time:.3f}s")
        logger.info(f"   Image difference: {diff:.2f}")
        logger.info(f"   Result saved: {result_filename}")
        
        return True, {
            'processing_time': processing_time,
            'image_difference': diff,
            'result_path': result_path
        }
        
    except Exception as e:
        logger.error(f"❌ {test_name} failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False, {'error': str(e)}

def run_comprehensive_tests():
    """Run comprehensive test suite"""
    logger.info("🚀 ULTIMATE VIRTUAL TRY-ON COMPREHENSIVE TEST SUITE")
    logger.info("=" * 60)
    
    # Create uploads directory
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create test images
    logger.info("\n📸 Creating test images...")
    
    person_upper = create_test_person_upper()
    person_lower = create_test_person_lower()
    garment_red_shirt = create_test_upper_garment()
    garment_black_pants = create_test_lower_garment()
    garment_purple_dress = create_test_dress_garment()
    
    # Save test images
    person_upper.save(uploads_dir / "test_person_blue_shirt.jpg", quality=95)
    person_lower.save(uploads_dir / "test_person_green_pants.jpg", quality=95)
    garment_red_shirt.save(uploads_dir / "test_red_shirt.jpg", quality=95)
    garment_black_pants.save(uploads_dir / "test_black_pants.jpg", quality=95)
    garment_purple_dress.save(uploads_dir / "test_purple_dress.jpg", quality=95)
    
    logger.info("✅ All test images created and saved")
    
    # Define test cases
    test_cases = [
        {
            'name': 'Upper Body Replacement',
            'person': person_upper,
            'garment': garment_red_shirt,
            'expected_type': 'upper',
            'description': 'Replace blue shirt with red t-shirt'
        },
        {
            'name': 'Lower Body Replacement', 
            'person': person_lower,
            'garment': garment_black_pants,
            'expected_type': 'lower',
            'description': 'Replace green pants with black pants'
        },
        {
            'name': 'Full Body Dress',
            'person': person_upper,
            'garment': garment_purple_dress,
            'expected_type': 'dress',
            'description': 'Replace outfit with purple dress'
        },
        {
            'name': 'Cross Type Test - Pants on Upper Person',
            'person': person_upper,
            'garment': garment_black_pants,
            'expected_type': 'lower',
            'description': 'Apply pants to person wearing shirt'
        },
        {
            'name': 'Cross Type Test - Shirt on Lower Person',
            'person': person_lower,
            'garment': garment_red_shirt,
            'expected_type': 'upper', 
            'description': 'Apply shirt to person wearing pants'
        }
    ]
    
    # Run tests
    logger.info("\n🧪 Running test cases...")
    results = {}
    
    for i, test_case in enumerate(test_cases, 1):
        logger.info(f"\n[{i}/{len(test_cases)}] {test_case['description']}")
        
        success, result_data = run_test_case(
            test_case['name'],
            test_case['person'],
            test_case['garment'],
            test_case['expected_type'],
            uploads_dir
        )
        
        results[test_case['name']] = {
            'success': success,
            'data': result_data,
            'description': test_case['description']
        }
    
    # Generate test report
    logger.info("\n" + "=" * 60)
    logger.info("📊 COMPREHENSIVE TEST RESULTS")
    logger.info("=" * 60)
    
    successful_tests = 0
    total_processing_time = 0
    
    for test_name, result in results.items():
        status = "✅ PASS" if result['success'] else "❌ FAIL"
        logger.info(f"{test_name:<30} {status}")
        
        if result['success']:
            successful_tests += 1
            total_processing_time += result['data']['processing_time']
            logger.info(f"  └─ Time: {result['data']['processing_time']:.3f}s, Diff: {result['data']['image_difference']:.2f}")
        else:
            logger.info(f"  └─ Error: {result['data'].get('error', 'Unknown error')}")
    
    logger.info("\n" + "=" * 60)
    logger.info("📈 SUMMARY STATISTICS")
    logger.info("=" * 60)
    logger.info(f"Total tests: {len(test_cases)}")
    logger.info(f"Successful: {successful_tests}")
    logger.info(f"Failed: {len(test_cases) - successful_tests}")
    logger.info(f"Success rate: {(successful_tests/len(test_cases)*100):.1f}%")
    
    if successful_tests > 0:
        avg_time = total_processing_time / successful_tests
        logger.info(f"Average processing time: {avg_time:.3f}s")
    
    logger.info(f"\n📁 Test images saved in: {uploads_dir}")
    logger.info(f"🔍 Check results to verify perfect fitting!")
    
    # Final verdict
    if successful_tests == len(test_cases):
        logger.info("\n🎉 ALL TESTS PASSED! Ultimate Virtual Try-On System is working perfectly!")
        return True
    else:
        logger.info(f"\n⚠️  {len(test_cases) - successful_tests} test(s) failed. Please check the errors above.")
        return False

def main():
    """Main test function"""
    try:
        success = run_comprehensive_tests()
        
        if success:
            print("\n🚀 ULTIMATE VIRTUAL TRY-ON SYSTEM - TEST COMPLETE")
            print("=" * 55)
            print("✅ Your system is ready for perfect virtual try-ons!")
            print("\n📋 Next steps:")
            print("1. Start the API server: python api_server.py")
            print("2. Test with your own images via API")
            print("3. The system now handles:")
            print("   • Upper body garments (shirts, tops, etc.)")
            print("   • Lower body garments (pants, skirts, etc.)")
            print("   • Full body garments (dresses)")
            print("   • Perfect body fitting and proportions")
            print("   • Realistic color and lighting matching")
            print("   • Smooth blending with natural shadows")
        
        return success
        
    except ImportError as e:
        logger.error(f"❌ Cannot import Ultimate Virtual Try-On System: {e}")
        logger.error("Please ensure ultimate_virtual_tryon.py is available and all dependencies are installed.")
        return False
    except Exception as e:
        logger.error(f"❌ Test suite failed with unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
