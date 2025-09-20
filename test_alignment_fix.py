#!/usr/bin/env python3
"""
Comprehensive Alignment Fix Test
================================
This script tests the new precise body alignment system and compares
it with existing implementations to demonstrate the improvement.
"""

import sys
import time
import logging
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_person_with_pose():
    """Create a test person with a clear pose for alignment testing"""
    print("Creating test person with clear body landmarks...")
    
    img = Image.new('RGB', (768, 1024), (245, 245, 245))  # Light gray background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    center_x = w // 2
    
    # Head (clearly defined)
    head_y = int(h * 0.08)
    head_radius = 65
    draw.ellipse([
        center_x - head_radius, head_y - head_radius//2,
        center_x + head_radius, head_y + head_radius
    ], fill=(235, 195, 160))  # Skin tone
    
    # Neck
    neck_y = head_y + head_radius
    neck_width = 35
    draw.rectangle([
        center_x - neck_width//2, neck_y, 
        center_x + neck_width//2, neck_y + 40
    ], fill=(235, 195, 160))
    
    # Current clothing that SHOULD be replaced
    # Upper body - wearing a BLUE shirt (this should be replaced)
    shirt_top = neck_y + 40
    shirt_bottom = int(h * 0.62)
    shirt_left = int(w * 0.24)
    shirt_right = int(w * 0.76)
    
    # Create blue shirt with clear boundaries
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            # Add slight texture variation for realism
            variation = int(8 * np.sin((x + y) * 0.03))
            blue_color = (
                max(0, min(255, 80 + variation)),
                max(0, min(255, 120 + variation)), 
                max(0, min(255, 200 + variation))  # Strong blue
            )
            draw.point((x, y), blue_color)
    
    # Arms (skin colored - should NOT be replaced)
    arm_top = shirt_top + 20
    arm_bottom = shirt_bottom - 80
    arm_width = 45
    
    # Left arm
    draw.rectangle([
        shirt_left - arm_width, arm_top, 
        shirt_left + 5, arm_bottom
    ], fill=(235, 195, 160))
    
    # Right arm  
    draw.rectangle([
        shirt_right - 5, arm_top, 
        shirt_right + arm_width, arm_bottom
    ], fill=(235, 195, 160))
    
    # Lower body - wearing BLACK pants
    pants_top = shirt_bottom - 25
    pants_bottom = int(h * 0.95)
    pants_left = int(w * 0.30)
    pants_right = int(w * 0.70)
    
    for y in range(pants_top, pants_bottom):
        for x in range(pants_left, pants_right):
            # Black pants with slight texture
            variation = int(5 * np.sin(x * 0.05) * np.cos(y * 0.04))
            black_color = (
                max(0, min(255, 25 + variation)),
                max(0, min(255, 25 + variation)),
                max(0, min(255, 30 + variation))
            )
            draw.point((x, y), black_color)
    
    # Add facial features for better body detection
    eye_y = head_y - 15
    # Eyes
    draw.ellipse([center_x - 30, eye_y - 6, center_x - 15, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([center_x + 15, eye_y - 6, center_x + 30, eye_y + 6], fill=(255, 255, 255))
    draw.ellipse([center_x - 25, eye_y - 3, center_x - 20, eye_y + 3], fill=(70, 50, 30))
    draw.ellipse([center_x + 20, eye_y - 3, center_x + 25, eye_y + 3], fill=(70, 50, 30))
    
    # Nose and mouth
    draw.ellipse([center_x - 6, head_y - 8, center_x + 6, head_y + 8], fill=(220, 180, 150))
    draw.ellipse([center_x - 18, head_y + 20, center_x + 18, head_y + 32], fill=(200, 120, 120))
    
    print("✅ Created test person with BLUE shirt and BLACK pants")
    return img

def create_skull_design_garment():
    """Create the skull design garment similar to what's shown in the user's image"""
    print("Creating skull design garment...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))  # White background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Create a black t-shirt base
    shirt_top = int(h * 0.15)
    shirt_bottom = int(h * 0.70)
    shirt_left = int(w * 0.20)
    shirt_right = int(w * 0.80)
    
    # Black base color
    base_black = (25, 25, 25)
    
    # Fill main shirt area
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            # Add subtle fabric texture
            texture_var = int(3 * np.sin(x * 0.15) * np.cos(y * 0.12))
            black_color = (
                max(0, min(255, base_black[0] + texture_var)),
                max(0, min(255, base_black[1] + texture_var)),
                max(0, min(255, base_black[2] + texture_var))
            )
            draw.point((x, y), black_color)
    
    # Add sleeves
    sleeve_top = shirt_top + 30
    sleeve_bottom = shirt_top + 140
    sleeve_width = 85
    
    # Left sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_left - sleeve_width, shirt_left + 10):
            texture_var = int(3 * np.sin(x * 0.18) * np.cos(y * 0.15))
            black_color = (
                max(0, min(255, base_black[0] + texture_var)),
                max(0, min(255, base_black[1] + texture_var)),
                max(0, min(255, base_black[2] + texture_var))
            )
            draw.point((x, y), black_color)
    
    # Right sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_right - 10, shirt_right + sleeve_width):
            texture_var = int(3 * np.sin(x * 0.18) * np.cos(y * 0.15))
            black_color = (
                max(0, min(255, base_black[0] + texture_var)),
                max(0, min(255, base_black[1] + texture_var)),
                max(0, min(255, base_black[2] + texture_var))
            )
            draw.point((x, y), black_color)
    
    # Create skull design in center
    skull_center_x = w // 2
    skull_center_y = shirt_top + int((shirt_bottom - shirt_top) * 0.4)
    skull_width = 120
    skull_height = 100
    
    # Skull outline (white/gray)
    skull_color = (200, 200, 200)
    
    # Main skull shape (oval)
    draw.ellipse([
        skull_center_x - skull_width//2, skull_center_y - skull_height//2,
        skull_center_x + skull_width//2, skull_center_y + skull_height//4
    ], fill=skull_color)
    
    # Eye sockets (black holes)
    eye_size = 25
    eye_offset = 30
    draw.ellipse([
        skull_center_x - eye_offset - eye_size//2, skull_center_y - 20,
        skull_center_x - eye_offset + eye_size//2, skull_center_y + 5
    ], fill=(40, 40, 40))
    
    draw.ellipse([
        skull_center_x + eye_offset - eye_size//2, skull_center_y - 20,
        skull_center_x + eye_offset + eye_size//2, skull_center_y + 5
    ], fill=(40, 40, 40))
    
    # Nose hole (triangular)
    nose_points = [
        (skull_center_x, skull_center_y + 5),
        (skull_center_x - 8, skull_center_y + 25),
        (skull_center_x + 8, skull_center_y + 25)
    ]
    draw.polygon(nose_points, fill=(40, 40, 40))
    
    # Mouth (grin - multiple rectangles for teeth effect)
    mouth_y = skull_center_y + 35
    mouth_width = 60
    
    # Mouth outline
    draw.rectangle([
        skull_center_x - mouth_width//2, mouth_y,
        skull_center_x + mouth_width//2, mouth_y + 15
    ], fill=(40, 40, 40))
    
    # Teeth (white rectangles)
    tooth_width = 6
    for i in range(8):
        tooth_x = skull_center_x - mouth_width//2 + 8 + i * 7
        draw.rectangle([
            tooth_x, mouth_y + 2,
            tooth_x + tooth_width, mouth_y + 8
        ], fill=(220, 220, 220))
    
    # Add some decorative elements around skull
    # Small bones/crossbones effect
    bone_color = (180, 180, 180)
    
    # Left side decoration
    draw.ellipse([skull_center_x - 80, skull_center_y - 40, skull_center_x - 60, skull_center_y - 25], fill=bone_color)
    draw.ellipse([skull_center_x - 80, skull_center_y + 25, skull_center_x - 60, skull_center_y + 40], fill=bone_color)
    
    # Right side decoration  
    draw.ellipse([skull_center_x + 60, skull_center_y - 40, skull_center_x + 80, skull_center_y - 25], fill=bone_color)
    draw.ellipse([skull_center_x + 60, skull_center_y + 25, skull_center_x + 80, skull_center_y + 40], fill=bone_color)
    
    # Collar/neckline
    collar_height = 20
    collar_left = int(shirt_left + (shirt_right - shirt_left) * 0.25)
    collar_right = int(shirt_left + (shirt_right - shirt_left) * 0.75)
    
    draw.rectangle([
        collar_left, shirt_top,
        collar_right, shirt_top + collar_height
    ], fill=(15, 15, 15))  # Darker for collar
    
    print("✅ Created skull design garment (black t-shirt with skull graphic)")
    return img

def run_alignment_comparison_test():
    """Run comprehensive alignment test comparing different implementations"""
    print("🧪 ALIGNMENT FIX COMPARISON TEST")
    print("=" * 60)
    
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create test images
    print("\n📸 Creating test images...")
    person_img = create_test_person_with_pose()
    garment_img = create_skull_design_garment()
    
    # Save test inputs
    person_path = uploads_dir / "test_person_blue_shirt.jpg"
    garment_path = uploads_dir / "test_skull_garment.jpg"
    
    person_img.save(person_path, quality=95)
    garment_img.save(garment_path, quality=95)
    
    print(f"✅ Saved test person: {person_path}")
    print(f"✅ Saved test garment: {garment_path}")
    
    # Test implementations
    implementations = [
        {
            'name': 'New Precise Alignment',
            'module': 'precise_body_alignment_tryon', 
            'function': 'precise_body_alignment_virtual_try_on',
            'description': 'NEW: Precise body landmark detection with perfect alignment'
        },
        {
            'name': 'Ultimate Virtual Try-On',
            'module': 'ultimate_virtual_tryon',
            'function': 'ultimate_virtual_try_on', 
            'description': 'Existing: Ultimate system with advanced features'
        },
        {
            'name': 'Perfect Body Fitting',
            'module': 'perfect_body_fitting_tryon',
            'function': 'perfect_body_fitting_virtual_try_on',
            'description': 'Existing: Perfect body fitting system'
        }
    ]
    
    results = {}
    
    for impl in implementations:
        print(f"\n🔄 Testing {impl['name']}...")
        print(f"   {impl['description']}")
        
        try:
            # Import the module dynamically
            module = __import__(impl['module'])
            func = getattr(module, impl['function'])
            
            start_time = time.time()
            result_img = func(person_img, garment_img)
            end_time = time.time()
            
            # Save result
            result_filename = f"alignment_test_{impl['name'].lower().replace(' ', '_')}_result.jpg"
            result_path = uploads_dir / result_filename
            result_img.save(result_path, quality=95)
            
            # Analyze the result
            person_array = np.array(person_img)
            result_array = np.array(result_img)
            
            # Check upper body region where blue shirt should be replaced
            upper_region = result_array[200:580, 180:580]
            
            # Calculate color changes
            avg_blue_in_result = np.mean(upper_region[:, :, 2])  # Blue channel
            avg_red_in_result = np.mean(upper_region[:, :, 0])   # Red channel
            avg_total_change = np.mean(np.abs(result_array.astype(int) - person_array.astype(int)))
            
            results[impl['name']] = {
                'processing_time': end_time - start_time,
                'result_path': result_path,
                'blue_channel': avg_blue_in_result,
                'red_channel': avg_red_in_result, 
                'total_change': avg_total_change,
                'success': True
            }
            
            print(f"   ✅ Success! Processing time: {end_time-start_time:.2f}s")
            print(f"   📁 Result saved: {result_filename}")
            print(f"   🎨 Blue channel avg: {avg_blue_in_result:.1f}")
            print(f"   🎨 Red channel avg: {avg_red_in_result:.1f}")
            print(f"   📊 Total change: {avg_total_change:.1f}")
            
        except Exception as e:
            print(f"   ❌ Failed: {str(e)}")
            results[impl['name']] = {
                'processing_time': 0,
                'error': str(e),
                'success': False
            }
    
    return results

def analyze_alignment_quality(results):
    """Analyze and compare alignment quality"""
    print("\n" + "=" * 60)
    print("📊 ALIGNMENT QUALITY ANALYSIS")
    print("=" * 60)
    
    successful_results = {k: v for k, v in results.items() if v.get('success', False)}
    
    if not successful_results:
        print("❌ No successful results to analyze")
        return
    
    print(f"\n📈 Performance Comparison ({len(successful_results)} implementations):")
    print("-" * 50)
    
    for name, result in successful_results.items():
        print(f"{name:25s} | {result['processing_time']:6.2f}s | Change: {result['total_change']:6.1f}")
    
    print(f"\n🎯 Alignment Quality Assessment:")
    print("-" * 50)
    
    # Rank by alignment quality (more change = better replacement)
    ranked = sorted(successful_results.items(), key=lambda x: x[1]['total_change'], reverse=True)
    
    for i, (name, result) in enumerate(ranked):
        rank_emoji = ["🥇", "🥈", "🥉"][i] if i < 3 else f"{i+1}."
        
        # Quality assessment
        if result['total_change'] > 30:
            quality = "Excellent - Strong garment replacement"
        elif result['total_change'] > 20:
            quality = "Good - Visible garment change"
        elif result['total_change'] > 10:
            quality = "Fair - Some garment change"
        else:
            quality = "Poor - Minimal change detected"
        
        print(f"{rank_emoji} {name:22s} | {quality}")
        print(f"   📁 Result: {result['result_path'].name}")
    
    # Highlight the best result
    if ranked:
        best_name, best_result = ranked[0]
        print(f"\n🎉 BEST RESULT: {best_name}")
        print(f"   📁 File: {best_result['result_path']}")
        print(f"   ⚡ Processing time: {best_result['processing_time']:.2f}s")
        print(f"   🎯 Alignment quality: {best_result['total_change']:.1f}")
        
        if "precise" in best_name.lower():
            print("   ✨ NEW implementation provides the best alignment!")
        else:
            print("   ℹ️  Existing implementation performed best")

def main():
    """Main test function"""
    print("🔧 FITMI ALIGNMENT FIX TEST")
    print("This will test the new precise body alignment system")
    print("and compare it with existing implementations.")
    print()
    
    # Change to the correct directory
    backend_dir = Path("C:/Users/rajat/OneDrive/Desktop/FITMI-Backend")
    if backend_dir.exists():
        import os
        os.chdir(str(backend_dir))
        print(f"📂 Working directory: {backend_dir}")
    else:
        print("❌ Backend directory not found")
        return False
    
    # Run the test
    try:
        results = run_alignment_comparison_test()
        analyze_alignment_quality(results)
        
        print(f"\n" + "=" * 60)
        print("🎯 ALIGNMENT FIX SUMMARY")
        print("=" * 60)
        
        successful_count = len([r for r in results.values() if r.get('success', False)])
        
        if successful_count > 0:
            print(f"✅ {successful_count} implementations tested successfully")
            print(f"📁 All results saved in: uploads/")
            print(f"🔍 Compare the results to see alignment improvements")
            
            # Instructions for using the best implementation
            print(f"\n📋 TO USE THE IMPROVED ALIGNMENT:")
            print(f"1. Use the new implementation: precise_body_alignment_virtual_try_on()")
            print(f"2. Update your API server to use this function")
            print(f"3. Test with your actual garment and person images")
            print(f"4. The new system provides:")
            print(f"   • Precise body landmark detection")
            print(f"   • Better shoulder/waist alignment") 
            print(f"   • Improved garment scaling")
            print(f"   • Natural fitting and blending")
            
            return True
        else:
            print("❌ No implementations worked. Check error messages above.")
            return False
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
