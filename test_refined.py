#!/usr/bin/env python3
"""
Test Script for Refined Virtual Try-On System
"""

import numpy as np
from PIL import Image, ImageDraw
from refined_tryon import refined_virtual_try_on
import time

def create_realistic_person():
    """Create a more realistic test person image"""
    img = Image.new('RGB', (768, 1024), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw person silhouette with better proportions
    # Head (circle with face color)
    head_center = (384, 140)
    head_radius = 65
    draw.ellipse([head_center[0]-head_radius, head_center[1]-head_radius, 
                 head_center[0]+head_radius, head_center[1]+head_radius], 
                 fill='#FFDBAC', outline='#8B4513', width=2)
    
    # Neck
    draw.rectangle([364, 205, 404, 240], fill='#FFDBAC', outline='#8B4513')
    
    # Upper body (gray shirt)
    upper_left = (290, 240)
    upper_right = (478, 600)
    draw.rectangle([upper_left[0], upper_left[1], upper_right[0], upper_right[1]], 
                   fill='#808080', outline='#404040', width=2)
    
    # Arms
    draw.rectangle([220, 270, 290, 480], fill='#808080', outline='#404040', width=2)
    draw.rectangle([478, 270, 548, 480], fill='#808080', outline='#404040', width=2)
    
    # Hands
    draw.ellipse([200, 470, 240, 510], fill='#FFDBAC', outline='#8B4513', width=2)
    draw.ellipse([528, 470, 568, 510], fill='#FFDBAC', outline='#8B4513', width=2)
    
    # Lower body (dark pants)
    draw.rectangle([300, 600, 468, 900], fill='#2F2F2F', outline='#1F1F1F', width=2)
    
    # Legs
    draw.rectangle([300, 900, 365, 1000], fill='#2F2F2F', outline='#1F1F1F', width=2)
    draw.rectangle([403, 900, 468, 1000], fill='#2F2F2F', outline='#1F1F1F', width=2)
    
    # Add some shirt details
    draw.line([(290, 300), (478, 300)], fill='#606060', width=2)
    draw.line([(290, 350), (478, 350)], fill='#606060', width=2)
    
    return img

def create_realistic_garment():
    """Create a realistic garment image"""
    img = Image.new('RGB', (768, 1024), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw a red polo shirt
    shirt_left = 260
    shirt_right = 508
    shirt_top = 240
    shirt_bottom = 600
    
    # Main shirt body (red)
    draw.rectangle([shirt_left, shirt_top, shirt_right, shirt_bottom], 
                   fill='#DC143C', outline='#B22222', width=2)
    
    # Sleeves
    draw.rectangle([190, 270, 260, 480], fill='#DC143C', outline='#B22222', width=2)
    draw.rectangle([508, 270, 578, 480], fill='#DC143C', outline='#B22222', width=2)
    
    # Collar (darker red)
    collar_points = [(330, 240), (438, 240), (448, 280), (420, 300), 
                    (384, 310), (348, 300), (320, 280)]
    draw.polygon(collar_points, fill='#B22222', outline='#8B0000', width=2)
    
    # Add subtle texture lines
    for y in range(shirt_top + 10, shirt_bottom - 10, 25):
        draw.line([(shirt_left + 10, y), (shirt_right - 10, y)], 
                 fill='#C41E3A', width=1)
    
    # Add side seams
    draw.line([(shirt_left, shirt_top), (shirt_left, shirt_bottom)], 
             fill='#8B0000', width=3)
    draw.line([(shirt_right, shirt_top), (shirt_right, shirt_bottom)], 
             fill='#8B0000', width=3)
    
    return img

def test_refined_system():
    """Test the refined virtual try-on system"""
    print("🔬 Testing Refined Virtual Try-On System...")
    print("=" * 55)
    
    # Create test images
    print("1. Creating realistic test person image (gray shirt)...")
    person_img = create_realistic_person()
    person_img.save("uploads/test_person_realistic.jpg", quality=95)
    
    print("2. Creating realistic test garment image (red polo shirt)...")
    garment_img = create_realistic_garment()
    garment_img.save("uploads/test_garment_realistic.jpg", quality=95)
    
    # Test the refined system
    print("3. Running refined virtual try-on...")
    start_time = time.time()
    
    result_img = refined_virtual_try_on(person_img, garment_img)
    
    processing_time = time.time() - start_time
    print(f"4. Processing completed in {processing_time:.2f} seconds")
    
    # Save result
    result_img.save("uploads/test_result_refined.jpg", quality=95)
    print("5. Result saved as: uploads/test_result_refined.jpg")
    
    # Calculate pixel differences in shirt region
    person_array = np.array(person_img)
    result_array = np.array(result_img)
    
    # Focus on shirt region (more precise)
    shirt_region_person = person_array[240:600, 260:508]
    shirt_region_result = result_array[240:600, 260:508]
    
    diff = np.abs(shirt_region_result.astype(int) - shirt_region_person.astype(int))
    avg_diff = np.mean(diff)
    max_diff = np.max(diff)
    changed_pixels = np.sum(diff > 15)  # Higher threshold for significant change
    
    print("\n📊 Quality Analysis:")
    print(f"   Average pixel difference: {avg_diff:.1f}")
    print(f"   Maximum pixel difference: {max_diff:.1f}")
    print(f"   Significantly changed pixels: {changed_pixels:,}")
    print(f"   Total shirt pixels: {shirt_region_person.size:,}")
    print(f"   Change coverage: {(changed_pixels/shirt_region_person.size)*100:.1f}%")
    
    # Check for artifacts (look for extreme values or discontinuities)
    result_gray = np.mean(result_array, axis=2)
    edges = np.gradient(result_gray)
    edge_magnitude = np.sqrt(edges[0]**2 + edges[1]**2)
    extreme_edges = np.sum(edge_magnitude > 50)
    
    print(f"   Edge artifacts detected: {extreme_edges}")
    
    # Overall assessment
    if avg_diff > 30 and changed_pixels > shirt_region_person.size * 0.3:
        if extreme_edges < 1000:
            print("\n🎉 EXCELLENT: High quality with significant visible changes!")
        else:
            print("\n⚠️ GOOD: Visible changes but some artifacts detected")
    elif avg_diff > 15:
        print("\n✅ GOOD: Moderate visible changes with good quality")
    else:
        print("\n❌ NEEDS IMPROVEMENT: Changes are too subtle")
    
    print("\n🎯 Expected improvements over ultra-simple:")
    print("   - Gray shirt should change to red polo shirt")
    print("   - Smooth transitions without pixelation")
    print("   - Natural lighting and color matching")
    print("   - Preserved image quality and details")
    
    return result_img

def compare_with_ultra_simple():
    """Compare refined system with ultra-simple system"""
    print("\n🔄 Running comparison with ultra-simple system...")
    
    try:
        from simple_working_tryon import ultra_simple_virtual_try_on
        
        person_img = Image.open("uploads/test_person_realistic.jpg")
        garment_img = Image.open("uploads/test_garment_realistic.jpg")
        
        # Run ultra-simple
        ultra_result = ultra_simple_virtual_try_on(person_img, garment_img)
        ultra_result.save("uploads/test_result_ultra_comparison.jpg", quality=95)
        
        print("✅ Ultra-simple comparison result saved")
        print("\n📋 Compare the files:")
        print("   - test_result_refined.jpg (NEW - High Quality)")
        print("   - test_result_ultra_comparison.jpg (OLD - May have artifacts)")
        
    except ImportError:
        print("❌ Ultra-simple system not available for comparison")

if __name__ == "__main__":
    try:
        result = test_refined_system()
        compare_with_ultra_simple()
        
        print("\n🎊 Test completed successfully!")
        print("\nFiles generated:")
        print("  📷 test_person_realistic.jpg - Realistic person with gray shirt")
        print("  👔 test_garment_realistic.jpg - Red polo shirt garment")
        print("  🎯 test_result_refined.jpg - REFINED RESULT (High Quality)")
        print("  🔧 test_result_ultra_comparison.jpg - Ultra-simple comparison")
        
        print("\n💡 The refined system should show:")
        print("  ✨ Clean, artifact-free garment replacement")
        print("  🌈 Natural color and lighting transitions")
        print("  📐 Proper garment fitting and proportions")
        print("  🔍 High image quality preservation")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
