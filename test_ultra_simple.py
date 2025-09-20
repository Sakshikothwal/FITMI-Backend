#!/usr/bin/env python3
"""
Quick Test for Ultra-Simple Virtual Try-On System
"""

import numpy as np
from PIL import Image, ImageDraw
from simple_working_tryon import ultra_simple_virtual_try_on
import time

def create_test_person():
    """Create a simple test person image with a blue shirt"""
    img = Image.new('RGB', (768, 1024), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw person silhouette
    # Head (circle)
    head_center = (384, 150)
    head_radius = 80
    draw.ellipse([head_center[0]-head_radius, head_center[1]-head_radius, 
                 head_center[0]+head_radius, head_center[1]+head_radius], 
                 fill='peachpuff', outline='black')
    
    # Upper body (blue shirt)
    upper_left = (280, 230)
    upper_right = (488, 650)
    draw.rectangle([upper_left[0], upper_left[1], upper_right[0], upper_right[1]], 
                   fill='blue', outline='darkblue')
    
    # Arms
    draw.rectangle([200, 250, 280, 500], fill='blue', outline='darkblue')
    draw.rectangle([488, 250, 568, 500], fill='blue', outline='darkblue')
    
    # Lower body (pants)
    draw.rectangle([280, 650, 488, 950], fill='navy', outline='black')
    
    return img

def create_test_garment():
    """Create a simple test garment image with a red shirt"""
    img = Image.new('RGB', (768, 1024), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw red t-shirt
    shirt_left = 280
    shirt_right = 488
    shirt_top = 230
    shirt_bottom = 650
    
    # Main shirt body
    draw.rectangle([shirt_left, shirt_top, shirt_right, shirt_bottom], 
                   fill='red', outline='darkred')
    
    # Sleeves
    draw.rectangle([200, 250, 280, 500], fill='red', outline='darkred')
    draw.rectangle([488, 250, 568, 500], fill='red', outline='darkred')
    
    # Add some texture/pattern
    for y in range(shirt_top, shirt_bottom, 20):
        draw.line([(shirt_left, y), (shirt_right, y)], fill='darkred', width=1)
    
    return img

def test_ultra_simple_system():
    """Test the ultra-simple virtual try-on system"""
    print("🧪 Testing Ultra-Simple Virtual Try-On System...")
    print("-" * 50)
    
    # Create test images
    print("1. Creating test person image (blue shirt)...")
    person_img = create_test_person()
    person_img.save("uploads/test_person_blue.jpg", quality=95)
    
    print("2. Creating test garment image (red shirt)...")
    garment_img = create_test_garment()
    garment_img.save("uploads/test_garment_red.jpg", quality=95)
    
    # Test the ultra-simple system
    print("3. Running ultra-simple virtual try-on...")
    start_time = time.time()
    
    result_img = ultra_simple_virtual_try_on(person_img, garment_img)
    
    processing_time = time.time() - start_time
    print(f"4. Processing completed in {processing_time:.2f} seconds")
    
    # Save result
    result_img.save("uploads/test_result_ultra_simple.jpg", quality=95)
    print("5. Result saved as: uploads/test_result_ultra_simple.jpg")
    
    # Calculate pixel differences
    person_array = np.array(person_img)
    result_array = np.array(result_img)
    
    # Focus on upper body region
    upper_region_person = person_array[200:650, 280:488]
    upper_region_result = result_array[200:650, 280:488]
    
    diff = np.abs(upper_region_result.astype(int) - upper_region_person.astype(int))
    avg_diff = np.mean(diff)
    max_diff = np.max(diff)
    changed_pixels = np.sum(diff > 10)
    
    print("\n📊 Change Analysis:")
    print(f"   Average pixel difference: {avg_diff:.1f}")
    print(f"   Maximum pixel difference: {max_diff:.1f}")
    print(f"   Changed pixels (>10 diff): {changed_pixels:,}")
    print(f"   Total pixels analyzed: {upper_region_person.size:,}")
    print(f"   Change percentage: {(changed_pixels/upper_region_person.size)*100:.1f}%")
    
    if avg_diff > 20:
        print("\n✅ SUCCESS: Significant visible changes detected!")
    elif avg_diff > 10:
        print("\n⚠️  MODERATE: Some changes detected, but may be subtle")
    else:
        print("\n❌ ISSUE: Changes are too subtle or not detected")
    
    print("\n🎯 Expected behavior:")
    print("   - Blue shirt should change to red")
    print("   - Upper body region should show significant color change")
    print("   - Changes should be clearly visible")
    
    return result_img

if __name__ == "__main__":
    try:
        result = test_ultra_simple_system()
        print("\n✅ Test completed successfully!")
        print("Check the uploads/ folder for:")
        print("  - test_person_blue.jpg (original person)")
        print("  - test_garment_red.jpg (red shirt garment)")
        print("  - test_result_ultra_simple.jpg (final result)")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
