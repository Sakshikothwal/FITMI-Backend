#!/usr/bin/env python3
"""
Test Direct Virtual Try-On System
This test verifies that garments are actually being replaced visibly
"""

from PIL import Image, ImageDraw
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_realistic_person_image():
    """Create a realistic person image with obvious clothing"""
    logger.info("Creating realistic person with BLUE shirt...")
    
    img = Image.new('RGB', (768, 1024), 'white')
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Head
    head_x, head_y = w//2, h//6
    head_radius = 60
    draw.ellipse([
        head_x - head_radius, head_y - head_radius,
        head_x + head_radius, head_y + head_radius
    ], fill=(220, 180, 140))  # Skin color
    
    # Neck
    neck_y = head_y + head_radius
    draw.rectangle([head_x - 25, neck_y, head_x + 25, neck_y + 40], fill=(220, 180, 140))
    
    # BLUE SHIRT - very obvious
    shirt_top = neck_y + 40
    shirt_bottom = int(h * 0.7)
    shirt_left = int(w * 0.25)
    shirt_right = int(w * 0.75)
    
    # Make it clearly BLUE
    draw.rectangle([shirt_left, shirt_top, shirt_right, shirt_bottom], fill=(0, 100, 255))  # Bright blue
    
    # Add arms in skin color
    arm_top = shirt_top + 20
    arm_bottom = shirt_bottom - 50
    arm_width = 40
    
    # Left arm
    draw.rectangle([shirt_left - arm_width, arm_top, shirt_left, arm_bottom], fill=(220, 180, 140))
    # Right arm
    draw.rectangle([shirt_right, arm_top, shirt_right + arm_width, arm_bottom], fill=(220, 180, 140))
    
    # Pants (dark)
    pants_top = shirt_bottom - 20
    pants_bottom = int(h * 0.95)
    pants_left = int(w * 0.3)
    pants_right = int(w * 0.7)
    
    draw.rectangle([pants_left, pants_top, pants_right, pants_bottom], fill=(50, 50, 50))  # Dark pants
    
    # Face features
    eye_y = head_y - 15
    draw.ellipse([head_x - 25, eye_y - 5, head_x - 15, eye_y + 5], fill=(0, 0, 0))  # Left eye
    draw.ellipse([head_x + 15, eye_y - 5, head_x + 25, eye_y + 5], fill=(0, 0, 0))  # Right eye
    
    # Mouth
    mouth_y = head_y + 20
    draw.arc([head_x - 15, mouth_y - 8, head_x + 15, mouth_y + 8], 0, 180, fill=(0, 0, 0))
    
    logger.info("Created person with OBVIOUS BLUE shirt")
    return img

def create_obvious_red_garment():
    """Create a very obvious RED garment that should completely replace the blue shirt"""
    logger.info("Creating OBVIOUS RED garment...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))  # White background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Create a very obvious RED t-shirt
    shirt_top = int(h * 0.2)
    shirt_bottom = int(h * 0.7)
    shirt_left = int(w * 0.2)
    shirt_right = int(w * 0.8)
    
    # Main shirt body - BRIGHT RED
    draw.rectangle([shirt_left, shirt_top, shirt_right, shirt_bottom], fill=(255, 50, 50))  # Bright red
    
    # Sleeves
    sleeve_top = shirt_top + 30
    sleeve_bottom = shirt_top + 120
    sleeve_width = 80
    
    # Left sleeve
    draw.rectangle([shirt_left - sleeve_width, sleeve_top, shirt_left, sleeve_bottom], fill=(255, 50, 50))
    # Right sleeve
    draw.rectangle([shirt_right, sleeve_top, shirt_right + sleeve_width, sleeve_bottom], fill=(255, 50, 50))
    
    # Add some pattern to make it more obvious
    pattern_y = shirt_top + 100
    draw.ellipse([w//2 - 40, pattern_y - 20, w//2 + 40, pattern_y + 20], fill=(255, 255, 255))  # White circle
    
    # Add text to make it VERY obvious
    try:
        draw.text((w//2 - 30, pattern_y - 10), "NEW!", fill=(255, 255, 255))
    except:
        pass  # If font not available, skip text
    
    logger.info("Created OBVIOUS RED garment")
    return img

def test_direct_replacement():
    """Test that the direct system actually replaces the garment"""
    logger.info("Testing DIRECT garment replacement...")
    
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create test images
    person_img = create_realistic_person_image()
    garment_img = create_obvious_red_garment()
    
    # Save originals
    person_img.save(uploads_dir / "test_person_blue_shirt.jpg", quality=95)
    garment_img.save(uploads_dir / "test_red_garment.jpg", quality=95)
    
    logger.info("Original person has BLUE shirt, garment is RED")
    
    # Test working try-on
    try:
        from working_tryon import working_virtual_try_on
        
        logger.info("Running WORKING virtual try-on...")
        result = working_virtual_try_on(person_img, garment_img)
        
        # Save result
        result.save(uploads_dir / "result_direct_replacement.jpg", quality=95)
        
        # Analyze result to see if garment changed
        person_array = np.array(person_img)
        result_array = np.array(result)
        
        # Check the shirt region for color changes
        shirt_region_y = slice(200, 600)  # Approximate shirt region
        shirt_region_x = slice(200, 568)
        
        person_shirt = person_array[shirt_region_y, shirt_region_x]
        result_shirt = result_array[shirt_region_y, shirt_region_x]
        
        # Calculate difference
        diff = np.mean(np.abs(person_shirt.astype(float) - result_shirt.astype(float)))
        
        logger.info(f"Average pixel difference in shirt region: {diff}")
        
        # Check if there's significant change
        if diff > 50:  # Significant change
            logger.info("✅ SUCCESS: Garment was REPLACED! Significant visual change detected.")
            
            # Check if it's more red now
            person_red = np.mean(person_shirt[:, :, 0])  # Red channel
            result_red = np.mean(result_shirt[:, :, 0])
            
            if result_red > person_red + 30:
                logger.info("✅ SUCCESS: Shirt changed from BLUE to RED!")
                return True
            else:
                logger.warning(f"⚠️ Change detected but not red enough. Person red: {person_red}, Result red: {result_red}")
        else:
            logger.error(f"❌ FAILED: No significant change detected. Difference: {diff}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run the direct replacement test"""
    print("🧪 Testing DIRECT Virtual Try-On - Garment Replacement")
    print("=" * 60)
    
    success = test_direct_replacement()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 SUCCESS! The direct try-on system is WORKING!")
        print("✅ Garment was successfully replaced")
        print("📁 Check uploads/result_direct_replacement.jpg to see the result")
        print("🔍 Compare with uploads/test_person_blue_shirt.jpg (original)")
        
        print("\n🚀 Now test the API:")
        print("1. Kill any running server (Ctrl+C)")
        print("2. Run: python api_server.py")
        print("3. Upload your own images to test!")
        
    else:
        print("❌ The system is not replacing garments properly")
        print("🔧 The garment should change from BLUE to RED")
        print("📁 Check uploads/ folder for debug images")
        
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
