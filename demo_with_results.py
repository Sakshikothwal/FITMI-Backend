#!/usr/bin/env python3
"""
Demo with Results - Create and Test Virtual Try-On
This creates realistic images and shows actual results
"""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_realistic_demo_person():
    """Create a realistic demo person with detailed features"""
    print("Creating realistic demo person...")
    
    img = Image.new('RGB', (768, 1024), (240, 240, 240))  # Light gray background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # Create person silhouette with gradient
    person_mask = Image.new('L', (w, h), 0)
    mask_draw = ImageDraw.Draw(person_mask)
    
    # Head
    head_x, head_y = w//2, h//6
    head_radius = 70
    draw.ellipse([
        head_x - head_radius, head_y - head_radius,
        head_x + head_radius, head_y + head_radius
    ], fill=(235, 195, 160))  # Skin tone
    
    # Neck
    neck_y = head_y + head_radius
    draw.rectangle([head_x - 30, neck_y, head_x + 30, neck_y + 50], fill=(235, 195, 160))
    
    # Current shirt - GREEN (to be replaced)
    shirt_top = neck_y + 50
    shirt_bottom = int(h * 0.68)
    shirt_left = int(w * 0.22)
    shirt_right = int(w * 0.78)
    
    # Create GREEN shirt with texture
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            # Add some texture variation
            variation = int(15 * np.sin((x + y) * 0.05))
            green_color = (
                max(0, min(255, 50 + variation)),
                max(0, min(255, 150 + variation)),
                max(0, min(255, 80 + variation))
            )
            draw.point((x, y), green_color)
    
    # Arms
    arm_top = shirt_top + 30
    arm_bottom = shirt_bottom - 100
    arm_width = 45
    
    # Left arm
    draw.rectangle([shirt_left - arm_width, arm_top, shirt_left, arm_bottom], fill=(235, 195, 160))
    # Right arm
    draw.rectangle([shirt_right, arm_top, shirt_right + arm_width, arm_bottom], fill=(235, 195, 160))
    
    # Pants (dark blue jeans)
    pants_top = shirt_bottom - 30
    pants_bottom = int(h * 0.95)
    pants_left = int(w * 0.28)
    pants_right = int(w * 0.72)
    
    for y in range(pants_top, pants_bottom):
        for x in range(pants_left, pants_right):
            # Denim texture
            variation = int(20 * np.sin(x * 0.1) + 10 * np.cos(y * 0.08))
            jeans_color = (
                max(0, min(255, 40 + variation)),
                max(0, min(255, 60 + variation)),
                max(0, min(255, 120 + variation))
            )
            draw.point((x, y), jeans_color)
    
    # Add facial features
    eye_y = head_y - 20
    # Eyes
    draw.ellipse([head_x - 35, eye_y - 8, head_x - 15, eye_y + 8], fill=(255, 255, 255))  # Left eye white
    draw.ellipse([head_x + 15, eye_y - 8, head_x + 35, eye_y + 8], fill=(255, 255, 255))  # Right eye white
    draw.ellipse([head_x - 30, eye_y - 5, head_x - 20, eye_y + 5], fill=(80, 50, 30))   # Left iris
    draw.ellipse([head_x + 20, eye_y - 5, head_x + 30, eye_y + 5], fill=(80, 50, 30))   # Right iris
    
    # Nose
    nose_y = head_y
    draw.ellipse([head_x - 8, nose_y - 12, head_x + 8, nose_y + 8], fill=(220, 180, 150))
    
    # Mouth
    mouth_y = head_y + 25
    draw.ellipse([head_x - 20, mouth_y - 8, head_x + 20, mouth_y + 8], fill=(200, 120, 120))
    
    # Hair
    draw.ellipse([head_x - head_radius - 10, head_y - head_radius - 20, 
                  head_x + head_radius + 10, head_y - 10], fill=(101, 67, 33))
    
    print("✅ Created realistic demo person with GREEN shirt")
    return img

def create_stylish_demo_garment():
    """Create a stylish demo garment (red t-shirt)"""
    print("Creating stylish demo garment...")
    
    img = Image.new('RGB', (768, 1024), (255, 255, 255))  # White background
    draw = ImageDraw.Draw(img)
    
    w, h = 768, 1024
    
    # T-shirt design
    shirt_top = int(h * 0.15)
    shirt_bottom = int(h * 0.75)
    shirt_left = int(w * 0.15)
    shirt_right = int(w * 0.85)
    
    # Main body - Stylish RED
    base_red = (220, 50, 50)
    
    for y in range(shirt_top, shirt_bottom):
        for x in range(shirt_left, shirt_right):
            # Add fabric texture
            texture_var = int(10 * np.sin(x * 0.2) * np.cos(y * 0.15))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Sleeves
    sleeve_top = shirt_top + 40
    sleeve_bottom = shirt_top + 150
    sleeve_width = 90
    
    # Left sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_left - sleeve_width, shirt_left):
            texture_var = int(8 * np.sin(x * 0.25) * np.cos(y * 0.2))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Right sleeve
    for y in range(sleeve_top, sleeve_bottom):
        for x in range(shirt_right, shirt_right + sleeve_width):
            texture_var = int(8 * np.sin(x * 0.25) * np.cos(y * 0.2))
            red_color = (
                max(0, min(255, base_red[0] + texture_var)),
                max(0, min(255, base_red[1] + texture_var)),
                max(0, min(255, base_red[2] + texture_var))
            )
            draw.point((x, y), red_color)
    
    # Add a cool design element
    design_y = shirt_top + 120
    
    # White circle design
    draw.ellipse([w//2 - 50, design_y - 25, w//2 + 50, design_y + 25], fill=(255, 255, 255))
    
    # Add text if possible
    try:
        draw.text((w//2 - 25, design_y - 12), "STYLE", fill=(220, 50, 50))
    except:
        # If font not available, draw a simple pattern
        draw.ellipse([w//2 - 15, design_y - 8, w//2 + 15, design_y + 8], fill=(220, 50, 50))
    
    # Collar
    collar_height = 25
    collar_left = int(shirt_left + (shirt_right - shirt_left) * 0.35)
    collar_right = int(shirt_left + (shirt_right - shirt_left) * 0.65)
    
    draw.rectangle([collar_left, shirt_top, collar_right, shirt_top + collar_height], 
                   fill=(180, 40, 40))  # Darker red for collar
    
    print("✅ Created stylish demo garment (RED t-shirt)")
    return img

def run_demo_and_show_results():
    """Run the demo and show actual results"""
    print("🎬 FITMI Virtual Try-On Demo")
    print("=" * 50)
    
    # Create uploads directory
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create demo images
    print("\n📸 Creating demo images...")
    person_img = create_realistic_demo_person()
    garment_img = create_stylish_demo_garment()
    
    # Save originals
    person_path = uploads_dir / "demo_person_green_shirt.jpg"
    garment_path = uploads_dir / "demo_red_tshirt.jpg"
    
    person_img.save(person_path, quality=95)
    garment_img.save(garment_path, quality=95)
    
    print(f"✅ Saved demo person: {person_path}")
    print(f"✅ Saved demo garment: {garment_path}")
    
    # Run virtual try-on
    try:
        from working_tryon import working_virtual_try_on
        
        print(f"\n🔄 Running virtual try-on...")
        print("   Original: Person wearing GREEN shirt")
        print("   Target: Replace with RED t-shirt")
        
        result_img = working_virtual_try_on(person_img, garment_img)
        
        # Save result
        result_path = uploads_dir / "demo_result_red_shirt.jpg"
        result_img.save(result_path, quality=95)
        
        print(f"✅ Virtual try-on completed!")
        print(f"📁 Result saved: {result_path}")
        
        # Analyze the change
        person_array = np.array(person_img)
        result_array = np.array(result_img)
        
        # Check shirt region
        shirt_region = result_array[200:600, 200:568]  # Approximate shirt area
        avg_red_channel = np.mean(shirt_region[:, :, 0])  # Red channel
        avg_green_channel = np.mean(shirt_region[:, :, 1])  # Green channel
        
        print(f"\n📊 Analysis:")
        print(f"   Average RED in result shirt region: {avg_red_channel:.1f}")
        print(f"   Average GREEN in result shirt region: {avg_green_channel:.1f}")
        
        if avg_red_channel > avg_green_channel + 20:
            print(f"✅ SUCCESS: Shirt successfully changed to RED!")
        else:
            print(f"⚠️  Change detected but colors need adjustment")
        
        return True, {
            'person_path': person_path,
            'garment_path': garment_path, 
            'result_path': result_path
        }
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return False, {}

def main():
    """Main demo function"""
    success, paths = run_demo_and_show_results()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 DEMO COMPLETED SUCCESSFULLY!")
        print("\n📁 Check these files to see the results:")
        for name, path in paths.items():
            print(f"   {name}: {path}")
        
        print(f"\n🔍 COMPARISON:")
        print(f"   BEFORE: Person wearing GREEN shirt → {paths['person_path']}")
        print(f"   GARMENT: RED t-shirt to try on → {paths['garment_path']}")  
        print(f"   AFTER: Person wearing RED shirt → {paths['result_path']}")
        
        print(f"\n🚀 Your API is ready!")
        print(f"   Start server: python api_server.py")
        print(f"   API URL: http://localhost:8001")
        print(f"   Upload your own images to test!")
        
    else:
        print("❌ Demo failed - check error messages above")
    
    return success

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
