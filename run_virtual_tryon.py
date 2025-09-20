#!/usr/bin/env python3
"""
FITMI Virtual Try-On - Ready to Use
Load your own images and see the virtual try-on results!
"""

import sys
import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageEnhance
from pathlib import Path
import argparse

class FITMIVirtualTryOn:
    def __init__(self):
        print("🚀 FITMI Virtual Try-On System Ready!")
        print("💡 This implementation works without any external models")
    
    def get_upper_body_region(self, image):
        """Detect upper body region using image analysis"""
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Use color analysis to find the torso region
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Find the main subject (assuming they're in the center)
        # Look for regions with intermediate intensity (not background)
        mask = ((gray > 50) & (gray < 200)).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour (likely the person)
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w_cont, h_cont = cv2.boundingRect(largest_contour)
            
            # Focus on upper portion of the detected region
            upper_y = y + int(h_cont * 0.1)  # Skip head area
            upper_h = int(h_cont * 0.5)      # Take upper 50% of body
            
            # Add some margin
            margin_x = int(w_cont * 0.1)
            margin_y = int(upper_h * 0.1)
            
            bbox = [
                max(0, x - margin_x),
                max(0, upper_y - margin_y),
                min(w, x + w_cont + margin_x),
                min(h, upper_y + upper_h + margin_y)
            ]
        else:
            # Fallback: standard proportions
            bbox = [
                int(w * 0.25),
                int(h * 0.2),
                int(w * 0.75),
                int(h * 0.6)
            ]
        
        return bbox
    
    def remove_garment_background(self, garment_img):
        """Remove background from garment image"""
        garment_array = np.array(garment_img)
        
        # Convert to different color spaces for robust background detection
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Strategy 1: Remove white/light backgrounds
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))
        white_mask2 = cv2.inRange(lab, np.array([200, 0, 0]), np.array([255, 255, 255]))
        
        # Strategy 2: Remove uniform backgrounds (look for low variance regions)
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 20)
        
        # Combine background detection strategies
        bg_mask = cv2.bitwise_or(white_mask1, white_mask2)
        bg_mask = cv2.bitwise_or(bg_mask, uniform_mask)
        
        # Clean up the background mask
        kernel = np.ones((5, 5), np.uint8)
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Create final garment mask (invert background mask)
        garment_mask = 255 - bg_mask
        
        # Further cleanup of garment mask
        kernel = np.ones((3, 3), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        
        return Image.fromarray(garment_mask)
    
    def intelligent_garment_fitting(self, garment_img, garment_mask, target_bbox):
        """Intelligently fit garment to the target region"""
        garment_array = np.array(garment_img)
        mask_array = np.array(garment_mask) / 255.0
        
        # Extract garment pixels
        masked_garment = garment_array.copy()
        for c in range(3):
            masked_garment[:, :, c] = garment_array[:, :, c] * mask_array
        
        # Find the actual garment bounding box
        coords = cv2.findNonZero((mask_array * 255).astype(np.uint8))
        
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            
            # Extract the garment with some padding
            padding = 5
            gx = max(0, gx - padding)
            gy = max(0, gy - padding)
            gw = min(garment_array.shape[1] - gx, gw + 2*padding)
            gh = min(garment_array.shape[0] - gy, gh + 2*padding)
            
            extracted_garment = masked_garment[gy:gy+gh, gx:gx+gw]
        else:
            # If no clear garment found, use center region
            h, w = garment_array.shape[:2]
            extracted_garment = masked_garment[h//6:h*5//6, w//6:w*5//6]
        
        # Calculate target dimensions
        target_w = target_bbox[2] - target_bbox[0]
        target_h = target_bbox[3] - target_bbox[1]
        
        # Resize with high-quality interpolation
        fitted_garment = cv2.resize(
            extracted_garment,
            (target_w, target_h),
            interpolation=cv2.INTER_LANCZOS4
        )
        
        return Image.fromarray(fitted_garment)
    
    def advanced_blending(self, person_img, fitted_garment, target_bbox):
        """Advanced blending with realistic lighting and shadows"""
        person_array = np.array(person_img).copy().astype(np.float32)
        garment_array = np.array(fitted_garment).astype(np.float32)
        
        x1, y1, x2, y2 = target_bbox
        
        # Create sophisticated alpha mask
        garment_intensity = garment_array.sum(axis=2)
        alpha_mask = (garment_intensity > 50).astype(np.float32)
        
        # Create depth-based blending (simulate garment thickness)
        feather_size = min(x2-x1, y2-y1) // 25
        if feather_size > 0:
            # Gradient mask for natural edges
            distance_transform = cv2.distanceTransform(
                alpha_mask.astype(np.uint8), 
                cv2.DIST_L2, 
                5
            )
            alpha_mask = np.clip(distance_transform / feather_size, 0, 1)
        
        # Color adaptation: Match garment lighting to person
        person_region = person_array[y1:y2, x1:x2]
        person_brightness = np.mean(person_region)
        garment_brightness = np.mean(garment_array)
        
        if garment_brightness > 0:
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.7, 1.3)  # Limit adjustment
            garment_array *= brightness_ratio
        
        # Advanced blending with realistic shadows
        shadow_strength = 0.1
        shadow_mask = alpha_mask * shadow_strength
        
        # Apply blending
        for c in range(3):\
            # Add subtle shadow under garment
            person_array[y1:y2, x1:x2, c] *= (1 - shadow_mask)
            
            # Blend garment
            person_array[y1:y2, x1:x2, c] = (
                alpha_mask * garment_array[:, :, c] +
                (1 - alpha_mask) * person_array[y1:y2, x1:x2, c]
            )
        
        # Ensure values are in valid range
        person_array = np.clip(person_array, 0, 255)
        
        return Image.fromarray(person_array.astype(np.uint8))
    
    def enhance_realism(self, result_img):
        """Apply final enhancements for realistic appearance"""
        # Subtle noise reduction while preserving details
        result_img = result_img.filter(ImageFilter.MedianFilter(size=3))
        
        # Enhance sharpness slightly
        enhancer = ImageEnhance.Sharpness(result_img)
        result_img = enhancer.enhance(1.05)
        
        # Adjust contrast for better appearance
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.02)
        
        return result_img
    
    def virtual_try_on(self, person_img, garment_img):
        """Main virtual try-on function"""
        print(f"👤 Person image: {person_img.size}")
        print(f"👕 Garment image: {garment_img.size}")
        
        # Standardize sizes
        target_size = (768, 1024)  # VITON-HD standard
        person_img = person_img.resize(target_size, Image.LANCZOS)
        garment_img = garment_img.resize(target_size, Image.LANCZOS)
        
        print("🔄 Processing...")
        
        try:
            # Step 1: Analyze person image to find upper body
            print("  1️⃣ Analyzing person image...")
            upper_body_bbox = self.get_upper_body_region(person_img)
            
            # Step 2: Remove garment background
            print("  2️⃣ Processing garment...")
            garment_mask = self.remove_garment_background(garment_img)
            
            # Step 3: Fit garment to person's body
            print("  3️⃣ Fitting garment to body...")
            fitted_garment = self.intelligent_garment_fitting(garment_img, garment_mask, upper_body_bbox)
            
            # Step 4: Advanced blending
            print("  4️⃣ Blending with realistic lighting...")
            result_img = self.advanced_blending(person_img, fitted_garment, upper_body_bbox)
            
            # Step 5: Final enhancement
            print("  5️⃣ Enhancing realism...")
            result_img = self.enhance_realism(result_img)
            
            print("✅ Virtual try-on completed successfully!")
            return result_img
            
        except Exception as e:
            print(f"❌ Error during processing: {str(e)}")
            return person_img

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description="FITMI Virtual Try-On")
    parser.add_argument("--person", "-p", required=True, help="Path to person image")
    parser.add_argument("--garment", "-g", required=True, help="Path to garment image")
    parser.add_argument("--output", "-o", default="uploads/virtual_tryon_result.jpg", help="Output path")
    parser.add_argument("--debug", "-d", action="store_true", help="Save debug images")
    
    args = parser.parse_args()
    
    print("🎯 FITMI Virtual Try-On System")
    print("=" * 35)
    
    # Check if input files exist
    person_path = Path(args.person)
    garment_path = Path(args.garment)
    
    if not person_path.exists():
        print(f"❌ Person image not found: {person_path}")
        return
    
    if not garment_path.exists():
        print(f"❌ Garment image not found: {garment_path}")
        return
    
    try:
        # Load images
        print(f"📥 Loading person image: {person_path}")
        person_img = Image.open(person_path).convert('RGB')
        
        print(f"📥 Loading garment image: {garment_path}")
        garment_img = Image.open(garment_path).convert('RGB')
        
        # Initialize system
        tryon = FITMIVirtualTryOn()
        
        # Perform virtual try-on
        result_img = tryon.virtual_try_on(person_img, garment_img)
        
        # Save result
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_img.save(output_path, quality=95)
        
        print(f"💾 Result saved to: {output_path}")
        
        # Save debug images if requested
        if args.debug:
            debug_dir = output_path.parent / "debug"
            debug_dir.mkdir(exist_ok=True)
            
            # Save intermediate results
            garment_mask = tryon.remove_garment_background(garment_img)
            garment_mask.save(debug_dir / "garment_mask.png")
            
            upper_body_bbox = tryon.get_upper_body_region(person_img)
            
            # Create visualization of detected region
            debug_person = person_img.copy()
            debug_draw = ImageDraw.Draw(debug_person)
            debug_draw.rectangle(upper_body_bbox, outline="red", width=3)
            debug_person.save(debug_dir / "detected_region.jpg")
            
            print(f"🔍 Debug images saved to: {debug_dir}")
        
        print("🎉 Virtual try-on completed successfully!")
        print(f"📂 Open {output_path} to see your result!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

def interactive_mode():
    """Interactive mode for easy testing"""
    print("🎯 FITMI Virtual Try-On - Interactive Mode")
    print("=" * 45)
    
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # List available images
    print("📁 Available images in uploads/:")
    image_files = list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png"))
    
    if not image_files:
        print("   No images found. Please add person and garment images to uploads/")
        return
    
    for i, img_file in enumerate(image_files):
        print(f"   {i+1}. {img_file.name}")
    
    try:
        # Get user selection
        person_idx = int(input("\nSelect person image number: ")) - 1
        garment_idx = int(input("Select garment image number: ")) - 1
        
        person_path = image_files[person_idx]
        garment_path = image_files[garment_idx]
        
        print(f"\n👤 Using person: {person_path.name}")
        print(f"👕 Using garment: {garment_path.name}")
        
        # Load and process
        person_img = Image.open(person_path).convert('RGB')
        garment_img = Image.open(garment_path).convert('RGB')
        
        tryon = FITMIVirtualTryOn()
        result_img = tryon.virtual_try_on(person_img, garment_img)
        
        # Save result
        result_path = uploads_dir / f"result_{person_path.stem}_{garment_path.stem}.jpg"
        result_img.save(result_path, quality=95)
        
        print(f"💾 Result saved to: {result_path}")
        print("🎉 Try-on completed!")
        
    except (ValueError, IndexError):
        print("❌ Invalid selection. Please enter valid numbers.")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments provided, run interactive mode
        interactive_mode()
    else:
        # Command line arguments provided
        main()
