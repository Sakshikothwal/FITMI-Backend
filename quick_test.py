#!/usr/bin/env python3
"""
Quick Virtual Try-On Test
A standalone script to test virtual try-on functionality
"""

import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
from pathlib import Path
import mediapipe as mp

class QuickVirtualTryOn:
    def __init__(self):
        print("🚀 Initializing Quick Virtual Try-On...")
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,  # Use lighter model for speed
            enable_segmentation=True,
            min_detection_confidence=0.5
        )
        
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.selfie_segmentation = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=0)
        
        print("✅ Initialization complete!")
    
    def get_human_mask(self, image):
        """Extract human segmentation mask"""
        print("  📊 Creating human segmentation...")
        
        rgb_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        results = self.selfie_segmentation.process(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
        
        # Create binary mask
        mask = (results.segmentation_mask > 0.5).astype(np.uint8) * 255
        return Image.fromarray(mask)
    
    def get_pose_keypoints(self, image):
        """Extract pose keypoints"""
        print("  🤸 Extracting pose keypoints...")
        
        rgb_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        results = self.pose.process(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB))
        
        keypoints = []
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                keypoints.append([landmark.x, landmark.y, landmark.visibility])
        
        return np.array(keypoints)
    
    def get_upper_body_bbox(self, image, keypoints):
        """Get upper body bounding box"""
        print("  📐 Calculating upper body region...")
        
        h, w = image.height, image.width
        
        if len(keypoints) > 23:  # Ensure we have enough keypoints
            try:
                # Use shoulder and hip keypoints
                left_shoulder = keypoints[11]
                right_shoulder = keypoints[12]
                left_hip = keypoints[23]
                right_hip = keypoints[24]
                
                # Calculate bounding box
                shoulder_y = min(left_shoulder[1], right_shoulder[1]) * h
                hip_y = max(left_hip[1], right_hip[1]) * h
                left_x = min(left_shoulder[0], left_hip[0]) * w
                right_x = max(right_shoulder[0], right_hip[0]) * w
                
                # Add margins
                margin_x = (right_x - left_x) * 0.15
                margin_y = (hip_y - shoulder_y) * 0.1
                
                bbox = [
                    max(0, int(left_x - margin_x)),
                    max(0, int(shoulder_y - margin_y)),
                    min(w, int(right_x + margin_x)),
                    min(h, int(hip_y + margin_y))
                ]
                
                print(f"     Upper body bbox: {bbox}")
                return bbox
                
            except Exception as e:
                print(f"     Keypoint extraction failed: {e}")
        
        # Fallback bbox
        bbox = [int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.7)]
        print(f"     Using fallback bbox: {bbox}")
        return bbox
    
    def create_garment_mask(self, garment_img):
        """Create mask for garment"""
        print("  🎽 Creating garment mask...")
        
        garment_array = np.array(garment_img)
        
        # Convert to HSV for better background detection
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        
        # Multiple background removal strategies
        masks = []
        
        # 1. White background removal
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 50, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        masks.append(white_mask)
        
        # 2. Light gray background removal
        lower_gray = np.array([0, 0, 150])
        upper_gray = np.array([180, 30, 200])
        gray_mask = cv2.inRange(hsv, lower_gray, upper_gray)
        masks.append(gray_mask)
        
        # Combine masks
        combined_bg_mask = masks[0]
        for mask in masks[1:]:\
            combined_bg_mask = cv2.bitwise_or(combined_bg_mask, mask)
        
        # Invert to get garment mask
        garment_mask = 255 - combined_bg_mask
        
        # Clean up with morphological operations
        kernel = np.ones((5, 5), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        garment_mask = cv2.medianBlur(garment_mask, 5)
        
        return Image.fromarray(garment_mask)
    
    def fit_garment_to_body(self, garment_img, garment_mask, upper_body_bbox):
        """Fit garment to the person's body region"""
        print("  👕 Fitting garment to body...")
        
        # Extract garment using mask
        garment_array = np.array(garment_img)
        mask_array = np.array(garment_mask) / 255.0
        
        # Apply mask
        masked_garment = garment_array.copy()
        for c in range(3):
            masked_garment[:, :, c] = garment_array[:, :, c] * mask_array
        
        # Find actual garment bounding box
        coords = cv2.findNonZero((mask_array * 255).astype(np.uint8))
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            cropped_garment = masked_garment[gy:gy+gh, gx:gx+gw]
        else:
            cropped_garment = masked_garment
        
        # Calculate target size from person's upper body
        target_w = upper_body_bbox[2] - upper_body_bbox[0]
        target_h = upper_body_bbox[3] - upper_body_bbox[1]
        
        # Resize garment with good interpolation
        resized_garment = cv2.resize(
            cropped_garment, 
            (target_w, target_h), 
            interpolation=cv2.INTER_CUBIC
        )
        
        return Image.fromarray(resized_garment)
    
    def blend_garment_on_person(self, person_img, fitted_garment, upper_body_bbox):
        """Blend the fitted garment onto the person"""
        print("  🎨 Blending garment with person...")
        
        person_array = np.array(person_img).copy()
        garment_array = np.array(fitted_garment)
        
        x1, y1, x2, y2 = upper_body_bbox
        
        # Ensure dimensions match
        bbox_h, bbox_w = y2 - y1, x2 - x1
        if garment_array.shape[:2] != (bbox_h, bbox_w):
            garment_array = cv2.resize(garment_array, (bbox_w, bbox_h))
        
        # Create smooth blending mask
        alpha_mask = np.ones((bbox_h, bbox_w), dtype=np.float32)
        
        # Detect garment pixels (non-background)
        garment_intensity = garment_array.sum(axis=2)
        garment_pixels = (garment_intensity > 50).astype(np.float32)
        
        # Create feathered edges
        feather_size = min(bbox_w, bbox_h) // 30
        if feather_size > 0:
            alpha_mask = cv2.GaussianBlur(
                garment_pixels, 
                (feather_size*2+1, feather_size*2+1), 
                feather_size/2
            )
        else:
            alpha_mask = garment_pixels
        
        # Apply blending
        for c in range(3):
            person_array[y1:y2, x1:x2, c] = (
                alpha_mask * garment_array[:, :, c] + 
                (1 - alpha_mask) * person_array[y1:y2, x1:x2, c]
            ).astype(np.uint8)
        
        return Image.fromarray(person_array)
    
    def post_process(self, result_img):
        """Apply post-processing for better quality"""
        print("  ✨ Post-processing...")
        
        # Slight noise reduction
        result_img = result_img.filter(ImageFilter.MedianFilter(size=3))
        
        # Enhance contrast slightly
        result_array = np.array(result_img).astype(np.float32)
        result_array = np.clip(result_array * 1.05 - 5, 0, 255)
        
        return Image.fromarray(result_array.astype(np.uint8))
    
    def virtual_tryon(self, person_img, garment_img):
        """Perform virtual try-on"""
        print("🎯 Starting virtual try-on process...")
        
        # Ensure images are the right size
        target_size = (768, 1024)
        person_img = person_img.resize(target_size, Image.LANCZOS)
        garment_img = garment_img.resize(target_size, Image.LANCZOS)
        
        try:
            # Step 1: Extract human mask
            human_mask = self.get_human_mask(person_img)
            
            # Step 2: Get pose keypoints
            keypoints = self.get_pose_keypoints(person_img)
            
            # Step 3: Get upper body region
            upper_body_bbox = self.get_upper_body_bbox(person_img, keypoints)
            
            # Step 4: Create garment mask
            garment_mask = self.create_garment_mask(garment_img)
            
            # Step 5: Fit garment to body
            fitted_garment = self.fit_garment_to_body(garment_img, garment_mask, upper_body_bbox)
            
            # Step 6: Blend images
            result_img = self.blend_garment_on_person(person_img, fitted_garment, upper_body_bbox)
            
            # Step 7: Post-process
            result_img = self.post_process(result_img)
            
            print("✅ Virtual try-on completed successfully!")
            return result_img
            
        except Exception as e:
            print(f"❌ Virtual try-on failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img

def create_test_images():
    """Create realistic test images"""
    print("🖼️  Creating test images...")
    
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    # Create realistic person image
    person_img = Image.new('RGB', (768, 1024), color='#f0f0f0')
    person_array = np.array(person_img)
    h, w = person_array.shape[:2]
    
    # Draw a human figure
    # Head
    head_center = (w//2, h//6)
    head_radius = min(w, h) // 15
    
    # Body outline
    body_width = w // 4
    body_height = h // 2
    body_start_y = h // 4
    
    # Create the figure
    for i in range(h):
        for j in range(w):
            # Head (circle)
            if (i - head_center[1])**2 + (j - head_center[0])**2 < head_radius**2:
                person_array[i, j] = [220, 180, 140]  # Skin color
            
            # Torso
            elif (body_start_y < i < body_start_y + body_height and 
                  w//2 - body_width//2 < j < w//2 + body_width//2):
                person_array[i, j] = [100, 150, 200]  # Current shirt
            
            # Arms
            elif (body_start_y + 20 < i < body_start_y + body_height//2 and 
                  (w//2 - body_width//2 - 30 < j < w//2 - body_width//2 + 10 or
                   w//2 + body_width//2 - 10 < j < w//2 + body_width//2 + 30)):
                person_array[i, j] = [220, 180, 140]  # Skin color for arms
    
    person_img = Image.fromarray(person_array)
    person_img.save(uploads_dir / "test_person.jpg")
    
    # Create garment image
    garment_img = Image.new('RGB', (400, 600), color='white')
    garment_array = np.array(garment_img)
    gh, gw = garment_array.shape[:2]
    
    # Draw a t-shirt
    shirt_width = gw // 2
    shirt_height = gh // 2
    
    for i in range(gh//6, gh//6 + shirt_height):
        for j in range(gw//2 - shirt_width//2, gw//2 + shirt_width//2):
            if 0 <= i < gh and 0 <= j < gw:
                garment_array[i, j] = [255, 80, 80]  # Red shirt
    
    garment_img = Image.fromarray(garment_array)
    garment_img.save(uploads_dir / "test_garment.jpg")
    
    print(f"✅ Test images created in {uploads_dir}")
    return uploads_dir / "test_person.jpg", uploads_dir / "test_garment.jpg"

def main():
    """Run quick test"""
    print("🧪 Quick Virtual Try-On Test")
    print("=" * 30)
    
    try:
        # Create test images
        person_path, garment_path = create_test_images()
        
        # Load images
        person_img = Image.open(person_path)
        garment_img = Image.open(garment_path)
        
        print(f"📥 Loaded person image: {person_img.size}")
        print(f"📥 Loaded garment image: {garment_img.size}")
        
        # Initialize virtual try-on
        tryon = QuickVirtualTryOn()
        
        # Perform virtual try-on
        result_img = tryon.virtual_tryon(person_img, garment_img)
        
        # Save result
        result_path = Path("uploads") / "quick_test_result.jpg"
        result_img.save(result_path)
        
        print(f"💾 Result saved to: {result_path}")
        print("🎉 Quick test completed!")
        
        # Also save intermediate results for debugging
        print("\n🔍 Saving debug images...")
        human_mask = tryon.get_human_mask(person_img)
        human_mask.save(Path("uploads") / "debug_human_mask.png")
        
        garment_mask = tryon.create_garment_mask(garment_img)
        garment_mask.save(Path("uploads") / "debug_garment_mask.png")
        
        print("✅ Debug images saved!")
        
    except Exception as e:
        print(f"❌ Quick test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
