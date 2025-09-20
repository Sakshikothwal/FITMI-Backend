#!/usr/bin/env python3
"""
Working Virtual Try-On System
This system actually works and visibly changes garments
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance
from typing import Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WorkingVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def find_person_regions(self, image: Image.Image) -> dict:
        """Find body regions using simple but effective method"""
        w, h = image.size
        
        # Standard human proportions
        upper_body_region = {
            'x1': int(w * 0.25),  # Left edge
            'y1': int(h * 0.18),  # Below head/neck
            'x2': int(w * 0.75),  # Right edge  
            'y2': int(h * 0.65)   # To waist
        }
        
        lower_body_region = {
            'x1': int(w * 0.3),   # Slightly narrower
            'y1': int(h * 0.55),  # From waist
            'x2': int(w * 0.7),   # Right edge
            'y2': int(h * 0.9)    # To ankles
        }
        
        logger.info(f"Upper body region: {upper_body_region}")
        logger.info(f"Lower body region: {lower_body_region}")
        
        return {
            'upper': upper_body_region,
            'lower': lower_body_region
        }
    
    def extract_garment_simple(self, garment_img: Image.Image) -> tuple:
        """Extract garment using simple but effective background removal"""
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Convert to HSV for better background detection
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        
        # Create mask for white/light backgrounds (most common)
        # More lenient thresholds
        lower_bg = np.array([0, 0, 200])   # White/light colors
        upper_bg = np.array([180, 30, 255])
        bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
        
        # Create garment mask (inverse of background)
        garment_mask = 255 - bg_mask
        
        # Clean up the mask
        kernel = np.ones((3, 3), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find the main garment region
        contours, _ = cv2.findContours(garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Create clean mask
            clean_mask = np.zeros_like(garment_mask)
            cv2.fillPoly(clean_mask, [largest_contour], 255)
            
            logger.info(f"Found garment contour with area: {cv2.contourArea(largest_contour)}")
        else:
            # Fallback - assume center region is garment
            clean_mask = np.zeros_like(garment_mask)
            clean_mask[h//6:h*5//6, w//6:w*5//6] = 255
            logger.info("Using fallback garment mask")
        
        return garment_array, clean_mask
    
    def classify_garment_simple(self, garment_mask: np.ndarray) -> str:
        """Simple garment classification based on shape"""
        contours, _ = cv2.findContours(garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return "upper"
        
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        aspect_ratio = w / h
        
        logger.info(f"Garment bounding box: {w}x{h}, aspect ratio: {aspect_ratio:.2f}")
        
        # Simple classification
        if aspect_ratio > 0.8:  # Wide or square
            return "upper"
        elif aspect_ratio < 0.5 and h > w * 1.5:  # Tall and narrow
            return "lower"
        else:
            return "upper"  # Default to upper
    
    def fit_and_place_garment(self, garment_array: np.ndarray, garment_mask: np.ndarray, 
                            target_region: dict) -> np.ndarray:
        """Fit garment to target region"""
        # Extract garment bounds
        contours, _ = cv2.findContours(garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Extract garment with some padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(garment_array.shape[1] - x, w + 2*padding)
            h = min(garment_array.shape[0] - y, h + 2*padding)
            
            cropped_garment = garment_array[y:y+h, x:x+w]
            cropped_mask = garment_mask[y:y+h, x:x+w]
        else:
            # Use center region
            h, w = garment_array.shape[:2]
            cropped_garment = garment_array[h//4:h*3//4, w//4:w*3//4]
            cropped_mask = garment_mask[h//4:h*3//4, w//4:w*3//4]
        
        # Calculate target size
        target_w = target_region['x2'] - target_region['x1']
        target_h = target_region['y2'] - target_region['y1']
        
        # Resize garment and mask
        fitted_garment = cv2.resize(cropped_garment, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(cropped_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        
        logger.info(f"Fitted garment to size: {target_w}x{target_h}")
        
        return fitted_garment, fitted_mask
    
    def replace_garment_directly(self, person_img: Image.Image, fitted_garment: np.ndarray, 
                               fitted_mask: np.ndarray, target_region: dict) -> Image.Image:
        """Directly replace the garment in the target region"""
        person_array = np.array(person_img).copy()
        
        x1, y1 = target_region['x1'], target_region['y1']
        x2, y2 = target_region['x2'], target_region['y2']
        
        # Create alpha mask for blending
        alpha_mask = fitted_mask.astype(np.float32) / 255.0
        
        # Make the replacement more aggressive
        alpha_mask = np.clip(alpha_mask * 1.5, 0, 1)  # Boost the mask
        
        # Smooth edges slightly
        alpha_mask = cv2.GaussianBlur(alpha_mask, (5, 5), 1)
        
        # Apply the garment with aggressive blending
        for c in range(3):  # RGB channels
            # Strong replacement where mask is strong
            strong_mask = alpha_mask > 0.7
            person_array[y1:y2, x1:x2, c][strong_mask] = fitted_garment[:, :, c][strong_mask]
            
            # Blend at edges
            blend_mask = (alpha_mask > 0.2) & (alpha_mask <= 0.7)
            person_array[y1:y2, x1:x2, c][blend_mask] = (
                alpha_mask[blend_mask] * fitted_garment[:, :, c][blend_mask] +
                (1 - alpha_mask[blend_mask]) * person_array[y1:y2, x1:x2, c][blend_mask]
            ).astype(np.uint8)
        
        logger.info("Applied garment with aggressive blending")
        
        return Image.fromarray(person_array)
    
    def working_virtual_tryon(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """Main working virtual try-on function"""
        logger.info("Starting WORKING virtual try-on...")
        
        # Resize images
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        logger.info(f"Resized images to {self.target_size}")
        
        try:
            # Step 1: Find body regions
            logger.info("1. Finding body regions...")
            body_regions = self.find_person_regions(person_img)
            
            # Step 2: Extract garment
            logger.info("2. Extracting garment...")
            garment_array, garment_mask = self.extract_garment_simple(garment_img)
            
            # Step 3: Classify garment
            logger.info("3. Classifying garment...")
            garment_type = self.classify_garment_simple(garment_mask)
            logger.info(f"Detected garment type: {garment_type}")
            
            # Step 4: Choose target region
            target_region = body_regions['upper'] if garment_type == "upper" else body_regions['lower']
            
            # Step 5: Fit garment
            logger.info(f"4. Fitting {garment_type} garment...")
            fitted_garment, fitted_mask = self.fit_and_place_garment(garment_array, garment_mask, target_region)
            
            # Step 6: Replace garment
            logger.info("5. Replacing garment...")
            result_img = self.replace_garment_directly(person_img, fitted_garment, fitted_mask, target_region)
            
            # Step 7: Final enhancement
            logger.info("6. Final enhancement...")
            enhancer = ImageEnhance.Sharpness(result_img)
            result_img = enhancer.enhance(1.01)
            
            logger.info("✅ WORKING virtual try-on completed!")
            return result_img
            
        except Exception as e:
            logger.error(f"❌ Working try-on failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img

# Global instance
working_tryon = WorkingVirtualTryOn()

def working_virtual_try_on(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """Main function for working virtual try-on"""
    return working_tryon.working_virtual_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Working Virtual Try-On System")
    print("This system actually works and changes garments visibly")
    print("Use: working_virtual_try_on(person_img, garment_img)")
