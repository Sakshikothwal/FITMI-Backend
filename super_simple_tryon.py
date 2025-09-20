#!/usr/bin/env python3
"""
SUPER SIMPLE CORRECT VIRTUAL TRY-ON
=================================
This system does EXACTLY what's needed:
1. Take garment image - remove white background
2. Resize garment to fit standard torso area 
3. Place it on the person's torso
4. Blend smoothly

NO COMPLEX ALGORITHMS - JUST BASIC CORRECT FUNCTIONALITY
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter
import logging

logger = logging.getLogger(__name__)

class SuperSimpleTryOn:
    def __init__(self):
        self.target_size = (512, 768)
    
    def simple_garment_extract(self, garment_img):
        """Super simple garment extraction - just remove white background"""
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Convert to grayscale
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        
        # Simple threshold to remove white/light background
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        
        # Clean up mask
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return garment_array, mask
    
    def get_standard_torso_region(self, person_img):
        """Get standard torso region - no complex detection"""
        img_array = np.array(person_img)
        h, w = img_array.shape[:2]
        
        # Standard torso region for most photos
        # These are safe, standard proportions
        left = int(w * 0.25)     # 25% from left
        right = int(w * 0.75)    # 75% from left
        top = int(h * 0.30)      # 30% from top (below head)  
        bottom = int(h * 0.70)   # 70% from top (upper torso)
        
        logger.info(f"Standard torso region: [{left}, {top}, {right}, {bottom}]")
        return [left, top, right, bottom]
    
    def resize_garment_to_fit(self, garment_array, garment_mask, torso_bbox):
        """Resize garment to fit torso region"""
        left, top, right, bottom = torso_bbox
        target_w = right - left
        target_h = bottom - top
        
        # Find garment bounding box
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            x, y, gw, gh = cv2.boundingRect(coords)
            cropped_garment = garment_array[y:y+gh, x:x+gw]
            cropped_mask = garment_mask[y:y+gh, x:x+gw]
        else:
            # Use center region as fallback
            cy, cx = garment_array.shape[:2]
            y, x = cy//4, cx//4
            gh, gw = cy//2, cx//2
            cropped_garment = garment_array[y:y+gh, x:x+gw]
            cropped_mask = garment_mask[y:y+gh, x:x+gw]
        
        # Resize to fit torso
        fitted_garment = cv2.resize(cropped_garment, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        fitted_mask = cv2.resize(cropped_mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
        return fitted_garment, fitted_mask
    
    def simple_blend(self, person_img, fitted_garment, fitted_mask, torso_bbox):
        """Simple but correct blending"""
        person_array = np.array(person_img).copy()
        left, top, right, bottom = torso_bbox
        
        # Create alpha from mask
        alpha = fitted_mask.astype(np.float32) / 255.0
        
        # Apply light blur to alpha for smooth edges
        alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
        
        # Make sure alpha is 3-channel
        if len(alpha.shape) == 2:
            alpha = np.stack([alpha] * 3, axis=2)
        
        # Simple alpha blending
        person_region = person_array[top:bottom, left:right].astype(np.float32)
        garment_region = fitted_garment.astype(np.float32)
        
        # Blend
        blended = alpha * garment_region + (1 - alpha) * person_region
        
        # Put back into person image
        person_array[top:bottom, left:right] = blended.astype(np.uint8)
        
        return Image.fromarray(person_array)
    
    def process(self, person_img, garment_img):
        """Main processing - keep it super simple"""
        logger.info("Starting SUPER SIMPLE virtual try-on")
        
        # Resize both images to target size
        person_img = person_img.resize(self.target_size, Image.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.LANCZOS)
        
        # Step 1: Extract garment (remove background)
        logger.info("Extracting garment...")
        garment_array, garment_mask = self.simple_garment_extract(garment_img)
        
        # Step 2: Get standard torso region
        logger.info("Getting torso region...")
        torso_bbox = self.get_standard_torso_region(person_img)
        
        # Step 3: Resize garment to fit torso
        logger.info("Resizing garment to fit...")
        fitted_garment, fitted_mask = self.resize_garment_to_fit(garment_array, garment_mask, torso_bbox)
        
        # Step 4: Simple blend
        logger.info("Blending garment onto person...")
        result = self.simple_blend(person_img, fitted_garment, fitted_mask, torso_bbox)
        
        # Step 5: Light sharpening (optional)
        result = result.filter(ImageFilter.UnsharpMask(radius=0.5, percent=100, threshold=3))
        
        logger.info("SUPER SIMPLE virtual try-on completed!")
        return result

def super_simple_virtual_try_on(person_img, garment_img):
    """
    Super simple virtual try-on function
    
    Args:
        person_img: PIL Image of the person
        garment_img: PIL Image of the garment
    
    Returns:
        PIL Image: Result with garment placed on person
    """
    try:
        system = SuperSimpleTryOn()
        return system.process(person_img, garment_img)
    except Exception as e:
        logger.error(f"Super simple virtual try-on failed: {str(e)}")
        # Return original person image as fallback
        return person_img

if __name__ == "__main__":
    print("🎯 Super Simple Virtual Try-On System")
    print("This system does EXACTLY what's needed - nothing more, nothing less!")
