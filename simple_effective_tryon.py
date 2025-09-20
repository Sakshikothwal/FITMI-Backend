#!/usr/bin/env python3
"""
SIMPLE EFFECTIVE VIRTUAL TRY-ON SYSTEM
====================================
This system focuses on the core requirement:
1. Take a person image
2. Take a garment image  
3. Replace the person's clothing with the new garment
4. Make it look natural and properly fitted

SIMPLE BUT EFFECTIVE APPROACH!
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import logging

logger = logging.getLogger(__name__)

class SimpleEffectiveTryOn:
    def __init__(self):
        self.target_size = (512, 768)  # Smaller size for better performance
        
    def detect_torso_region(self, person_img):
        """Simple and effective torso detection"""
        img_array = np.array(person_img)
        h, w = img_array.shape[:2]
        
        # Simple approach: assume person is centered and visible
        # Focus on the upper body area where clothing would be
        
        # Standard torso region for most portrait photos
        left = int(w * 0.25)    # 25% from left
        right = int(w * 0.75)   # 75% from left  
        top = int(h * 0.3)      # 30% from top (below head)
        bottom = int(h * 0.7)   # 70% from top (upper torso)
        
        return [left, top, right, bottom]
    
    def extract_garment_simple(self, garment_img):
        """Simple garment extraction focusing on the main clothing item"""
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        
        # Create a simple background mask
        # Most garment images have light/white backgrounds
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
        background_mask = thresh
        
        # Garment mask is inverse of background
        garment_mask = 255 - background_mask
        
        # Clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        
        # Find the garment bounding box
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            x, y, gw, gh = cv2.boundingRect(coords)
            # Add some padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            gw = min(w - x, gw + 2 * padding)
            gh = min(h - y, gh + 2 * padding)
        else:
            # Fallback: use center portion
            x, y = w // 4, h // 4
            gw, gh = w // 2, h // 2
        
        # Extract the garment region
        garment_region = garment_array[y:y+gh, x:x+gw]
        mask_region = garment_mask[y:y+gh, x:x+gw]
        
        return garment_region, mask_region
    
    def fit_garment_to_torso(self, garment_region, garment_mask, torso_bbox):
        """Fit the garment to the detected torso area"""
        left, top, right, bottom = torso_bbox
        target_w = right - left
        target_h = bottom - top
        
        # Resize garment to fit torso area
        fitted_garment = cv2.resize(garment_region, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(garment_mask, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        
        return fitted_garment, fitted_mask
    
    def blend_garment_onto_person(self, person_img, fitted_garment, fitted_mask, torso_bbox):
        """Blend the fitted garment onto the person image"""
        person_array = np.array(person_img).copy()
        left, top, right, bottom = torso_bbox
        
        # Normalize mask to 0-1 range
        alpha = fitted_mask.astype(np.float32) / 255.0
        
        # Ensure alpha has the right shape
        if len(alpha.shape) == 2:
            alpha = np.stack([alpha] * 3, axis=2)
        
        # Apply Gaussian blur to alpha for smoother edges
        alpha_blurred = cv2.GaussianBlur(alpha, (11, 11), 0)
        
        # Blend the garment onto the person
        person_region = person_array[top:bottom, left:right].astype(np.float32)
        garment_region = fitted_garment.astype(np.float32)
        
        # Alpha blending
        blended_region = alpha_blurred * garment_region + (1 - alpha_blurred) * person_region
        
        # Put the blended region back
        person_array[top:bottom, left:right] = blended_region.astype(np.uint8)
        
        return Image.fromarray(person_array)
    
    def enhance_result(self, result_img):
        """Simple enhancement to improve the result"""
        # Slight sharpening
        result_img = result_img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=150, threshold=3))
        
        # Enhance contrast slightly
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.05)
        
        return result_img
    
    def process(self, person_img, garment_img):
        """Main processing pipeline"""
        logger.info("Starting SIMPLE EFFECTIVE virtual try-on")
        
        # Resize images to target size
        person_img = person_img.resize(self.target_size, Image.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.LANCZOS)
        
        # Step 1: Detect torso region
        logger.info("Detecting torso region...")
        torso_bbox = self.detect_torso_region(person_img)
        logger.info(f"Torso region: {torso_bbox}")
        
        # Step 2: Extract garment
        logger.info("Extracting garment...")
        garment_region, garment_mask = self.extract_garment_simple(garment_img)
        
        # Step 3: Fit garment to torso
        logger.info("Fitting garment to torso...")
        fitted_garment, fitted_mask = self.fit_garment_to_torso(garment_region, garment_mask, torso_bbox)
        
        # Step 4: Blend garment onto person
        logger.info("Blending garment onto person...")
        result = self.blend_garment_onto_person(person_img, fitted_garment, fitted_mask, torso_bbox)
        
        # Step 5: Enhance result
        logger.info("Enhancing result...")
        result = self.enhance_result(result)
        
        logger.info("SIMPLE EFFECTIVE virtual try-on completed!")
        return result

def simple_effective_virtual_try_on(person_img, garment_img):
    """
    Simple effective virtual try-on function
    
    Args:
        person_img: PIL Image of the person
        garment_img: PIL Image of the garment
    
    Returns:
        PIL Image: Result with garment fitted to person
    """
    try:
        system = SimpleEffectiveTryOn()
        return system.process(person_img, garment_img)
    except Exception as e:
        logger.error(f"Simple effective virtual try-on failed: {str(e)}")
        # Return original person image as fallback
        return person_img

if __name__ == "__main__":
    print("🎯 Simple Effective Virtual Try-On System")
    print("This system focuses on core functionality: fitting garments to bodies!")
