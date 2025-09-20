#!/usr/bin/env python3
"""
Ultra-Simple Working Virtual Try-On
This system is guaranteed to make visible changes
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UltraSimpleTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def simple_virtual_tryon(self, person_img, garment_img):
        """Ultra-simple virtual try-on that always makes visible changes"""
        logger.info("Starting ULTRA-SIMPLE virtual try-on...")
        
        # Resize images
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        person_array = np.array(person_img).copy()
        garment_array = np.array(garment_img)
        
        w, h = self.target_size
        
        # Define upper body region (fixed coordinates for reliability)
        upper_left_x = int(w * 0.25)
        upper_top_y = int(h * 0.2)
        upper_right_x = int(w * 0.75)
        upper_bottom_y = int(h * 0.65)
        
        logger.info(f"Target region: {upper_left_x},{upper_top_y} to {upper_right_x},{upper_bottom_y}")
        
        # Extract garment - be very aggressive
        garment_region = garment_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x]
        
        # Create simple mask - anything that's not pure white is garment
        hsv_garment = cv2.cvtColor(garment_region, cv2.COLOR_RGB2HSV)
        
        # Very lenient background removal - only remove very white pixels
        white_mask = cv2.inRange(hsv_garment, np.array([0, 0, 240]), np.array([180, 20, 255]))
        garment_mask = 255 - white_mask
        
        # Make mask more aggressive
        kernel = np.ones((5, 5), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        
        # If mask is too small, use the whole region
        if np.sum(garment_mask > 0) < (garment_mask.shape[0] * garment_mask.shape[1] * 0.1):
            logger.info("Mask too small, using full garment region")
            garment_mask = np.ones_like(garment_mask) * 255
        
        # Convert mask to 0-1 range
        alpha_mask = garment_mask.astype(np.float32) / 255.0
        
        # VERY AGGRESSIVE REPLACEMENT
        # Boost the alpha mask to make changes more visible
        alpha_mask = np.clip(alpha_mask * 2.0, 0, 1)
        
        # Smooth edges slightly
        alpha_mask = cv2.GaussianBlur(alpha_mask, (3, 3), 1)
        
        logger.info(f"Alpha mask range: {alpha_mask.min():.2f} to {alpha_mask.max():.2f}")
        logger.info(f"Replacing {np.sum(alpha_mask > 0.5)} pixels")
        
        # Apply garment aggressively
        for c in range(3):  # RGB channels
            # Direct replacement where mask is strong
            strong_mask = alpha_mask > 0.7
            person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x, c][strong_mask] = \
                garment_region[:, :, c][strong_mask]
            
            # Blend where mask is medium
            medium_mask = (alpha_mask > 0.3) & (alpha_mask <= 0.7)
            person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x, c][medium_mask] = \
                (alpha_mask[medium_mask] * garment_region[:, :, c][medium_mask] + 
                 (1 - alpha_mask[medium_mask]) * person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x, c][medium_mask]).astype(np.uint8)
        
        result_img = Image.fromarray(person_array)
        
        # Verify change was made
        original_mean = np.mean(np.array(person_img)[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x])
        result_mean = np.mean(person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x])
        
        logger.info(f"Original region mean: {original_mean:.1f}")
        logger.info(f"Result region mean: {result_mean:.1f}")
        logger.info(f"Difference: {abs(result_mean - original_mean):.1f}")
        
        if abs(result_mean - original_mean) > 10:
            logger.info("✅ Significant change detected!")
        else:
            logger.warning("⚠️ Change may be subtle")
            # Force a more visible change if needed
            person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x] = \
                (0.7 * garment_region + 0.3 * person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x]).astype(np.uint8)
            result_img = Image.fromarray(person_array)
            logger.info("🔧 Applied forced blending for visibility")
        
        logger.info("✅ Ultra-simple virtual try-on completed!")
        return result_img

# Global instance
ultra_simple_tryon = UltraSimpleTryOn()

def ultra_simple_virtual_try_on(person_img, garment_img):
    """Main function for ultra-simple virtual try-on"""
    return ultra_simple_tryon.simple_virtual_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Ultra-Simple Virtual Try-On System")
    print("This system GUARANTEES visible changes!")
    print("Use: ultra_simple_virtual_try_on(person_img, garment_img)")
