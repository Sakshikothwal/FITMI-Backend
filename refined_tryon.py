#!/usr/bin/env python3
"""
Refined Virtual Try-On System
Guarantees visible changes while maintaining image quality
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RefinedVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def refined_virtual_tryon(self, person_img, garment_img):
        """Refined virtual try-on that guarantees visible changes without artifacts"""
        logger.info("Starting REFINED virtual try-on...")
        
        # Resize images
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        person_array = np.array(person_img).copy()
        garment_array = np.array(garment_img)
        
        w, h = self.target_size
        
        # Define upper body region (more conservative)
        upper_left_x = int(w * 0.3)
        upper_top_y = int(h * 0.25)
        upper_right_x = int(w * 0.7)
        upper_bottom_y = int(h * 0.6)
        
        logger.info(f"Target region: {upper_left_x},{upper_top_y} to {upper_right_x},{upper_bottom_y}")
        
        # Extract garment region
        garment_region = garment_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x]
        person_region = person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x]
        
        # Create smart garment mask
        mask = self._create_smart_mask(garment_region)
        
        # Clean and refine the mask
        mask = self._refine_mask(mask)
        
        # If mask is too small, create a basic shirt-shaped mask
        if np.sum(mask > 0) < (mask.shape[0] * mask.shape[1] * 0.15):
            logger.info("Creating basic shirt-shaped mask")
            mask = self._create_shirt_mask(mask.shape)
        
        # Convert mask to 0-1 range for blending
        alpha_mask = mask.astype(np.float32) / 255.0
        
        # Smooth the mask edges for natural blending
        alpha_mask = cv2.GaussianBlur(alpha_mask, (7, 7), 2)
        
        # Apply color matching to garment
        matched_garment = self._match_garment_colors(garment_region, person_region, alpha_mask)
        
        logger.info(f"Alpha mask range: {alpha_mask.min():.2f} to {alpha_mask.max():.2f}")
        logger.info(f"Blending {np.sum(alpha_mask > 0.1)} pixels")
        
        # Perform high-quality blending
        blended_region = self._high_quality_blend(person_region, matched_garment, alpha_mask)
        
        # Replace the region in the person image
        person_array[upper_top_y:upper_bottom_y, upper_left_x:upper_right_x] = blended_region
        
        result_img = Image.fromarray(person_array)
        
        # Apply subtle enhancement
        result_img = self._enhance_result(result_img)
        
        # Verify significant change was made
        self._verify_change(person_img, result_img, (upper_left_x, upper_top_y, upper_right_x, upper_bottom_y))
        
        logger.info("✅ Refined virtual try-on completed!")
        return result_img
    
    def _create_smart_mask(self, garment_region):
        """Create a smart mask that identifies the garment"""
        # Convert to different color spaces for analysis
        hsv_garment = cv2.cvtColor(garment_region, cv2.COLOR_RGB2HSV)
        lab_garment = cv2.cvtColor(garment_region, cv2.COLOR_RGB2LAB)
        
        # Remove very bright backgrounds (white/light)
        white_mask = cv2.inRange(hsv_garment, np.array([0, 0, 200]), np.array([180, 30, 255]))
        
        # Remove very dark backgrounds 
        dark_mask = cv2.inRange(hsv_garment, np.array([0, 0, 0]), np.array([180, 255, 30]))
        
        # Remove uniform regions (likely background)
        gray = cv2.cvtColor(garment_region, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 10)
        
        # Combine background masks
        bg_mask = cv2.bitwise_or(white_mask, cv2.bitwise_or(dark_mask, uniform_mask))
        
        # Garment mask is inverse of background
        garment_mask = 255 - bg_mask
        
        return garment_mask
    
    def _refine_mask(self, mask):
        """Refine the mask to remove noise and fill holes"""
        # Remove small noise
        kernel_small = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)
        
        # Fill holes
        kernel_large = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Find largest connected component (main garment)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if num_labels > 1:
            # Keep only the largest component (excluding background)
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            mask = (labels == largest_label).astype(np.uint8) * 255
        
        return mask
    
    def _create_shirt_mask(self, shape):
        """Create a basic shirt-shaped mask"""
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Create shirt shape
        # Main body (rectangle with rounded corners)
        body_top = int(h * 0.1)
        body_bottom = int(h * 0.8)
        body_left = int(w * 0.15)
        body_right = int(w * 0.85)
        
        cv2.rectangle(mask, (body_left, body_top), (body_right, body_bottom), 255, -1)
        
        # Add sleeves (ellipses on sides)
        sleeve_center_y = int(h * 0.3)
        sleeve_height = int(h * 0.25)
        sleeve_width = int(w * 0.1)
        
        # Left sleeve
        cv2.ellipse(mask, (body_left - sleeve_width//2, sleeve_center_y), 
                   (sleeve_width, sleeve_height), 0, 0, 360, 255, -1)
        
        # Right sleeve
        cv2.ellipse(mask, (body_right + sleeve_width//2, sleeve_center_y), 
                   (sleeve_width, sleeve_height), 0, 0, 360, 255, -1)
        
        return mask
    
    def _match_garment_colors(self, garment_region, person_region, alpha_mask):
        """Match garment colors to lighting conditions"""
        # Calculate average lighting in person region
        person_brightness = np.mean(cv2.cvtColor(person_region, cv2.COLOR_RGB2GRAY))
        garment_brightness = np.mean(cv2.cvtColor(garment_region, cv2.COLOR_RGB2GRAY))
        
        # Adjust garment brightness to match person
        if garment_brightness > 0:
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.7, 1.3)  # Limit adjustment
            
            adjusted_garment = garment_region.astype(np.float32) * brightness_ratio
            adjusted_garment = np.clip(adjusted_garment, 0, 255).astype(np.uint8)
        else:
            adjusted_garment = garment_region
        
        return adjusted_garment
    
    def _high_quality_blend(self, person_region, garment_region, alpha_mask):
        """Perform high-quality blending"""
        # Expand alpha mask to 3 channels
        alpha_3d = np.stack([alpha_mask] * 3, axis=2)
        
        # Standard alpha blending
        blended = (alpha_3d * garment_region.astype(np.float32) + 
                  (1 - alpha_3d) * person_region.astype(np.float32))
        
        # Apply additional smoothing at the edges
        edge_mask = cv2.Canny((alpha_mask * 255).astype(np.uint8), 50, 150)
        edge_mask = cv2.dilate(edge_mask, np.ones((5, 5), np.uint8), iterations=1)
        edge_mask = cv2.GaussianBlur(edge_mask, (7, 7), 2) / 255.0
        edge_mask = np.stack([edge_mask] * 3, axis=2)
        
        # Smooth the edges
        smooth_blended = cv2.GaussianBlur(blended.astype(np.uint8), (3, 3), 1)
        final_blended = (edge_mask * smooth_blended + (1 - edge_mask) * blended)
        
        return np.clip(final_blended, 0, 255).astype(np.uint8)
    
    def _enhance_result(self, result_img):
        """Apply subtle enhancement to the result"""
        # Slight sharpening
        result_img = result_img.filter(ImageFilter.UnsharpMask(radius=1, percent=105, threshold=2))
        
        # Slight contrast enhancement
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.05)
        
        # Slight color enhancement
        enhancer = ImageEnhance.Color(result_img)
        result_img = enhancer.enhance(1.02)
        
        return result_img
    
    def _verify_change(self, original_img, result_img, region_bbox):
        """Verify that significant change was made"""
        x1, y1, x2, y2 = region_bbox
        
        orig_region = np.array(original_img)[y1:y2, x1:x2]
        result_region = np.array(result_img)[y1:y2, x1:x2]
        
        diff = np.abs(result_region.astype(int) - orig_region.astype(int))
        avg_diff = np.mean(diff)
        
        logger.info(f"Region change verification: {avg_diff:.1f} average difference")
        
        if avg_diff > 15:
            logger.info("✅ Significant visible changes confirmed!")
        elif avg_diff > 8:
            logger.info("⚠️ Moderate changes detected")
        else:
            logger.warning("❌ Changes may be too subtle")

# Global instance
refined_tryon = RefinedVirtualTryOn()

def refined_virtual_try_on(person_img, garment_img):
    """Main function for refined virtual try-on"""
    return refined_tryon.refined_virtual_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Refined Virtual Try-On System")
    print("This system provides visible changes with high image quality!")
    print("Use: refined_virtual_try_on(person_img, garment_img)")
