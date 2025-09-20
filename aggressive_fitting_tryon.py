#!/usr/bin/env python3
"""
Aggressive Garment Fitting Virtual Try-On System
Forces complete garment replacement with perfect body fitting
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AggressiveFittingTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def aggressive_fitting_tryon(self, person_img, garment_img):
        """Aggressive virtual try-on that forces proper garment fitting"""
        logger.info("Starting AGGRESSIVE FITTING virtual try-on...")
        
        # Resize images with high quality
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        person_array = np.array(person_img).copy()
        garment_array = np.array(garment_img)
        
        # Step 1: Force complete garment extraction
        garment_mask = self._force_garment_extraction(garment_array)
        clean_garment = self._apply_aggressive_mask(garment_array, garment_mask)
        
        # Step 2: Detect body structure aggressively
        body_structure = self._aggressive_body_detection(person_array)
        
        # Step 3: Force garment to fit body perfectly
        fitted_garment, fitted_mask = self._force_perfect_fitting(
            clean_garment, garment_mask, body_structure, person_array
        )
        
        # Step 4: Aggressive replacement
        result_array = self._aggressive_replacement(
            person_array, fitted_garment, fitted_mask, body_structure
        )
        
        # Step 5: Quality enhancement
        result_img = self._enhance_result(Image.fromarray(result_array))
        
        logger.info("✅ Aggressive fitting virtual try-on completed!")
        return result_img
    
    def _force_garment_extraction(self, garment_array):
        """Force complete garment extraction - get EVERYTHING"""
        h, w = garment_array.shape[:2]
        
        # Multiple aggressive background removal methods
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        
        # Method 1: Remove pure white and near-white
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 250]), np.array([180, 10, 255]))
        white_mask2 = cv2.inRange(hsv, np.array([0, 0, 240]), np.array([180, 30, 255]))
        
        # Method 2: Remove very uniform regions
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 3)
        
        # Method 3: Edge-based background detection
        edges = cv2.Canny(gray, 30, 100)
        edge_dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        
        # Combine all background masks
        bg_mask = cv2.bitwise_or(white_mask1, cv2.bitwise_or(white_mask2, uniform_mask))
        
        # Create garment mask (inverse of background)
        garment_mask = 255 - bg_mask
        
        # If mask is too restrictive, use a more lenient approach
        if np.sum(garment_mask > 0) < (h * w * 0.15):  # Less than 15% coverage
            logger.info("Mask too restrictive, using lenient extraction")
            # Only remove very pure white
            pure_white = cv2.inRange(hsv, np.array([0, 0, 252]), np.array([180, 5, 255]))
            garment_mask = 255 - pure_white
        
        # If still too restrictive, use central region
        if np.sum(garment_mask > 0) < (h * w * 0.1):  # Less than 10% coverage
            logger.info("Using central region as fallback")
            garment_mask = np.zeros((h, w), dtype=np.uint8)
            center_h, center_w = h//2, w//2
            garment_mask[center_h-int(h*0.35):center_h+int(h*0.35), 
                        center_w-int(w*0.35):center_w+int(w*0.35)] = 255
        
        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        
        # Find largest component
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(garment_mask)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            garment_mask = (labels == largest_label).astype(np.uint8) * 255
        
        logger.info(f"Garment extraction coverage: {np.sum(garment_mask > 0) / (h * w) * 100:.1f}%")
        
        return garment_mask
    
    def _apply_aggressive_mask(self, garment_array, garment_mask):
        """Apply mask aggressively to extract garment"""
        mask_3d = np.stack([garment_mask/255.0] * 3, axis=2)
        clean_garment = (garment_array * mask_3d).astype(np.uint8)
        
        # Fill background with average garment color instead of black
        garment_pixels = garment_array[garment_mask > 0]
        if len(garment_pixels) > 0:
            avg_color = np.mean(garment_pixels, axis=0)
            for c in range(3):
                clean_garment[:, :, c] = np.where(garment_mask > 0, 
                                                clean_garment[:, :, c], 
                                                avg_color[c])
        
        return clean_garment
    
    def _aggressive_body_detection(self, person_array):
        """Aggressive body structure detection"""
        h, w = person_array.shape[:2]
        gray = cv2.cvtColor(person_array, cv2.COLOR_RGB2GRAY)
        
        # Use multiple methods to detect body
        # Method 1: Edge detection
        edges = cv2.Canny(gray, 40, 120)
        
        # Method 2: Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (main body)
            main_contour = max(contours, key=cv2.contourArea)
            x, y, w_body, h_body = cv2.boundingRect(main_contour)
            
            # Expand bounds slightly for better coverage
            x = max(0, x - int(w_body * 0.05))
            y = max(0, y - int(h_body * 0.02))
            w_body = min(w - x, w_body + int(w_body * 0.1))
            h_body = min(h - y, h_body + int(h_body * 0.05))
        else:
            # Fallback body detection
            x, y = int(w * 0.2), int(h * 0.1)
            w_body, h_body = int(w * 0.6), int(h * 0.8)
        
        # Define body structure with aggressive fitting regions
        body_structure = {
            'body_x': x,
            'body_y': y, 
            'body_w': w_body,
            'body_h': h_body,
            
            # Upper body region (shoulders to waist) - AGGRESSIVE SIZING
            'upper_x': max(0, x - int(w_body * 0.1)),
            'upper_y': y + int(h_body * 0.12),  # Just below head
            'upper_w': min(w, w_body + int(w_body * 0.2)),
            'upper_h': int(h_body * 0.5),  # Upper torso
            
            # Key points for fitting
            'shoulder_left': (x + int(w_body * 0.15), y + int(h_body * 0.15)),
            'shoulder_right': (x + int(w_body * 0.85), y + int(h_body * 0.15)),
            'chest_center': (x + w_body//2, y + int(h_body * 0.25)),
            'waist_center': (x + w_body//2, y + int(h_body * 0.5)),
            'waist_left': (x + int(w_body * 0.25), y + int(h_body * 0.5)),
            'waist_right': (x + int(w_body * 0.75), y + int(h_body * 0.5)),
        }
        
        logger.info(f"Body structure: {body_structure['body_w']}x{body_structure['body_h']} at ({body_structure['body_x']}, {body_structure['body_y']})")
        logger.info(f"Upper body region: {body_structure['upper_w']}x{body_structure['upper_h']} at ({body_structure['upper_x']}, {body_structure['upper_y']})")
        
        return body_structure
    
    def _force_perfect_fitting(self, garment, garment_mask, body_structure, person_array):
        """Force perfect garment fitting to body structure"""
        # Extract garment region more aggressively
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            # Expand garment bounds to capture more
            gx = max(0, gx - 10)
            gy = max(0, gy - 10) 
            gw = min(garment.shape[1] - gx, gw + 20)
            gh = min(garment.shape[0] - gy, gh + 20)
            
            garment_region = garment[gy:gy+gh, gx:gx+gw]
            mask_region = garment_mask[gy:gy+gh, gx:gx+gw]
        else:
            # Use center region if no mask found
            h, w = garment.shape[:2]
            gx, gy = w//6, h//6
            gw, gh = w*2//3, h*2//3
            garment_region = garment[gy:gy+gh, gx:gx+gw]
            mask_region = np.ones((gh, gw), dtype=np.uint8) * 255
        
        logger.info(f"Extracted garment region: {gw}x{gh}")
        
        # Target fitting area - UPPER BODY
        target_x = body_structure['upper_x']
        target_y = body_structure['upper_y']
        target_w = body_structure['upper_w']
        target_h = body_structure['upper_h']
        
        logger.info(f"Target fitting area: {target_w}x{target_h} at ({target_x}, {target_y})")
        
        # Force resize to fit perfectly
        fitted_garment = cv2.resize(garment_region, (target_w, target_h), 
                                  interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(mask_region, (target_w, target_h), 
                               interpolation=cv2.INTER_LINEAR)
        
        # Make mask more aggressive for better coverage
        fitted_mask = cv2.GaussianBlur(fitted_mask, (5, 5), 2)
        fitted_mask = np.clip(fitted_mask * 1.2, 0, 255).astype(np.uint8)
        
        # Ensure we have good coverage
        if np.sum(fitted_mask > 50) < (target_w * target_h * 0.3):
            logger.info("Enhancing mask coverage")
            # Create a shirt-shaped mask
            center_x, center_y = target_w//2, target_h//2
            
            # Create elliptical shirt shape
            Y, X = np.ogrid[:target_h, :target_w]
            shirt_mask = ((X - center_x)**2 / (target_w//2)**2 + 
                         (Y - center_y)**2 / (target_h//2)**2) <= 1
            
            fitted_mask = np.where(shirt_mask, 255, fitted_mask).astype(np.uint8)
        
        logger.info(f"Final fitted mask coverage: {np.sum(fitted_mask > 50) / (target_w * target_h) * 100:.1f}%")
        
        return fitted_garment, fitted_mask
    
    def _aggressive_replacement(self, person_array, fitted_garment, fitted_mask, body_structure):
        """Aggressively replace the upper body region"""
        result = person_array.copy()
        
        target_x = body_structure['upper_x']
        target_y = body_structure['upper_y'] 
        target_w = body_structure['upper_w']
        target_h = body_structure['upper_h']
        
        # Ensure bounds are within image
        target_x = max(0, target_x)
        target_y = max(0, target_y)
        target_w = min(person_array.shape[1] - target_x, target_w)
        target_h = min(person_array.shape[0] - target_y, target_h)
        
        # Ensure fitted garment matches target size
        if fitted_garment.shape[:2] != (target_h, target_w):
            fitted_garment = cv2.resize(fitted_garment, (target_w, target_h), 
                                      interpolation=cv2.INTER_LANCZOS4)
            fitted_mask = cv2.resize(fitted_mask, (target_w, target_h), 
                                   interpolation=cv2.INTER_LINEAR)
        
        # Create aggressive alpha mask
        alpha_mask = fitted_mask.astype(np.float32) / 255.0
        
        # Enhance alpha mask for better coverage
        alpha_mask = np.clip(alpha_mask * 1.3, 0, 1.0)
        
        # Apply slight smoothing to edges only
        alpha_mask = cv2.GaussianBlur(alpha_mask, (3, 3), 1)
        
        # Expand alpha mask to 3 channels
        alpha_3d = np.stack([alpha_mask] * 3, axis=2)
        
        # Extract target region from person
        person_region = result[target_y:target_y+target_h, target_x:target_x+target_w]
        
        # AGGRESSIVE BLENDING with high garment prominence
        blended_region = (
            alpha_3d * 0.9 * fitted_garment.astype(np.float32) +  # 90% garment
            alpha_3d * 0.1 * person_region.astype(np.float32) +   # 10% person for texture
            (1 - alpha_3d) * person_region.astype(np.float32)     # Unchanged areas
        ).astype(np.uint8)
        
        # Apply color matching to make garment look natural
        blended_region = self._match_lighting(blended_region, person_region, alpha_mask)
        
        # Place back into result
        result[target_y:target_y+target_h, target_x:target_x+target_w] = blended_region
        
        logger.info(f"Replaced region: {target_w}x{target_h} at ({target_x}, {target_y})")
        
        return result
    
    def _match_lighting(self, garment_region, person_region, alpha_mask):
        """Match garment lighting to person"""
        # Calculate average lighting from person region
        person_brightness = np.mean(cv2.cvtColor(person_region, cv2.COLOR_RGB2GRAY))
        garment_brightness = np.mean(cv2.cvtColor(garment_region, cv2.COLOR_RGB2GRAY))
        
        if garment_brightness > 0:
            # Adjust brightness
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.7, 1.4)
            
            adjusted_garment = garment_region.astype(np.float32) * brightness_ratio
            adjusted_garment = np.clip(adjusted_garment, 0, 255).astype(np.uint8)
            
            # Blend with original based on alpha
            alpha_3d = np.stack([alpha_mask] * 3, axis=2)
            final_garment = (
                alpha_3d * adjusted_garment.astype(np.float32) +
                (1 - alpha_3d) * garment_region.astype(np.float32)
            ).astype(np.uint8)
            
            return final_garment
        
        return garment_region
    
    def _enhance_result(self, result_img):
        """Enhance the final result"""
        # Convert to array
        result_array = np.array(result_img)
        
        # Subtle noise reduction
        denoised = cv2.bilateralFilter(result_array, 3, 15, 15)
        
        # Blend original and denoised
        enhanced_array = (0.9 * result_array + 0.1 * denoised).astype(np.uint8)
        
        # Convert back to PIL
        enhanced_img = Image.fromarray(enhanced_array)
        
        # Subtle sharpening
        enhanced_img = enhanced_img.filter(ImageFilter.UnsharpMask(radius=0.5, percent=102, threshold=1))
        
        # Very subtle contrast enhancement
        enhancer = ImageEnhance.Contrast(enhanced_img)
        enhanced_img = enhancer.enhance(1.01)
        
        return enhanced_img

# Global instance
aggressive_fitting_tryon = AggressiveFittingTryOn()

def aggressive_fitting_virtual_try_on(person_img, garment_img):
    """Main function for aggressive fitting virtual try-on"""
    return aggressive_fitting_tryon.aggressive_fitting_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Aggressive Garment Fitting Virtual Try-On System")
    print("Forces complete garment replacement with perfect body fitting!")
    print("Use: aggressive_fitting_virtual_try_on(person_img, garment_img)")
