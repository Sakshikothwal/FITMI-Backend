#!/usr/bin/env python3
"""
Premium Virtual Try-On System
Maximum realism with seamless garment integration
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PremiumVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def premium_virtual_tryon(self, person_img, garment_img):
        """Premium virtual try-on with maximum realism"""
        logger.info("Starting PREMIUM virtual try-on...")
        
        # Resize images with high quality
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        person_array = np.array(person_img).copy()
        garment_array = np.array(garment_img)
        
        w, h = self.target_size
        
        # Advanced body detection for better fitting
        body_region = self._detect_body_region(person_array)
        
        # Extract garment with advanced processing
        garment_mask, clean_garment = self._extract_garment_advanced(garment_array)
        
        # Apply sophisticated color and lighting matching
        matched_garment = self._advanced_color_matching(clean_garment, person_array, body_region)
        
        # Advanced fitting and warping
        fitted_garment = self._advanced_garment_fitting(matched_garment, garment_mask, body_region, person_array)
        
        # Seamless blending with multiple techniques
        result_array = self._seamless_blend(person_array, fitted_garment, garment_mask, body_region)
        
        # Final enhancement and quality improvement
        result_img = self._final_enhancement(Image.fromarray(result_array))
        
        logger.info("✅ Premium virtual try-on completed!")
        return result_img
    
    def _detect_body_region(self, person_array):
        """Advanced body region detection"""
        h, w = person_array.shape[:2]
        
        # Use multiple techniques for better body detection
        gray = cv2.cvtColor(person_array, cv2.COLOR_RGB2GRAY)
        
        # Edge detection for body outline
        edges = cv2.Canny(gray, 30, 100)
        
        # Find skin regions (face/hands) to better understand body position
        hsv = cv2.cvtColor(person_array, cv2.COLOR_RGB2HSV)
        skin_mask = cv2.inRange(hsv, np.array([0, 30, 60]), np.array([20, 150, 255]))
        
        # Find contours and analyze
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the largest contour (main body)
            main_contour = max(contours, key=cv2.contourArea)
            x, y, w_cont, h_cont = cv2.boundingRect(main_contour)
            
            # Refine based on proportions
            # Upper body region (more precise)
            upper_y = max(0, y + int(h_cont * 0.12))  # Start below head
            upper_h = int(h_cont * 0.5)  # Upper torso
            upper_x = max(0, x - int(w_cont * 0.05))
            upper_w = min(w, x + w_cont + int(w_cont * 0.05))
            
            body_region = {
                'x': upper_x,
                'y': upper_y,
                'width': upper_w - upper_x,
                'height': upper_h,
                'center_x': (upper_x + upper_w) // 2,
                'center_y': upper_y + upper_h // 2
            }
        else:
            # Fallback proportional region
            body_region = {
                'x': int(w * 0.25),
                'y': int(h * 0.2),
                'width': int(w * 0.5),
                'height': int(h * 0.4),
                'center_x': int(w * 0.5),
                'center_y': int(h * 0.4)
            }
        
        return body_region
    
    def _extract_garment_advanced(self, garment_array):
        """Advanced garment extraction with multiple techniques"""
        # Multi-method background removal
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Method 1: White/bright background removal
        white_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
        
        # Method 2: Gray/neutral background removal
        gray_mask = cv2.inRange(hsv, np.array([0, 0, 150]), np.array([180, 30, 200]))
        
        # Method 3: Uniform region detection
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (25, 25), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 8)
        
        # Method 4: Edge-based segmentation
        edges = cv2.Canny(gray, 50, 150)
        edge_dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        
        # Combine all background detection methods
        bg_mask = cv2.bitwise_or(white_mask, cv2.bitwise_or(gray_mask, uniform_mask))
        
        # Garment mask
        garment_mask = 255 - bg_mask
        
        # Refine mask using morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        
        # Find largest connected component (main garment)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(garment_mask)
        if num_labels > 1:
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            garment_mask = (labels == largest_label).astype(np.uint8) * 255
        
        # Clean garment extraction
        clean_garment = garment_array.copy()
        mask_3d = np.stack([garment_mask/255.0] * 3, axis=2)
        clean_garment = (clean_garment * mask_3d).astype(np.uint8)
        
        return garment_mask, clean_garment
    
    def _advanced_color_matching(self, garment_array, person_array, body_region):
        """Advanced color and lighting matching"""
        # Extract person's clothing region for reference
        x, y, w, h = body_region['x'], body_region['y'], body_region['width'], body_region['height']
        person_clothing = person_array[y:y+h, x:x+w]
        
        # Analyze lighting conditions
        person_lab = cv2.cvtColor(person_clothing, cv2.COLOR_RGB2LAB)
        garment_lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Match luminance (brightness)
        person_l = np.mean(person_lab[:, :, 0])
        garment_l = np.mean(garment_lab[garment_lab[:, :, 0] > 20, 0])  # Exclude background
        
        if garment_l > 0:
            brightness_ratio = person_l / garment_l
            brightness_ratio = np.clip(brightness_ratio, 0.6, 1.4)
            
            # Apply brightness adjustment
            garment_lab = garment_lab.astype(np.float32)
            garment_lab[:, :, 0] *= brightness_ratio
            garment_lab = np.clip(garment_lab, 0, 255).astype(np.uint8)
            
            adjusted_garment = cv2.cvtColor(garment_lab, cv2.COLOR_LAB2RGB)
        else:
            adjusted_garment = garment_array
        
        # Subtle color temperature matching
        person_temp = np.mean(person_array[y:y+h, x:x+w], axis=(0, 1))
        garment_temp = np.mean(adjusted_garment[adjusted_garment.sum(axis=2) > 50])
        
        # Apply subtle color correction
        if garment_temp > 0:
            temp_adjustment = person_temp / (garment_temp + 1e-6)
            temp_adjustment = np.clip(temp_adjustment, 0.9, 1.1)
            
            adjusted_garment = adjusted_garment.astype(np.float32)
            adjusted_garment *= temp_adjustment
            adjusted_garment = np.clip(adjusted_garment, 0, 255).astype(np.uint8)
        
        return adjusted_garment
    
    def _advanced_garment_fitting(self, garment_array, garment_mask, body_region, person_array):
        """Advanced garment fitting with shape adaptation"""
        x, y, w, h = body_region['x'], body_region['y'], body_region['width'], body_region['height']
        
        # Find garment bounds
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            garment_region = garment_array[gy:gy+gh, gx:gx+gw]
            mask_region = garment_mask[gy:gy+gh, gx:gx+gw]
        else:
            # Use center region if mask detection fails
            gh, gw = garment_array.shape[:2]
            gy, gx = gh//4, gw//4
            garment_region = garment_array[gy:gy+gh//2, gx:gx+gw//2]
            mask_region = np.ones((gh//2, gw//2), dtype=np.uint8) * 255
        
        # Resize to fit body region with proper aspect ratio preservation
        target_w, target_h = w, h
        
        # Calculate scaling to maintain aspect ratio
        scale_x = target_w / garment_region.shape[1]
        scale_y = target_h / garment_region.shape[0]
        scale = min(scale_x, scale_y) * 1.1  # Slightly larger for better coverage
        
        new_w = int(garment_region.shape[1] * scale)
        new_h = int(garment_region.shape[0] * scale)
        
        # High-quality resize
        fitted_garment = cv2.resize(garment_region, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(mask_region, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Center the garment
        if new_w > target_w or new_h > target_h:
            # Crop if too large
            start_x = max(0, (new_w - target_w) // 2)
            start_y = max(0, (new_h - target_h) // 2)
            fitted_garment = fitted_garment[start_y:start_y+target_h, start_x:start_x+target_w]
            fitted_mask = fitted_mask[start_y:start_y+target_h, start_x:start_x+target_w]
        else:
            # Pad if too small
            pad_x = (target_w - new_w) // 2
            pad_y = (target_h - new_h) // 2
            fitted_garment = cv2.copyMakeBorder(fitted_garment, pad_y, target_h-new_h-pad_y, 
                                              pad_x, target_w-new_w-pad_x, cv2.BORDER_CONSTANT)
            fitted_mask = cv2.copyMakeBorder(fitted_mask, pad_y, target_h-new_h-pad_y, 
                                           pad_x, target_w-new_w-pad_x, cv2.BORDER_CONSTANT)
        
        return fitted_garment, fitted_mask
    
    def _seamless_blend(self, person_array, fitted_garment_data, original_mask, body_region):
        """Seamless blending with advanced techniques"""
        fitted_garment, fitted_mask = fitted_garment_data
        x, y, w, h = body_region['x'], body_region['y'], body_region['width'], body_region['height']
        
        result_array = person_array.copy()
        
        # Ensure sizes match
        if fitted_garment.shape[0] != h or fitted_garment.shape[1] != w:
            fitted_garment = cv2.resize(fitted_garment, (w, h), interpolation=cv2.INTER_LANCZOS4)
            fitted_mask = cv2.resize(fitted_mask, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Create advanced alpha mask
        alpha_mask = fitted_mask.astype(np.float32) / 255.0
        
        # Smooth the mask with multiple passes
        alpha_mask = cv2.GaussianBlur(alpha_mask, (5, 5), 1.5)
        alpha_mask = cv2.GaussianBlur(alpha_mask, (3, 3), 0.5)
        
        # Create feathered edges
        distance_transform = cv2.distanceTransform(fitted_mask, cv2.DIST_L2, 5)
        feather_mask = np.clip(distance_transform / 10.0, 0, 1)
        alpha_mask = np.minimum(alpha_mask, feather_mask)
        
        # Multi-scale blending for natural transitions
        alpha_3d = np.stack([alpha_mask] * 3, axis=2)
        
        # Blend with original person region
        person_region = result_array[y:y+h, x:x+w]
        
        # Advanced blending
        blended_region = (
            alpha_3d * fitted_garment.astype(np.float32) +
            (1 - alpha_3d) * person_region.astype(np.float32)
        ).astype(np.uint8)
        
        # Apply Poisson blending for seamless integration
        try:
            center = (x + w//2, y + h//2)
            mask_for_poisson = (fitted_mask > 128).astype(np.uint8) * 255
            
            # Only apply Poisson if we have a reasonable mask
            if np.sum(mask_for_poisson > 0) > 1000:
                blended_poisson = cv2.seamlessClone(
                    fitted_garment, person_region, mask_for_poisson, 
                    (w//2, h//2), cv2.NORMAL_CLONE
                )
                
                # Mix Poisson result with alpha blending
                final_region = (
                    0.7 * blended_region.astype(np.float32) +
                    0.3 * blended_poisson.astype(np.float32)
                ).astype(np.uint8)
            else:
                final_region = blended_region
                
        except:
            final_region = blended_region
        
        # Place back into result
        result_array[y:y+h, x:x+w] = final_region
        
        return result_array
    
    def _final_enhancement(self, result_img):
        """Final enhancement and quality improvement"""
        # Subtle sharpening
        result_img = result_img.filter(ImageFilter.UnsharpMask(radius=0.8, percent=102, threshold=1))
        
        # Very subtle contrast enhancement
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.02)
        
        # Minimal color enhancement
        enhancer = ImageEnhance.Color(result_img)
        result_img = enhancer.enhance(1.01)
        
        # Noise reduction (very subtle)
        result_array = np.array(result_img)
        denoised = cv2.bilateralFilter(result_array, 3, 10, 10)
        
        # Blend original and denoised
        final_array = (0.9 * result_array + 0.1 * denoised).astype(np.uint8)
        
        return Image.fromarray(final_array)

# Global instance
premium_tryon = PremiumVirtualTryOn()

def premium_virtual_try_on(person_img, garment_img):
    """Main function for premium virtual try-on"""
    return premium_tryon.premium_virtual_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Premium Virtual Try-On System")
    print("Maximum realism with seamless garment integration!")
    print("Use: premium_virtual_try_on(person_img, garment_img)")
