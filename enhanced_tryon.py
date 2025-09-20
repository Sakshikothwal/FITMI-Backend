#!/usr/bin/env python3
"""
Enhanced FITMI Virtual Try-On System
Provides advanced virtual try-on with perfect fitting for both upper and lower body garments
"""

import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from typing import Tuple, Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        self.logger = logger
        
    def detect_person_parts(self, image: Image.Image) -> Dict[str, Tuple[int, int, int, int]]:
        """
        Advanced person body part detection using image analysis
        Returns bounding boxes for head, upper_body, lower_body
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Convert to different color spaces for better analysis
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Create person silhouette using edge detection and contour analysis
        edges = cv2.Canny(gray, 30, 100)
        
        # Morphological operations to connect edges
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (main person)
            main_contour = max(contours, key=cv2.contourArea)
            x, y, w_cont, h_cont = cv2.boundingRect(main_contour)
            
            # Calculate body proportions based on standard human ratios
            # Head: top 12-15% of height
            head_height = int(h_cont * 0.13)
            head_bbox = [
                max(0, x + int(w_cont * 0.25)),
                max(0, y),
                min(w, x + int(w_cont * 0.75)),
                min(h, y + head_height)
            ]
            
            # Upper body: shoulders to waist (approximately 15-55% of height)
            upper_start = y + head_height
            upper_height = int(h_cont * 0.40)
            upper_bbox = [
                max(0, x - int(w_cont * 0.05)),
                max(0, upper_start),
                min(w, x + w_cont + int(w_cont * 0.05)),
                min(h, upper_start + upper_height)
            ]
            
            # Lower body: waist to feet (approximately 55-100% of height)
            lower_start = upper_start + upper_height - int(upper_height * 0.1)  # Small overlap
            lower_height = y + h_cont - lower_start
            lower_bbox = [
                max(0, x + int(w_cont * 0.1)),
                max(0, lower_start),
                min(w, x + w_cont - int(w_cont * 0.1)),
                min(h, y + h_cont)
            ]
            
        else:
            # Fallback proportions
            head_bbox = [int(w * 0.35), int(h * 0.05), int(w * 0.65), int(h * 0.20)]
            upper_bbox = [int(w * 0.25), int(h * 0.20), int(w * 0.75), int(h * 0.60)]
            lower_bbox = [int(w * 0.30), int(h * 0.55), int(w * 0.70), int(h * 0.95)]
        
        return {
            'head': head_bbox,
            'upper_body': upper_bbox,
            'lower_body': lower_bbox,
            'full_body': [x, y, x + w_cont, y + h_cont] if contours else [0, 0, w, h]
        }
    
    def advanced_garment_segmentation(self, garment_img: Image.Image) -> Image.Image:
        """
        Advanced garment segmentation with multiple background removal techniques
        """
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Method 1: Color-based background removal
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Remove white/light backgrounds
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))
        white_mask2 = cv2.inRange(lab, np.array([200, 120, 120]), np.array([255, 140, 140]))
        
        # Method 2: Edge-based segmentation
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find garment contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        garment_mask = np.zeros(gray.shape, dtype=np.uint8)
        if contours:
            # Fill the largest contour (garment)
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.fillPoly(garment_mask, [largest_contour], 255)
        
        # Method 3: Texture-based background detection
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        texture_diff = cv2.absdiff(gray, blur)
        _, texture_mask = cv2.threshold(texture_diff, 10, 255, cv2.THRESH_BINARY)
        
        # Combine all methods
        bg_mask = cv2.bitwise_or(white_mask1, white_mask2)
        
        # Refine using texture information
        final_garment_mask = cv2.bitwise_and(garment_mask, 255 - bg_mask)
        final_garment_mask = cv2.bitwise_or(final_garment_mask, texture_mask)
        
        # Clean up mask
        kernel = np.ones((7, 7), np.uint8)
        final_garment_mask = cv2.morphologyEx(final_garment_mask, cv2.MORPH_CLOSE, kernel)
        final_garment_mask = cv2.morphologyEx(final_garment_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes
        contours, _ = cv2.findContours(final_garment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cv2.fillPoly(final_garment_mask, [largest], 255)
        
        return Image.fromarray(final_garment_mask)
    
    def classify_garment_type(self, garment_img: Image.Image, garment_mask: Image.Image) -> str:
        """
        Automatically classify garment type based on shape analysis
        """
        mask_array = np.array(garment_mask)
        
        # Find garment contour
        contours, _ = cv2.findContours(mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return "upper"  # Default to upper
        
        main_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_contour)
        
        # Analyze aspect ratio and shape
        aspect_ratio = w / h
        
        # Analyze the shape distribution
        upper_half = mask_array[y:y+h//2, x:x+w]
        lower_half = mask_array[y+h//2:y+h, x:x+w]
        
        upper_pixels = np.sum(upper_half > 0)
        lower_pixels = np.sum(lower_half > 0)
        
        # Classification logic
        if aspect_ratio > 1.2:
            return "upper"  # Wide garments are usually tops
        elif aspect_ratio < 0.8 and h > w * 1.5:
            return "lower"  # Tall, narrow garments are usually pants/skirts
        elif upper_pixels > lower_pixels * 1.5:
            return "upper"  # More pixels in upper half
        elif lower_pixels > upper_pixels * 1.2:
            return "lower"  # More pixels in lower half
        else:
            return "dress"  # Full body coverage
    
    def intelligent_garment_fitting(self, garment_img: Image.Image, garment_mask: Image.Image, 
                                  target_region: Tuple[int, int, int, int], 
                                  garment_type: str) -> Image.Image:
        """
        Intelligent garment fitting with type-specific adjustments
        """
        garment_array = np.array(garment_img)
        mask_array = np.array(garment_mask) / 255.0
        
        # Apply mask to garment
        masked_garment = garment_array.copy()
        for c in range(3):
            masked_garment[:, :, c] = garment_array[:, :, c] * mask_array
        
        # Find actual garment bounds
        coords = cv2.findNonZero((mask_array * 255).astype(np.uint8))
        
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            
            # Extract garment with proper padding
            padding = max(5, min(gw, gh) // 20)
            gx = max(0, gx - padding)
            gy = max(0, gy - padding)
            gw = min(garment_array.shape[1] - gx, gw + 2*padding)
            gh = min(garment_array.shape[0] - gy, gh + 2*padding)
            
            extracted_garment = masked_garment[gy:gy+gh, gx:gx+gw]
        else:
            # Fallback extraction
            h, w = garment_array.shape[:2]
            extracted_garment = masked_garment[h//8:h*7//8, w//8:w*7//8]
        
        # Calculate target dimensions
        target_w = target_region[2] - target_region[0]
        target_h = target_region[3] - target_region[1]
        
        # Type-specific adjustments
        if garment_type == "upper":
            # For upper body garments, maintain shoulder width but adjust length
            fitted_garment = cv2.resize(extracted_garment, (target_w, target_h), 
                                      interpolation=cv2.INTER_LANCZOS4)
        elif garment_type == "lower":
            # For lower body garments, focus on waist and leg fitting
            # Slightly reduce width for better leg fit
            adjusted_w = int(target_w * 0.9)
            fitted_garment = cv2.resize(extracted_garment, (adjusted_w, target_h), 
                                      interpolation=cv2.INTER_LANCZOS4)
            # Center the garment
            centered_garment = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            x_offset = (target_w - adjusted_w) // 2
            centered_garment[:, x_offset:x_offset+adjusted_w] = fitted_garment
            fitted_garment = centered_garment
        else:  # dress or full body
            # Maintain proportions but fit to target
            fitted_garment = cv2.resize(extracted_garment, (target_w, target_h), 
                                      interpolation=cv2.INTER_LANCZOS4)
        
        return Image.fromarray(fitted_garment)
    
    def advanced_color_matching(self, garment_array: np.ndarray, 
                              person_region: np.ndarray) -> np.ndarray:
        """
        Advanced color matching to adapt garment to person's lighting
        """
        # Analyze person's skin tone and lighting
        person_mean_color = np.mean(person_region, axis=(0, 1))
        person_brightness = np.mean(person_mean_color)
        
        # Analyze garment colors
        garment_mean_color = np.mean(garment_array, axis=(0, 1))
        garment_brightness = np.mean(garment_mean_color)
        
        # Calculate adjustments
        if garment_brightness > 0:
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.6, 1.4)  # Reasonable limits
            
            # Apply brightness adjustment
            adjusted_garment = garment_array.astype(np.float32) * brightness_ratio
            
            # Color temperature matching
            person_color_temp = person_mean_color / (person_brightness + 1e-6)
            garment_color_temp = garment_mean_color / (garment_brightness + 1e-6)
            
            # Subtle color temperature adjustment
            temp_adjustment = person_color_temp / (garment_color_temp + 1e-6)
            temp_adjustment = np.clip(temp_adjustment, 0.9, 1.1)  # Subtle adjustment
            
            for c in range(3):
                adjusted_garment[:, :, c] *= temp_adjustment[c]
            
            return np.clip(adjusted_garment, 0, 255).astype(np.uint8)
        
        return garment_array
    
    def realistic_blending(self, person_img: Image.Image, fitted_garment: Image.Image, 
                          target_region: Tuple[int, int, int, int], 
                          garment_type: str) -> Image.Image:
        """
        Advanced realistic blending with shadows and lighting
        """
        person_array = np.array(person_img).astype(np.float32)
        garment_array = np.array(fitted_garment).astype(np.float32)
        
        x1, y1, x2, y2 = target_region
        
        # Get person region for color matching
        person_region = person_array[y1:y2, x1:x2]
        
        # Apply color matching
        garment_array = self.advanced_color_matching(garment_array, person_region)
        
        # Create sophisticated alpha mask
        garment_intensity = np.mean(garment_array, axis=2)
        alpha_base = (garment_intensity > 20).astype(np.float32)
        
        # Create depth-aware blending
        feather_size = max(5, min(x2-x1, y2-y1) // 30)
        
        # Distance transform for smooth edges
        if feather_size > 0:
            distance_transform = cv2.distanceTransform(
                alpha_base.astype(np.uint8), 
                cv2.DIST_L2, 
                5
            )
            alpha_mask = np.clip(distance_transform / feather_size, 0, 1)
        else:
            alpha_mask = alpha_base
        
        # Add realistic shadows based on garment type
        if garment_type == "upper":
            # Add subtle shadows around neckline and sleeves
            shadow_strength = 0.08
        elif garment_type == "lower":
            # Add shadows around waist and legs
            shadow_strength = 0.06
        else:
            # Dress - overall subtle shadow
            shadow_strength = 0.05
        
        # Create shadow mask
        shadow_kernel = np.ones((max(3, feather_size//2), max(3, feather_size//2)), np.uint8)
        shadow_mask = cv2.dilate(alpha_mask.astype(np.uint8), shadow_kernel) - alpha_mask
        shadow_mask = cv2.GaussianBlur(shadow_mask, (feather_size*2+1, feather_size*2+1), feather_size/2)
        
        # Apply realistic blending
        for c in range(3):
            # Apply shadow
            person_array[y1:y2, x1:x2, c] *= (1 - shadow_mask * shadow_strength)
            
            # Blend garment
            person_array[y1:y2, x1:x2, c] = (
                alpha_mask * garment_array[:, :, c] +
                (1 - alpha_mask) * person_array[y1:y2, x1:x2, c]
            )
        
        # Ensure values are in valid range
        person_array = np.clip(person_array, 0, 255)
        
        return Image.fromarray(person_array.astype(np.uint8))
    
    def post_process_result(self, result_img: Image.Image) -> Image.Image:
        """
        Advanced post-processing for photorealistic results
        """
        # Noise reduction while preserving details
        result_array = np.array(result_img).astype(np.float32)
        
        # Bilateral filter for noise reduction while preserving edges
        result_array = cv2.bilateralFilter(
            result_array.astype(np.uint8), d=5, sigmaColor=10, sigmaSpace=10
        ).astype(np.float32)
        
        # Convert back to PIL for further processing
        result_img = Image.fromarray(result_array.astype(np.uint8))
        
        # Subtle sharpening
        enhancer = ImageEnhance.Sharpness(result_img)
        result_img = enhancer.enhance(1.03)
        
        # Slight contrast enhancement
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.02)
        
        # Color saturation adjustment
        enhancer = ImageEnhance.Color(result_img)
        result_img = enhancer.enhance(1.01)
        
        return result_img
    
    def virtual_try_on(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """
        Main enhanced virtual try-on function
        """
        self.logger.info(f"Starting enhanced virtual try-on...")
        self.logger.info(f"Person image: {person_img.size}")
        self.logger.info(f"Garment image: {garment_img.size}")
        
        # Resize to standard size
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        try:
            # Step 1: Detect body parts
            self.logger.info("1. Detecting body parts...")
            body_parts = self.detect_person_parts(person_img)
            
            # Step 2: Segment garment
            self.logger.info("2. Segmenting garment...")
            garment_mask = self.advanced_garment_segmentation(garment_img)
            
            # Step 3: Classify garment type
            self.logger.info("3. Classifying garment type...")
            garment_type = self.classify_garment_type(garment_img, garment_mask)
            self.logger.info(f"Detected garment type: {garment_type}")
            
            # Step 4: Select appropriate body region
            if garment_type == "upper":
                target_region = body_parts['upper_body']
            elif garment_type == "lower":
                target_region = body_parts['lower_body']
            else:  # dress or full body
                # Combine upper and lower for full coverage
                upper = body_parts['upper_body']
                lower = body_parts['lower_body']
                target_region = [
                    min(upper[0], lower[0]),
                    upper[1],
                    max(upper[2], lower[2]),
                    lower[3]
                ]
            
            # Step 5: Fit garment intelligently
            self.logger.info(f"4. Fitting {garment_type} garment...")
            fitted_garment = self.intelligent_garment_fitting(
                garment_img, garment_mask, target_region, garment_type
            )
            
            # Step 6: Realistic blending
            self.logger.info("5. Applying realistic blending...")
            result_img = self.realistic_blending(
                person_img, fitted_garment, target_region, garment_type
            )
            
            # Step 7: Post-processing
            self.logger.info("6. Post-processing for realism...")
            result_img = self.post_process_result(result_img)
            
            self.logger.info("✅ Enhanced virtual try-on completed successfully!")
            return result_img
            
        except Exception as e:
            self.logger.error(f"❌ Error during processing: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img  # Return original on error

# Global instance
enhanced_tryon = EnhancedVirtualTryOn()

def enhanced_virtual_try_on(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """Main function for enhanced virtual try-on"""
    return enhanced_tryon.virtual_try_on(person_img, garment_img)

if __name__ == "__main__":
    print("Enhanced FITMI Virtual Try-On System")
    print("This module provides advanced virtual try-on capabilities")
    print("Import and use: enhanced_virtual_try_on(person_img, garment_img)")
