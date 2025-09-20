#!/usr/bin/env python3
"""
Direct Virtual Try-On System
This system aggressively replaces the person's garment with the new one
"""

import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from typing import Tuple, Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DirectVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        self.logger = logger
        
    def aggressive_body_detection(self, image: Image.Image) -> Dict[str, Tuple[int, int, int, int]]:
        """
        Aggressive body part detection that finds exact clothing regions to replace
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Find person silhouette using multiple methods
        # Method 1: Edge detection
        edges = cv2.Canny(gray, 20, 60)
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Method 2: Color segmentation to find clothing regions
        # Look for consistent color regions that likely represent clothing
        mean_color = np.mean(img_array.reshape(-1, 3), axis=0)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get the main person contour
            main_contour = max(contours, key=cv2.contourArea)
            x, y, w_cont, h_cont = cv2.boundingRect(main_contour)
            
            # Define body regions more aggressively
            # Head region (skip this)
            head_height = int(h_cont * 0.15)
            
            # Upper body region (shoulders to waist) - AGGRESSIVE
            upper_start = y + head_height
            upper_height = int(h_cont * 0.45)  # Larger region
            upper_bbox = [
                max(0, x - int(w_cont * 0.1)),  # Wider
                max(0, upper_start),
                min(w, x + w_cont + int(w_cont * 0.1)),
                min(h, upper_start + upper_height)
            ]
            
            # Lower body region (waist to ankles) - AGGRESSIVE
            lower_start = upper_start + int(upper_height * 0.8)  # Overlap more
            lower_height = y + h_cont - lower_start
            lower_bbox = [
                max(0, x + int(w_cont * 0.05)),  # Slightly narrower than upper
                max(0, lower_start),
                min(w, x + w_cont - int(w_cont * 0.05)),
                min(h, y + h_cont - int(h_cont * 0.05))  # Don't go to feet
            ]
            
        else:
            # Fallback with aggressive regions
            upper_bbox = [int(w * 0.2), int(h * 0.15), int(w * 0.8), int(h * 0.65)]
            lower_bbox = [int(w * 0.25), int(h * 0.55), int(w * 0.75), int(h * 0.95)]
        
        return {
            'upper_body': upper_bbox,
            'lower_body': lower_bbox,
            'full_body': [x, y, x + w_cont, y + h_cont] if contours else [0, 0, w, h]
        }
    
    def extract_clean_garment(self, garment_img: Image.Image) -> Tuple[Image.Image, Image.Image]:
        """
        Extract garment with very clean background removal
        Returns: (clean_garment_image, garment_mask)
        """
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Multiple background removal strategies
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Strategy 1: Remove white/light backgrounds (most common)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 220]), np.array([180, 25, 255]))
        
        # Strategy 2: Remove uniform colors (solid backgrounds)
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 10)
        
        # Strategy 3: Edge-based garment detection
        edges = cv2.Canny(gray, 30, 100)
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find garment contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create garment mask
        garment_mask = np.zeros(gray.shape, dtype=np.uint8)
        if contours:
            # Fill all significant contours
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Filter small noise
                    cv2.fillPoly(garment_mask, [contour], 255)
        
        # Combine background removal strategies
        background_mask = cv2.bitwise_or(white_mask, uniform_mask)
        
        # Final garment mask (remove background)
        final_mask = cv2.bitwise_and(garment_mask, 255 - background_mask)
        
        # Clean up mask aggressively
        kernel = np.ones((5, 5), np.uint8)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
        
        # Fill holes in the mask
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.fillPoly(final_mask, [largest_contour], 255)
        
        # Apply mask to create clean garment
        clean_garment = garment_array.copy()
        mask_3channel = np.stack([final_mask/255] * 3, axis=-1)
        clean_garment = (clean_garment * mask_3channel).astype(np.uint8)
        
        return Image.fromarray(clean_garment), Image.fromarray(final_mask)
    
    def classify_garment_aggressively(self, garment_img: Image.Image, garment_mask: Image.Image) -> str:
        """
        Classify garment type more aggressively - FIXED to properly identify shirts
        """
        mask_array = np.array(garment_mask)
        
        # Find garment dimensions
        contours, _ = cv2.findContours(mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return "upper"  # Default to upper
        
        main_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(main_contour)
        
        aspect_ratio = w / h
        
        self.logger.info(f"Garment dimensions: w={w}, h={h}, aspect_ratio={aspect_ratio:.2f}")
        
        # FIXED classification logic
        # Most t-shirts and shirts are wider than they are tall, or close to square
        if aspect_ratio >= 0.7:  # Wide or square-ish = shirt/top
            return "upper"
        elif aspect_ratio < 0.4 and h > w * 2:  # Very tall and narrow = pants
            return "lower"
        elif h > w * 2.5:  # Extremely tall = dress
            return "dress"
        else:
            # For ambiguous cases, analyze where the garment mass is concentrated
            center_y = y + h // 2
            image_height = mask_array.shape[0]
            
            # If garment center is in upper half of image, it's likely an upper garment
            if center_y < image_height * 0.6:
                return "upper"
            else:
                return "lower"
            
        # Safety fallback - always default to upper for ambiguous cases
        return "upper"
    
    def aggressive_garment_placement(self, garment_img: Image.Image, garment_mask: Image.Image,
                                   target_bbox: Tuple[int, int, int, int], 
                                   garment_type: str) -> Image.Image:
        """
        Aggressively place garment in target region
        """
        # Extract clean garment
        garment_array = np.array(garment_img)
        mask_array = np.array(garment_mask)
        
        # Find garment bounds
        coords = cv2.findNonZero(mask_array)
        if coords is None:
            return garment_img
        
        gx, gy, gw, gh = cv2.boundingRect(coords)
        
        # Extract garment with padding
        padding = 10
        gx = max(0, gx - padding)
        gy = max(0, gy - padding)
        gw = min(garment_array.shape[1] - gx, gw + 2*padding)
        gh = min(garment_array.shape[0] - gy, gh + 2*padding)
        
        cropped_garment = garment_array[gy:gy+gh, gx:gx+gw]
        cropped_mask = mask_array[gy:gy+gh, gx:gx+gw]
        
        # Target dimensions
        target_w = target_bbox[2] - target_bbox[0]
        target_h = target_bbox[3] - target_bbox[1]
        
        # Resize garment to fit target exactly
        resized_garment = cv2.resize(cropped_garment, (target_w, target_h), 
                                   interpolation=cv2.INTER_LANCZOS4)
        resized_mask = cv2.resize(cropped_mask, (target_w, target_h), 
                                interpolation=cv2.INTER_LANCZOS4)
        
        return Image.fromarray(resized_garment), Image.fromarray(resized_mask)
    
    def aggressive_replacement_blending(self, person_img: Image.Image, 
                                      fitted_garment: Image.Image, 
                                      fitted_mask: Image.Image,
                                      target_bbox: Tuple[int, int, int, int],
                                      garment_type: str) -> Image.Image:
        """
        Aggressively replace person's clothing with new garment
        """
        person_array = np.array(person_img).copy()
        garment_array = np.array(fitted_garment)
        mask_array = np.array(fitted_mask) / 255.0
        
        x1, y1, x2, y2 = target_bbox
        
        # AGGRESSIVE REPLACEMENT - don't blend, just replace!
        # Create strong alpha mask
        alpha_mask = (mask_array > 0.3).astype(np.float32)  # Strong threshold
        
        # Smooth only the very edges
        edge_smooth = 3
        alpha_mask = cv2.GaussianBlur(alpha_mask, (edge_smooth*2+1, edge_smooth*2+1), edge_smooth/2)
        
        # For upper body garments, be more aggressive
        if garment_type == "upper":
            alpha_mask = np.clip(alpha_mask * 1.2, 0, 1)  # Boost alpha
        
        # DIRECT REPLACEMENT
        for c in range(3):
            # Where there's garment, replace completely
            strong_mask = alpha_mask > 0.5
            person_array[y1:y2, x1:x2, c][strong_mask] = garment_array[:, :, c][strong_mask]
            
            # Blend only at edges
            edge_mask = (alpha_mask > 0.1) & (alpha_mask <= 0.5)
            person_array[y1:y2, x1:x2, c][edge_mask] = (
                alpha_mask[edge_mask] * garment_array[:, :, c][edge_mask] +
                (1 - alpha_mask[edge_mask]) * person_array[y1:y2, x1:x2, c][edge_mask]
            ).astype(np.uint8)
        
        return Image.fromarray(person_array)
    
    def direct_virtual_tryon(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """
        Main direct virtual try-on function - AGGRESSIVELY replaces garments
        """
        self.logger.info("Starting DIRECT virtual try-on (aggressive replacement)...")
        
        # Resize to standard size
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        try:
            # Step 1: Detect body regions aggressively
            self.logger.info("1. Aggressively detecting body regions...")
            body_regions = self.aggressive_body_detection(person_img)
            
            # Step 2: Extract clean garment
            self.logger.info("2. Extracting clean garment...")
            clean_garment, garment_mask = self.extract_clean_garment(garment_img)
            
            # Step 3: Classify garment type
            self.logger.info("3. Classifying garment type...")
            garment_type = self.classify_garment_aggressively(clean_garment, garment_mask)
            self.logger.info(f"Detected garment type: {garment_type}")
            
            # Step 4: Choose target region
            if garment_type == "upper":
                target_region = body_regions['upper_body']
            elif garment_type == "lower":
                target_region = body_regions['lower_body']
            else:  # dress - use larger region
                upper = body_regions['upper_body']
                lower = body_regions['lower_body']
                target_region = [upper[0], upper[1], upper[2], lower[3]]
            
            # Step 5: Fit garment aggressively
            self.logger.info(f"4. Aggressively fitting {garment_type} garment...")
            fitted_garment, fitted_mask = self.aggressive_garment_placement(
                clean_garment, garment_mask, target_region, garment_type
            )
            
            # Step 6: AGGRESSIVE REPLACEMENT
            self.logger.info("5. AGGRESSIVELY replacing garment...")
            result_img = self.aggressive_replacement_blending(
                person_img, fitted_garment, fitted_mask, target_region, garment_type
            )
            
            # Step 7: Final touch-up
            self.logger.info("6. Final touch-up...")
            # Light enhancement only
            enhancer = ImageEnhance.Sharpness(result_img)
            result_img = enhancer.enhance(1.02)
            
            self.logger.info("✅ DIRECT virtual try-on completed - garment REPLACED!")
            return result_img
            
        except Exception as e:
            self.logger.error(f"❌ Direct try-on failed: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img

# Global instance
direct_tryon = DirectVirtualTryOn()

def direct_virtual_try_on(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """Main function for direct aggressive virtual try-on"""
    return direct_tryon.direct_virtual_tryon(person_img, garment_img)

if __name__ == "__main__":
    print("Direct Virtual Try-On System")
    print("This system AGGRESSIVELY replaces garments")
    print("Use: direct_virtual_try_on(person_img, garment_img)")
