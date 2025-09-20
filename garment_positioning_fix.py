#!/usr/bin/env python3
"""
GARMENT POSITIONING FIX
=======================
This addresses the specific issue where garments appear as weird overlays
instead of properly fitting on the person's body.
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import logging
from typing import Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GarmentPositioningFix:
    def __init__(self):
        self.target_size = (768, 1024)
    
    def advanced_garment_extraction(self, garment_img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advanced garment extraction that handles complex backgrounds better
        """
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Convert to different color spaces for better analysis
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Method 1: Improved white/light background removal
        # More aggressive background removal for better garment extraction
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))
        white_mask2 = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 50, 255]))
        white_mask = cv2.bitwise_or(white_mask1, white_mask2)
        
        # Method 2: Edge-based garment detection (more sensitive)
        edges = cv2.Canny(gray, 20, 60)  # Lower thresholds for better edge detection
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        # Method 3: Texture-based foreground detection
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        texture_diff = cv2.absdiff(gray, blur)
        _, texture_mask = cv2.threshold(texture_diff, 8, 255, cv2.THRESH_BINARY)
        
        # Method 4: Color-based clustering (improved)
        pixel_data = garment_array.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
        
        try:
            # Use more clusters for better separation
            k = min(6, max(2, len(np.unique(pixel_data.view([('', pixel_data.dtype)] * pixel_data.shape[1]))) // 1000))
            _, labels, centers = cv2.kmeans(pixel_data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            labels = labels.reshape((h, w))
            
            # Find background clusters (multiple edge sampling)
            edge_samples = []
            edge_samples.extend(labels[0, :])  # Top
            edge_samples.extend(labels[-1, :])  # Bottom
            edge_samples.extend(labels[:, 0])  # Left
            edge_samples.extend(labels[:, -1])  # Right
            # Sample corners more heavily
            edge_samples.extend(labels[:10, :10].flatten())  # Top-left corner
            edge_samples.extend(labels[-10:, :10].flatten())  # Bottom-left corner
            edge_samples.extend(labels[:10, -10:].flatten())  # Top-right corner
            edge_samples.extend(labels[-10:, -10:].flatten())  # Bottom-right corner
            
            # Find most common background cluster
            if len(edge_samples) > 0:
                bg_cluster = np.bincount(edge_samples).argmax()
                cluster_bg_mask = (labels == bg_cluster).astype(np.uint8) * 255
            else:
                cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
        except:
            cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Method 5: Gradient-based edge enhancement
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        _, gradient_mask = cv2.threshold(gradient_magnitude, 15, 255, cv2.THRESH_BINARY)
        gradient_mask = gradient_mask.astype(np.uint8)
        
        # Combine all background detection methods
        combined_bg = cv2.bitwise_or(white_mask, cluster_bg_mask)
        
        # Garment mask is inverse of background
        garment_mask = 255 - combined_bg
        
        # Enhance with edge and texture information
        garment_mask = cv2.bitwise_or(garment_mask, texture_mask)
        garment_mask = cv2.bitwise_or(garment_mask, edges)
        garment_mask = cv2.bitwise_or(garment_mask, gradient_mask)
        
        # Aggressive morphological cleaning
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # Close gaps
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel_large, iterations=3)
        # Remove noise
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        # Fill holes
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel_medium, iterations=2)
        
        # Keep only the largest connected component
        num_labels, labels = cv2.connectedComponents(garment_mask)
        if num_labels > 1:
            component_sizes = np.bincount(labels.ravel())[1:]
            if len(component_sizes) > 0:
                largest_component = np.argmax(component_sizes) + 1
                garment_mask = (labels == largest_component).astype(np.uint8) * 255
        
        # Apply mask to extract clean garment
        mask_3d = np.stack([garment_mask / 255.0] * 3, axis=2)
        clean_garment = (garment_array * mask_3d).astype(np.uint8)
        
        return clean_garment, garment_mask
    
    def detect_person_upper_body_precise(self, person_img: Image.Image) -> Tuple[int, int, int, int]:
        """
        Precise upper body detection for better garment positioning
        """
        person_array = np.array(person_img)
        h, w = person_array.shape[:2]
        
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(person_array, cv2.COLOR_RGB2GRAY)
        
        # Edge detection with multiple scales
        edges1 = cv2.Canny(gray, 30, 90)
        edges2 = cv2.Canny(gray, 50, 150)
        edges = cv2.bitwise_or(edges1, edges2)
        
        # Morphological operations to connect body edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the best person contour
            best_contour = None
            best_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                x, y, cw, ch = cv2.boundingRect(contour)
                
                # Score based on human characteristics
                size_score = min(area / (w * h), 1.0)
                center_score = 1.0 - abs((x + cw/2) - w/2) / (w/2)
                aspect_score = min(ch/cw, 3.0) if cw > 0 else 0
                
                total_score = size_score * 0.5 + center_score * 0.3 + aspect_score * 0.2
                
                if total_score > best_score and area > w * h * 0.05:
                    best_score = total_score
                    best_contour = contour
            
            if best_contour is not None:
                x, y, cw, ch = cv2.boundingRect(best_contour)
                
                # Calculate precise upper body region
                # Head region: top 15% of person
                head_height = int(ch * 0.15)
                # Upper body: from neck to waist (15% to 60% of height)
                upper_start_y = y + head_height
                upper_height = int(ch * 0.45)  # 45% of total height for upper body
                
                # Adjust width for shoulders (slightly wider than detected)
                shoulder_padding = int(cw * 0.05)
                
                upper_body_region = (
                    max(0, x - shoulder_padding),  # x1 - left
                    max(0, upper_start_y),         # y1 - top
                    min(w, x + cw + shoulder_padding),  # x2 - right
                    min(h, upper_start_y + upper_height)  # y2 - bottom
                )
                
                logger.info(f"Detected precise upper body: {upper_body_region}")
                return upper_body_region
        
        # Fallback region if detection fails
        fallback_region = (
            int(w * 0.25),  # x1
            int(h * 0.20),  # y1
            int(w * 0.75),  # x2
            int(h * 0.65)   # y2
        )
        logger.info(f"Using fallback upper body region: {fallback_region}")
        return fallback_region
    
    def fit_garment_precisely(self, clean_garment: np.ndarray, garment_mask: np.ndarray, 
                            target_region: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Precisely fit garment to the target body region
        """
        # Find actual garment bounds within the mask
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            
            # Extract garment with padding
            padding = max(10, min(gw, gh) // 15)
            gx_start = max(0, gx - padding)
            gy_start = max(0, gy - padding)
            gx_end = min(clean_garment.shape[1], gx + gw + padding)
            gy_end = min(clean_garment.shape[0], gy + gh + padding)
            
            extracted_garment = clean_garment[gy_start:gy_end, gx_start:gx_end]
            extracted_mask = garment_mask[gy_start:gy_end, gx_start:gx_end]
        else:
            # Fallback to center portion
            h, w = clean_garment.shape[:2]
            extracted_garment = clean_garment[h//6:h*5//6, w//6:w*5//6]
            extracted_mask = garment_mask[h//6:h*5//6, w//6:w*5//6]
        
        # Calculate target dimensions
        target_w = target_region[2] - target_region[0]
        target_h = target_region[3] - target_region[1]
        
        # Calculate scaling to maintain aspect ratio while fitting
        garment_h, garment_w = extracted_garment.shape[:2]
        if garment_h > 0 and garment_w > 0:
            scale_w = target_w / garment_w
            scale_h = target_h / garment_h
            
            # Use the smaller scale to ensure garment fits within target
            scale = min(scale_w, scale_h) * 0.9  # 90% to leave some margin
            
            fitted_w = int(garment_w * scale)
            fitted_h = int(garment_h * scale)
        else:
            fitted_w = target_w
            fitted_h = target_h
        
        # Resize garment and mask
        fitted_garment = cv2.resize(extracted_garment, (fitted_w, fitted_h), 
                                  interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(extracted_mask, (fitted_w, fitted_h), 
                               interpolation=cv2.INTER_LANCZOS4)
        
        # Create final positioned garment
        final_garment = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        final_mask = np.zeros((target_h, target_w), dtype=np.uint8)
        
        # Center the garment in the target region
        x_offset = (target_w - fitted_w) // 2
        y_offset = 0  # Start from top for upper body garments
        
        # Ensure we don't exceed boundaries
        x_end = min(target_w, x_offset + fitted_w)
        y_end = min(target_h, y_offset + fitted_h)
        
        # Place the garment
        final_garment[y_offset:y_end, x_offset:x_end] = fitted_garment[:y_end-y_offset, :x_end-x_offset]
        final_mask[y_offset:y_end, x_offset:x_end] = fitted_mask[:y_end-y_offset, :x_end-x_offset]
        
        return final_garment, final_mask
    
    def blend_garment_naturally(self, person_img: Image.Image, fitted_garment: np.ndarray, 
                              fitted_mask: np.ndarray, target_region: Tuple[int, int, int, int]) -> Image.Image:
        """
        Blend garment naturally with the person image
        """
        person_array = np.array(person_img).copy().astype(np.float32)
        x1, y1, x2, y2 = target_region
        
        # Create alpha mask with smooth edges
        alpha = fitted_mask.astype(np.float32) / 255.0
        
        # Apply feathering for smooth edges
        feather_size = max(5, min(x2-x1, y2-y1) // 30)
        if feather_size > 0:
            alpha = cv2.GaussianBlur(alpha, (feather_size*2+1, feather_size*2+1), feather_size/3)
        
        # Ensure alpha is in valid range
        alpha = np.clip(alpha, 0, 1)
        if len(alpha.shape) == 2:
            alpha = np.stack([alpha] * 3, axis=2)
        
        # Color match the garment to the person's lighting
        person_region = person_array[y1:y2, x1:x2]
        person_brightness = np.mean(person_region)
        garment_brightness = np.mean(fitted_garment[fitted_garment.sum(axis=2) > 0])
        
        if garment_brightness > 0:
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.8, 1.3)
            fitted_garment = (fitted_garment.astype(np.float32) * brightness_ratio).astype(np.uint8)
        
        # Apply the garment with alpha blending
        fitted_garment_float = fitted_garment.astype(np.float32)
        
        for c in range(3):
            person_array[y1:y2, x1:x2, c] = (
                alpha[:, :, c] * fitted_garment_float[:, :, c] +
                (1 - alpha[:, :, c]) * person_array[y1:y2, x1:x2, c]
            )
        
        # Ensure values are in valid range
        person_array = np.clip(person_array, 0, 255)
        
        return Image.fromarray(person_array.astype(np.uint8))
    
    def process_garment_fix(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """
        Main processing function for the garment positioning fix
        """
        logger.info("🔧 Starting Garment Positioning Fix...")
        
        # Resize images for processing
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        try:
            # Step 1: Advanced garment extraction
            logger.info("Step 1: Advanced garment extraction...")
            clean_garment, garment_mask = self.advanced_garment_extraction(garment_img)
            
            # Step 2: Detect person's upper body precisely
            logger.info("Step 2: Precise upper body detection...")
            upper_body_region = self.detect_person_upper_body_precise(person_img)
            
            # Step 3: Fit garment precisely to body
            logger.info("Step 3: Precise garment fitting...")
            fitted_garment, fitted_mask = self.fit_garment_precisely(
                clean_garment, garment_mask, upper_body_region
            )
            
            # Step 4: Blend naturally
            logger.info("Step 4: Natural blending...")
            result = self.blend_garment_naturally(
                person_img, fitted_garment, fitted_mask, upper_body_region
            )
            
            logger.info("🎉 Garment positioning fix completed!")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in garment positioning fix: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img

# Global instance
garment_fix_system = GarmentPositioningFix()

def garment_positioning_fix(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """
    Main function for garment positioning fix
    
    Args:
        person_img: PIL Image of the person
        garment_img: PIL Image of the garment
    
    Returns:
        PIL Image: Result with properly positioned garment
    """
    return garment_fix_system.process_garment_fix(person_img, garment_img)

if __name__ == "__main__":
    print("🔧 GARMENT POSITIONING FIX")
    print("Addresses issues with garment overlays and poor positioning")
