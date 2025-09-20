#!/usr/bin/env python3
"""
PRECISE GARMENT FITTER - BACKEND ONLY
=====================================
Pure backend solution for proper garment-to-body positioning
Fixes alignment issues without any frontend dependencies
"""

import cv2
import numpy as np
from PIL import Image
import logging
from typing import Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PreciseGarmentFitter:
    """
    Backend-only precise garment fitting system
    Focuses solely on proper garment positioning on human body
    """
    
    def __init__(self, target_size: Tuple[int, int] = (768, 1024)):
        self.target_size = target_size
        logger.info("🔧 Precise Garment Fitter initialized for backend processing")
    
    def extract_garment(self, garment_img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract garment from background using improved detection methods
        Focus on getting clean garment without background artifacts
        """
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        
        # Method 1: Aggressive white/light background removal
        # More aggressive thresholds for cleaner extraction
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 220]), np.array([180, 25, 255]))
        white_mask2 = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 40, 255]))
        white_mask3 = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
        background_mask = cv2.bitwise_or(cv2.bitwise_or(white_mask1, white_mask2), white_mask3)
        
        # Method 2: Color clustering for better background separation
        try:
            # Reshape for clustering
            pixels = garment_array.reshape((-1, 3)).astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
            
            # Use 4 clusters to separate background from garment
            k = 4
            _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
            labels = labels.reshape((h, w))
            
            # Sample edges heavily to identify background clusters
            edge_samples = []
            edge_width = max(10, min(w, h) // 20)
            edge_samples.extend(labels[:edge_width, :].flatten())  # Top edge
            edge_samples.extend(labels[-edge_width:, :].flatten()) # Bottom edge  
            edge_samples.extend(labels[:, :edge_width].flatten())  # Left edge
            edge_samples.extend(labels[:, -edge_width:].flatten()) # Right edge
            
            # Find most common background clusters
            if len(edge_samples) > 0:
                unique, counts = np.unique(edge_samples, return_counts=True)
                # Get top 2 most common clusters as potential backgrounds
                bg_clusters = unique[np.argsort(-counts)[:2]]
                
                cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
                for bg_cluster in bg_clusters:
                    cluster_bg_mask += (labels == bg_cluster).astype(np.uint8) * 255
                cluster_bg_mask = np.clip(cluster_bg_mask, 0, 255)
            else:
                cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
                
        except Exception as e:
            logger.warning(f"Clustering failed: {e}")
            cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Method 3: Edge enhancement for garment boundaries
        edges = cv2.Canny(gray, 20, 60)  # Lower thresholds for more detail
        kernel_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges = cv2.dilate(edges, kernel_edge, iterations=1)
        
        # Method 4: Texture-based foreground detection
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        texture_diff = cv2.absdiff(gray, blur)
        _, texture_mask = cv2.threshold(texture_diff, 5, 255, cv2.THRESH_BINARY)
        
        # Combine all background detection methods
        final_bg_mask = cv2.bitwise_or(background_mask, cluster_bg_mask)
        
        # Create initial garment mask (inverse of background)
        garment_mask = 255 - final_bg_mask
        
        # Enhance with edges and texture
        garment_mask = cv2.bitwise_or(garment_mask, edges)
        garment_mask = cv2.bitwise_or(garment_mask, texture_mask)
        
        # More aggressive morphological operations for cleaner mask
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        
        # Close small gaps
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel_medium)
        # Remove small noise
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel_small)
        # Fill remaining holes
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel_large)
        
        # Keep only the largest connected component
        num_labels, labels = cv2.connectedComponents(garment_mask)
        if num_labels > 1:
            component_sizes = np.bincount(labels.ravel())[1:]
            if len(component_sizes) > 0:
                largest_component = np.argmax(component_sizes) + 1
                garment_mask = (labels == largest_component).astype(np.uint8) * 255
        
        # Create cleaner garment extraction
        # Use a softer mask application for better quality
        mask_3d = np.stack([garment_mask / 255.0] * 3, axis=2)
        clean_garment = (garment_array.astype(np.float32) * mask_3d).astype(np.uint8)
        
        logger.info(f"✅ Garment extracted with mask area: {cv2.countNonZero(garment_mask)} pixels")
        return clean_garment, garment_mask
    
    def detect_body_region(self, person_img: Image.Image) -> Tuple[int, int, int, int]:
        """
        Detect upper body region for garment placement
        Returns (x1, y1, x2, y2) coordinates
        """
        person_array = np.array(person_img)
        h, w = person_array.shape[:2]
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(person_array, cv2.COLOR_RGB2GRAY)
        
        # Multi-scale edge detection
        edges1 = cv2.Canny(gray, 40, 100)
        edges2 = cv2.Canny(gray, 60, 150)
        edges = cv2.bitwise_or(edges1, edges2)
        
        # Connect body parts
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Score contours based on human body characteristics
            best_contour = None
            best_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                x, y, cw, ch = cv2.boundingRect(contour)
                
                # Skip very small areas
                if area < w * h * 0.02:
                    continue
                
                # Human body scoring
                size_score = min(area / (w * h), 0.8)  # Body should take reasonable space
                center_score = 1.0 - abs((x + cw/2) - w/2) / (w/2)  # Should be centered
                aspect_score = min(ch/cw, 2.5) / 2.5 if cw > 0 else 0  # Humans are taller than wide
                position_score = 1.0 - y / h  # Prefer bodies starting from top
                
                total_score = (size_score * 0.4 + center_score * 0.3 + 
                             aspect_score * 0.2 + position_score * 0.1)
                
                if total_score > best_score:
                    best_score = total_score
                    best_contour = contour
            
            if best_contour is not None:
                x, y, cw, ch = cv2.boundingRect(best_contour)
                
                # Calculate upper body region (chest/torso area)
                head_region = int(ch * 0.12)  # Skip head (12% from top)
                upper_body_start = y + head_region
                upper_body_height = int(ch * 0.50)  # 50% of body height for upper body
                
                # Add shoulder width padding
                shoulder_padding = int(cw * 0.08)
                
                body_region = (
                    max(0, x - shoulder_padding),  # x1
                    max(0, upper_body_start),      # y1
                    min(w, x + cw + shoulder_padding),  # x2
                    min(h, upper_body_start + upper_body_height)  # y2
                )
                
                logger.info(f"✅ Body region detected: {body_region} (score: {best_score:.3f})")
                return body_region
        
        # Fallback region if body detection fails
        fallback = (
            int(w * 0.20),  # x1 - left margin
            int(h * 0.15),  # y1 - top margin (skip head)
            int(w * 0.80),  # x2 - right margin
            int(h * 0.60)   # y2 - upper body end
        )
        
        logger.info(f"⚠️ Using fallback body region: {fallback}")
        return fallback
    
    def fit_garment_to_body(self, garment_array: np.ndarray, garment_mask: np.ndarray, 
                           body_region: Tuple[int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit garment properly to the detected body region with improved sizing
        """
        # Find actual garment boundaries within the mask
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            
            # Extract only the garment region (tighter crop)
            cropped_garment = garment_array[gy:gy+gh, gx:gx+gw]
            cropped_mask = garment_mask[gy:gy+gh, gx:gx+gw]
        else:
            # Fallback: use center 60% of garment
            h, w = garment_array.shape[:2]
            start_y, start_x = int(h * 0.2), int(w * 0.2)
            end_y, end_x = int(h * 0.8), int(w * 0.8)
            cropped_garment = garment_array[start_y:end_y, start_x:end_x]
            cropped_mask = garment_mask[start_y:end_y, start_x:end_x]
        
        # Calculate target dimensions from body region
        body_width = body_region[2] - body_region[0]
        body_height = body_region[3] - body_region[1]
        
        # Get garment dimensions
        garment_height, garment_width = cropped_garment.shape[:2]
        
        if garment_height > 0 and garment_width > 0:
            # More conservative scaling to avoid oversized overlay effect
            width_scale = body_width / garment_width
            height_scale = body_height / garment_height
            
            # Use smaller scale and reduce further to avoid overlay look
            scale = min(width_scale, height_scale) * 0.65  # Reduced from 85% to 65%
            
            fitted_width = int(garment_width * scale)
            fitted_height = int(garment_height * scale)
            
            # Ensure minimum reasonable size
            min_size = min(body_width, body_height) // 6
            fitted_width = max(fitted_width, min_size)
            fitted_height = max(fitted_height, min_size)
            
        else:
            # Fallback dimensions - much smaller to avoid overlay
            fitted_width = body_width // 2
            fitted_height = body_height // 2
        
        # Resize garment and mask with anti-aliasing
        fitted_garment = cv2.resize(cropped_garment, (fitted_width, fitted_height), 
                                  interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(cropped_mask, (fitted_width, fitted_height), 
                               interpolation=cv2.INTER_LANCZOS4)
        
        # Apply additional mask smoothing to reduce hard edges
        kernel_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fitted_mask = cv2.morphologyEx(fitted_mask, cv2.MORPH_ERODE, kernel_smooth, iterations=1)
        
        # Create positioned garment within body region
        positioned_garment = np.zeros((body_height, body_width, 3), dtype=np.uint8)
        positioned_mask = np.zeros((body_height, body_width), dtype=np.uint8)
        
        # Center horizontally, position slightly lower than top for better placement
        x_offset = (body_width - fitted_width) // 2
        y_offset = body_height // 8  # Start 1/8 down from top instead of at top
        
        # Ensure we don't exceed boundaries
        x_end = min(body_width, x_offset + fitted_width)
        y_end = min(body_height, y_offset + fitted_height)
        
        # Place garment
        if y_offset >= 0 and x_offset >= 0:
            positioned_garment[y_offset:y_end, x_offset:x_end] = fitted_garment[:y_end-y_offset, :x_end-x_offset]
            positioned_mask[y_offset:y_end, x_offset:x_end] = fitted_mask[:y_end-y_offset, :x_end-x_offset]
        
        logger.info(f"✅ Garment fitted to size: {fitted_width}x{fitted_height} at offset ({x_offset}, {y_offset})")
        return positioned_garment, positioned_mask
    
    def blend_with_person(self, person_img: Image.Image, fitted_garment: np.ndarray, 
                         fitted_mask: np.ndarray, body_region: Tuple[int, int, int, int]) -> Image.Image:
        """
        Blend the fitted garment naturally with the person image
        """
        person_array = np.array(person_img).copy().astype(np.float32)
        x1, y1, x2, y2 = body_region
        
        # Create smooth alpha mask
        alpha = fitted_mask.astype(np.float32) / 255.0
        
        # Apply edge smoothing for natural blending
        edge_blur_size = max(3, min(x2-x1, y2-y1) // 40)
        if edge_blur_size > 0:
            # Ensure odd kernel size
            if edge_blur_size % 2 == 0:
                edge_blur_size += 1
            alpha = cv2.GaussianBlur(alpha, (edge_blur_size, edge_blur_size), edge_blur_size/3)
        
        # Ensure alpha is in valid range
        alpha = np.clip(alpha, 0, 1)
        
        # Expand alpha to 3 channels
        alpha_3d = np.stack([alpha] * 3, axis=2)
        
        # Simple brightness matching
        person_region = person_array[y1:y2, x1:x2]
        if person_region.size > 0 and fitted_garment.sum() > 0:
            person_brightness = np.mean(person_region)
            garment_brightness = np.mean(fitted_garment[fitted_garment.sum(axis=2) > 0])
            
            if garment_brightness > 0:
                brightness_ratio = person_brightness / garment_brightness
                brightness_ratio = np.clip(brightness_ratio, 0.7, 1.4)  # Reasonable range
                fitted_garment = (fitted_garment.astype(np.float32) * brightness_ratio)
        
        # Apply blending
        fitted_garment = fitted_garment.astype(np.float32)
        
        # Blend each color channel
        person_array[y1:y2, x1:x2] = (
            alpha_3d * fitted_garment + 
            (1 - alpha_3d) * person_array[y1:y2, x1:x2]
        )
        
        # Ensure valid pixel values
        person_array = np.clip(person_array, 0, 255)
        
        logger.info("✅ Garment blended successfully with person")
        return Image.fromarray(person_array.astype(np.uint8))
    
    def process(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """
        Main processing pipeline - fits garment precisely on person
        """
        logger.info("🚀 Starting precise garment fitting process")
        
        try:
            # Resize images for consistent processing
            person_resized = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
            garment_resized = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
            
            # Step 1: Extract garment from background
            logger.info("Step 1: Extracting garment from background")
            clean_garment, garment_mask = self.extract_garment(garment_resized)
            
            # Step 2: Detect body region for placement
            logger.info("Step 2: Detecting body region")
            body_region = self.detect_body_region(person_resized)
            
            # Step 3: Fit garment to body proportions
            logger.info("Step 3: Fitting garment to body")
            fitted_garment, fitted_mask = self.fit_garment_to_body(
                clean_garment, garment_mask, body_region
            )
            
            # Step 4: Blend garment with person
            logger.info("Step 4: Blending garment with person")
            result = self.blend_with_person(
                person_resized, fitted_garment, fitted_mask, body_region
            )
            
            logger.info("🎉 Precise garment fitting completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in garment fitting: {str(e)}")
            import traceback
            traceback.print_exc()
            # Return original person image as fallback
            return person_img.resize(self.target_size, Image.Resampling.LANCZOS)

# Global instance for use in API
precise_fitter = PreciseGarmentFitter()

def precise_garment_fit(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """
    Backend function for precise garment fitting
    
    Args:
        person_img: PIL Image of the person
        garment_img: PIL Image of the garment
    
    Returns:
        PIL Image: Person with properly fitted garment
    """
    return precise_fitter.process(person_img, garment_img)

if __name__ == "__main__":
    print("🔧 Precise Garment Fitter - Backend Only")
    print("Ready for API integration")
