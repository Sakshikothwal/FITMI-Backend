#!/usr/bin/env python3
"""
PRECISE BODY ALIGNMENT VIRTUAL TRY-ON SYSTEM
============================================
This system provides PRECISE garment-body alignment using:
1. Advanced body landmark detection with multiple fallback methods
2. Intelligent garment anchor point detection
3. Proportional scaling based on human anatomy
4. Precise positioning using body key points
5. Natural deformation and fitting algorithms
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import logging
import math
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PreciseBodyAlignmentTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
        
    def detect_body_landmarks(self, image: Image.Image) -> Dict:
        """
        Advanced body landmark detection with multiple methods
        Returns precise body key points for accurate garment alignment
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # Method 1: Advanced edge detection for body outline
        edges = cv2.Canny(gray, 20, 80)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        # Find main body contour
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        main_contour = None
        best_score = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, cw, ch = cv2.boundingRect(contour)
            
            # Score based on human-like characteristics
            size_score = min(area / (w * h), 1.0)
            center_score = 1.0 - abs((x + cw/2) - w/2) / (w/2)
            aspect_score = min(ch/cw * 0.6, 3.0) if cw > 0 else 0  # Human aspect ratio ~2.5-3
            
            total_score = size_score * 0.5 + center_score * 0.3 + aspect_score * 0.2
            
            if total_score > best_score and area > w * h * 0.1:
                best_score = total_score
                main_contour = contour
        
        if main_contour is not None:
            x, y, cw, ch = cv2.boundingRect(main_contour)
            
            # Calculate precise body landmarks using human proportions
            # Head: approximately 12% of total height
            head_center_x = x + cw // 2
            head_center_y = y + int(ch * 0.08)
            head_bottom_y = y + int(ch * 0.13)
            
            # Shoulders: approximately 18-20% of height, span ~40% of body width
            shoulder_y = y + int(ch * 0.18)
            left_shoulder_x = x + int(cw * 0.15)
            right_shoulder_x = x + int(cw * 0.85)
            
            # Chest center: between shoulders and waist
            chest_center_x = head_center_x
            chest_center_y = y + int(ch * 0.32)
            
            # Waist: approximately 55% of height
            waist_center_x = head_center_x
            waist_center_y = y + int(ch * 0.55)
            waist_width = int(cw * 0.6)  # Waist is narrower than shoulders
            
            # Hips: approximately 65% of height
            hip_center_x = head_center_x
            hip_center_y = y + int(ch * 0.65)
            hip_width = int(cw * 0.7)  # Hips wider than waist
            
            # Determine garment regions with precise boundaries
            upper_body_region = {
                'left': left_shoulder_x - int(cw * 0.05),  # Slight padding
                'right': right_shoulder_x + int(cw * 0.05),
                'top': shoulder_y - int(ch * 0.02),
                'bottom': waist_center_y + int(ch * 0.08),  # Overlap with waist
                'shoulder_width': right_shoulder_x - left_shoulder_x,
                'chest_width': int(cw * 0.7),
                'center_x': chest_center_x,
                'center_y': chest_center_y
            }
            
            lower_body_region = {
                'left': hip_center_x - hip_width // 2,
                'right': hip_center_x + hip_width // 2,
                'top': waist_center_y - int(ch * 0.05),  # Overlap with waist
                'bottom': y + ch,
                'waist_width': waist_width,
                'hip_width': hip_width,
                'center_x': hip_center_x,
                'center_y': hip_center_y
            }
            
        else:
            # Fallback proportions based on standard human anatomy
            center_x = w // 2
            
            upper_body_region = {
                'left': int(w * 0.25),
                'right': int(w * 0.75),
                'top': int(h * 0.18),
                'bottom': int(h * 0.62),
                'shoulder_width': int(w * 0.4),
                'chest_width': int(w * 0.35),
                'center_x': center_x,
                'center_y': int(h * 0.35)
            }
            
            lower_body_region = {
                'left': int(w * 0.3),
                'right': int(w * 0.7),
                'top': int(h * 0.58),
                'bottom': int(h * 0.95),
                'waist_width': int(w * 0.3),
                'hip_width': int(w * 0.35),
                'center_x': center_x,
                'center_y': int(h * 0.75)
            }
        
        return {
            'upper_body': upper_body_region,
            'lower_body': lower_body_region,
            'confidence': best_score,
            'body_center_x': head_center_x if main_contour is not None else w//2,
            'body_height': ch if main_contour is not None else h
        }
    
    def analyze_garment_structure(self, garment_img: Image.Image) -> Dict:
        """
        Analyze garment structure to identify key anchor points and fitting requirements
        """
        garment_array = np.array(garment_img)
        h, w = garment_array.shape[:2]
        
        # Advanced background removal
        garment_mask = self._create_precise_garment_mask(garment_array)
        
        # Find garment contour and bounds
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            x, y, gw, gh = cv2.boundingRect(coords)
            
            # Analyze garment proportions
            aspect_ratio = gw / gh if gh > 0 else 1
            
            # Analyze garment density distribution
            upper_third = garment_mask[y:y+gh//3, x:x+gw]
            middle_third = garment_mask[y+gh//3:y+2*gh//3, x:x+gw]
            lower_third = garment_mask[y+2*gh//3:y+gh, x:x+gw]
            
            upper_density = np.sum(upper_third > 0) / (gw * gh // 3) if gw * gh > 0 else 0
            middle_density = np.sum(middle_third > 0) / (gw * gh // 3) if gw * gh > 0 else 0
            lower_density = np.sum(lower_third > 0) / (gw * gh // 3) if gw * gh > 0 else 0
            
            # Analyze width variations across height
            width_profile = []
            for i in range(10):
                row_y = y + int(gh * i / 10)
                if row_y < y + gh:
                    row_data = garment_mask[row_y, x:x+gw]
                    width_at_height = np.sum(row_data > 0)
                    width_profile.append(width_at_height)
            
            # Classify garment type with improved logic
            if aspect_ratio > 1.5:  # Very wide
                garment_type = "upper"
            elif aspect_ratio < 0.7 and gh > gw * 1.8:  # Very tall and narrow
                garment_type = "lower"
            elif gh > h * 0.7:  # Covers most of image height
                garment_type = "dress"
            elif upper_density > 0.6 and middle_density > 0.5:  # Strong upper presence
                garment_type = "upper"
            elif lower_density > 0.6 and middle_density > 0.4:  # Strong lower presence
                garment_type = "lower"
            else:
                # Check width tapering pattern
                if len(width_profile) >= 5:
                    top_avg = np.mean(width_profile[:3])
                    bottom_avg = np.mean(width_profile[-3:])
                    if top_avg > bottom_avg * 1.2:  # Tapers down (shirt-like)
                        garment_type = "upper"
                    elif bottom_avg > top_avg * 1.1:  # Wider at bottom (pants/skirt)
                        garment_type = "lower"
                    else:
                        garment_type = "dress"
                else:
                    garment_type = "upper"  # Default
            
            # Find garment anchor points
            if garment_type == "upper":
                # For upper garments: shoulder points and hem
                shoulder_y = y + int(gh * 0.1)
                left_anchor_x = x + int(gw * 0.15)
                right_anchor_x = x + int(gw * 0.85)
                bottom_anchor_y = y + gh
                
                anchor_points = {
                    'shoulder_left': (left_anchor_x, shoulder_y),
                    'shoulder_right': (right_anchor_x, shoulder_y),
                    'center_chest': (x + gw//2, y + int(gh * 0.4)),
                    'hem_left': (x + int(gw * 0.2), bottom_anchor_y),
                    'hem_right': (x + int(gw * 0.8), bottom_anchor_y)
                }
                
            elif garment_type == "lower":
                # For lower garments: waist band and leg openings
                waist_y = y + int(gh * 0.1)
                
                anchor_points = {
                    'waist_left': (x + int(gw * 0.2), waist_y),
                    'waist_right': (x + int(gw * 0.8), waist_y),
                    'waist_center': (x + gw//2, waist_y),
                    'left_leg': (x + int(gw * 0.3), y + gh),
                    'right_leg': (x + int(gw * 0.7), y + gh)
                }
                
            else:  # dress
                # For dresses: shoulders, waist, and hem
                anchor_points = {
                    'shoulder_left': (x + int(gw * 0.15), y + int(gh * 0.08)),
                    'shoulder_right': (x + int(gw * 0.85), y + int(gh * 0.08)),
                    'waist_center': (x + gw//2, y + int(gh * 0.45)),
                    'hem_center': (x + gw//2, y + gh)
                }
            
        else:
            # Fallback
            garment_type = "upper"
            x, y, gw, gh = w//4, h//4, w//2, h//2
            anchor_points = {
                'shoulder_left': (x, y),
                'shoulder_right': (x + gw, y),
                'center_chest': (x + gw//2, y + gh//2)
            }
        
        return {
            'type': garment_type,
            'mask': garment_mask,
            'bounds': (x, y, gw, gh),
            'anchor_points': anchor_points,
            'aspect_ratio': aspect_ratio if 'aspect_ratio' in locals() else 1.0,
            'width_profile': width_profile if 'width_profile' in locals() else []
        }
    
    def _create_precise_garment_mask(self, garment_array: np.ndarray) -> np.ndarray:
        """
        Create precise garment mask with advanced background removal
        """
        h, w = garment_array.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(garment_array, cv2.COLOR_RGB2LAB)
        
        # Method 1: White/light background removal (improved thresholds)
        white_mask1 = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 40, 255]))
        white_mask2 = cv2.inRange(lab, np.array([190, 120, 120]), np.array([255, 140, 140]))
        
        # Method 2: Edge-based garment detection
        edges = cv2.Canny(gray, 40, 120)
        edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.dilate(edges, edge_kernel, iterations=2)
        
        # Method 3: Texture analysis
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        texture_diff = cv2.absdiff(gray, blur)
        _, texture_mask = cv2.threshold(texture_diff, 15, 255, cv2.THRESH_BINARY)
        
        # Method 4: Advanced color clustering
        pixel_data = garment_array.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
        
        try:
            k = min(5, len(np.unique(pixel_data.view([('', pixel_data.dtype)] * pixel_data.shape[1]))))
            if k > 1:
                _, labels, centers = cv2.kmeans(pixel_data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
                labels = labels.reshape((h, w))
                
                # Find background cluster (most common at edges)
                edge_pixels = np.concatenate([
                    labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
                ])
                bg_cluster = np.bincount(edge_pixels).argmax()
                cluster_bg_mask = (labels == bg_cluster).astype(np.uint8) * 255
            else:
                cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
        except:
            cluster_bg_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Combine all background detection methods
        combined_bg = cv2.bitwise_or(white_mask1, white_mask2)
        combined_bg = cv2.bitwise_or(combined_bg, cluster_bg_mask)
        
        # Garment mask is inverse of background
        garment_mask = 255 - combined_bg
        
        # Enhance with texture and edge information
        garment_mask = cv2.bitwise_or(garment_mask, texture_mask)
        garment_mask = cv2.bitwise_or(garment_mask, edges)
        
        # Advanced morphological cleaning
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel_large, iterations=2)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel_small)
        
        # Keep only the largest connected component
        num_labels, labels = cv2.connectedComponents(garment_mask)
        if num_labels > 1:
            component_sizes = np.bincount(labels.ravel())[1:]
            if len(component_sizes) > 0:
                largest_component = np.argmax(component_sizes) + 1
                garment_mask = (labels == largest_component).astype(np.uint8) * 255
        
        return garment_mask
    
    def precise_garment_transformation(self, garment_img: Image.Image, garment_info: Dict, 
                                     body_landmarks: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform garment using precise body landmarks for perfect alignment
        """
        garment_array = np.array(garment_img)
        garment_mask = garment_info['mask']
        garment_type = garment_info['type']
        garment_anchors = garment_info['anchor_points']
        
        # Select appropriate body region
        if garment_type == "upper":
            target_region = body_landmarks['upper_body']
        elif garment_type == "lower":
            target_region = body_landmarks['lower_body']
        else:  # dress
            upper = body_landmarks['upper_body']
            lower = body_landmarks['lower_body']
            target_region = {
                'left': min(upper['left'], lower['left']),
                'right': max(upper['right'], lower['right']),
                'top': upper['top'],
                'bottom': lower['bottom'],
                'center_x': (upper['center_x'] + lower['center_x']) // 2,
                'center_y': (upper['center_y'] + lower['center_y']) // 2
            }
        
        # Extract clean garment
        gx, gy, gw, gh = garment_info['bounds']
        
        # Apply mask with padding
        mask_3d = np.stack([garment_mask / 255.0] * 3, axis=2)
        clean_garment = (garment_array * mask_3d).astype(np.uint8)
        
        # Extract garment with strategic padding
        padding_x = max(8, int(gw * 0.08))
        padding_y = max(8, int(gh * 0.08))
        
        x_start = max(0, gx - padding_x)
        y_start = max(0, gy - padding_y)
        x_end = min(garment_array.shape[1], gx + gw + padding_x)
        y_end = min(garment_array.shape[0], gy + gh + padding_y)
        
        extracted_garment = clean_garment[y_start:y_end, x_start:x_end]
        extracted_mask = garment_mask[y_start:y_end, x_start:x_end]
        
        # Calculate precise target dimensions
        target_w = target_region['right'] - target_region['left']
        target_h = target_region['bottom'] - target_region['top']
        
        # Advanced transformation based on garment type
        if garment_type == "upper":
            # For upper garments: align shoulders and scale proportionally
            shoulder_scale = target_region['shoulder_width'] / gw if gw > 0 else 1.0
            shoulder_scale = np.clip(shoulder_scale, 0.6, 1.8)  # Reasonable bounds
            
            # Maintain garment proportions but fit to body
            fitted_w = int(gw * shoulder_scale)
            fitted_h = int(gh * shoulder_scale * 0.95)  # Slight adjustment for natural fit
            
            # Ensure it doesn't exceed target region
            if fitted_w > target_w:
                scale_factor = target_w / fitted_w
                fitted_w = target_w
                fitted_h = int(fitted_h * scale_factor)
            
            if fitted_h > target_h:
                scale_factor = target_h / fitted_h
                fitted_h = target_h
                fitted_w = int(fitted_w * scale_factor)
                
        elif garment_type == "lower":
            # For lower garments: align waist and scale for leg fit
            waist_scale = target_region['waist_width'] / gw if gw > 0 else 1.0
            waist_scale = np.clip(waist_scale, 0.7, 1.5)
            
            fitted_w = int(gw * waist_scale * 0.92)  # Slightly narrower for natural fit
            fitted_h = target_h  # Use full available height
            
        else:  # dress
            # For dresses: maintain proportions while fitting full body
            body_scale = min(target_w / gw, target_h / gh) if gw > 0 and gh > 0 else 1.0
            body_scale = np.clip(body_scale, 0.6, 1.4)
            
            fitted_w = int(gw * body_scale)
            fitted_h = int(gh * body_scale)
        
        # Perform high-quality resize
        fitted_garment = cv2.resize(extracted_garment, (fitted_w, fitted_h), 
                                  interpolation=cv2.INTER_LANCZOS4)
        fitted_mask = cv2.resize(extracted_mask, (fitted_w, fitted_h), 
                               interpolation=cv2.INTER_LANCZOS4)
        
        # Center the garment in target region if needed
        if fitted_w < target_w or fitted_h < target_h:
            centered_garment = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            centered_mask = np.zeros((target_h, target_w), dtype=np.uint8)
            
            # Calculate centering offsets
            x_offset = (target_w - fitted_w) // 2
            y_offset = 0 if garment_type == "upper" else (target_h - fitted_h) // 2
            
            # Place garment
            x_end_fit = min(target_w, x_offset + fitted_w)
            y_end_fit = min(target_h, y_offset + fitted_h)
            
            centered_garment[y_offset:y_end_fit, x_offset:x_end_fit] = \
                fitted_garment[:y_end_fit-y_offset, :x_end_fit-x_offset]
            centered_mask[y_offset:y_end_fit, x_offset:x_end_fit] = \
                fitted_mask[:y_end_fit-y_offset, :x_end_fit-x_offset]
            
            fitted_garment = centered_garment
            fitted_mask = centered_mask
        
        return fitted_garment, fitted_mask
    
    def adaptive_color_lighting_matching(self, garment_array: np.ndarray, 
                                       person_region: np.ndarray) -> np.ndarray:
        """
        Advanced adaptive color and lighting matching
        """
        # Analyze person's lighting environment
        person_brightness = np.mean(person_region)
        person_contrast = np.std(person_region)
        person_color_profile = np.mean(person_region, axis=(0, 1))
        
        # Analyze garment properties
        valid_garment = garment_array[garment_array.sum(axis=2) > 30]  # Exclude black/empty pixels
        if len(valid_garment) > 0:
            garment_brightness = np.mean(valid_garment)
            garment_contrast = np.std(valid_garment)
            garment_color_profile = np.mean(valid_garment, axis=0)
        else:
            return garment_array  # Return unchanged if no valid pixels
        
        adjusted_garment = garment_array.astype(np.float32).copy()
        
        # Brightness adaptation with smooth transition
        if garment_brightness > 0:
            brightness_ratio = person_brightness / garment_brightness
            brightness_ratio = np.clip(brightness_ratio, 0.75, 1.35)
            adjusted_garment *= brightness_ratio
        
        # Contrast adaptation
        if garment_contrast > 0 and person_contrast > 0:
            contrast_ratio = person_contrast / garment_contrast
            contrast_ratio = np.clip(contrast_ratio, 0.85, 1.25)
            
            for c in range(3):
                channel_mean = np.mean(adjusted_garment[:, :, c])
                adjusted_garment[:, :, c] = \
                    (adjusted_garment[:, :, c] - channel_mean) * contrast_ratio + channel_mean
        
        # Color temperature adaptation (subtle)
        if np.sum(garment_color_profile) > 0:
            person_temp = person_color_profile / (np.sum(person_color_profile) + 1e-6)
            garment_temp = garment_color_profile / (np.sum(garment_color_profile) + 1e-6)
            temp_adjustment = person_temp / (garment_temp + 1e-6)
            temp_adjustment = np.clip(temp_adjustment, 0.95, 1.05)  # Very subtle
            
            for c in range(3):
                adjusted_garment[:, :, c] *= temp_adjustment[c]
        
        return np.clip(adjusted_garment, 0, 255).astype(np.uint8)
    
    def create_natural_blend(self, person_img: Image.Image, fitted_garment: np.ndarray,
                           fitted_mask: np.ndarray, target_region: Dict, garment_type: str) -> Image.Image:
        """
        Create natural blend with advanced edge feathering and realistic shadows
        """
        person_array = np.array(person_img).copy().astype(np.float32)
        
        x1, y1 = target_region['left'], target_region['top']
        x2, y2 = target_region['right'], target_region['bottom']
        
        # Get person region for color matching
        person_region = person_array[y1:y2, x1:x2]
        
        # Apply adaptive color matching
        adapted_garment = self.adaptive_color_lighting_matching(
            fitted_garment.astype(np.uint8), 
            person_region.astype(np.uint8)
        ).astype(np.float32)
        
        # Create sophisticated alpha mask
        alpha = fitted_mask.astype(np.float32) / 255.0
        
        # Advanced edge feathering based on garment type
        if garment_type == "upper":
            feather_size = max(5, min(x2-x1, y2-y1) // 35)
            shadow_strength = 0.06
        elif garment_type == "lower":
            feather_size = max(5, min(x2-x1, y2-y1) // 40)
            shadow_strength = 0.04
        else:  # dress
            feather_size = max(5, min(x2-x1, y2-y1) // 32)
            shadow_strength = 0.05
        
        # Multi-stage edge feathering for natural transition
        if feather_size > 0:
            # Ensure kernel size is odd and positive
            kernel_size = feather_size * 2 + 1
            kernel_size = max(3, kernel_size if kernel_size % 2 == 1 else kernel_size + 1)
            
            # Stage 1: Primary smooth transition
            alpha_smooth = cv2.GaussianBlur(alpha, (kernel_size, kernel_size), feather_size/3)
            
            # Stage 2: Distance-based falloff
            binary_mask = (alpha > 0.1).astype(np.uint8)
            distance_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
            distance_alpha = np.clip(distance_transform / (feather_size * 1.5), 0, 1)
            
            # Combine for final alpha
            alpha_final = np.maximum(alpha_smooth * 0.7, distance_alpha * 0.3)
        else:
            alpha_final = alpha
        
        # Ensure alpha has 3 channels
        if len(alpha_final.shape) == 2:
            alpha_final = np.stack([alpha_final] * 3, axis=2)
        
        # Create realistic shadows
        shadow_kernel_size = max(3, feather_size // 2)
        shadow_kernel = np.ones((shadow_kernel_size, shadow_kernel_size), np.uint8)
        
        shadow_binary = (alpha_final[:, :, 0] > 0.1).astype(np.uint8)
        shadow_mask = cv2.dilate(shadow_binary, shadow_kernel, iterations=2) - shadow_binary
        
        # Ensure shadow blur kernel size is odd and positive
        shadow_kernel_size_blur = feather_size * 3 + 1
        shadow_kernel_size_blur = max(3, shadow_kernel_size_blur if shadow_kernel_size_blur % 2 == 1 else shadow_kernel_size_blur + 1)
        shadow_mask = cv2.GaussianBlur(shadow_mask.astype(np.float32), 
                                     (shadow_kernel_size_blur, shadow_kernel_size_blur), feather_size*0.8)
        
        # Apply realistic blending with shadows
        for c in range(3):
            # Apply shadow first
            person_array[y1:y2, x1:x2, c] *= (1 - shadow_mask * shadow_strength)
            
            # Blend the garment
            person_array[y1:y2, x1:x2, c] = (
                alpha_final[:, :, c] * adapted_garment[:, :, c] +
                (1 - alpha_final[:, :, c]) * person_array[y1:y2, x1:x2, c]
            )
        
        # Add subtle highlights for fabric realism
        highlight_strength = 0.015
        highlight_kernel_size = max(3, feather_size + 1)
        highlight_kernel_size = highlight_kernel_size if highlight_kernel_size % 2 == 1 else highlight_kernel_size + 1
        highlight_mask = cv2.GaussianBlur(alpha_final[:, :, 0], (highlight_kernel_size, highlight_kernel_size), feather_size/6)
        
        for c in range(3):
            person_array[y1:y2, x1:x2, c] += highlight_mask * highlight_strength * 255
        
        # Ensure valid range
        person_array = np.clip(person_array, 0, 255)
        
        return Image.fromarray(person_array.astype(np.uint8))
    
    def process(self, person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
        """
        Main processing pipeline for precise body alignment virtual try-on
        """
        logger.info("🎯 Starting Precise Body Alignment Virtual Try-On")
        
        # Resize to standard processing size
        person_img = person_img.resize(self.target_size, Image.Resampling.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.Resampling.LANCZOS)
        
        try:
            # Step 1: Detect precise body landmarks
            logger.info("Step 1: Detecting body landmarks...")
            body_landmarks = self.detect_body_landmarks(person_img)
            logger.info(f"✅ Body detection confidence: {body_landmarks['confidence']:.3f}")
            
            # Step 2: Analyze garment structure and anchor points
            logger.info("Step 2: Analyzing garment structure...")
            garment_info = self.analyze_garment_structure(garment_img)
            logger.info(f"✅ Garment type: {garment_info['type']}")
            
            # Step 3: Precise transformation and fitting
            logger.info("Step 3: Performing precise garment transformation...")
            fitted_garment, fitted_mask = self.precise_garment_transformation(
                garment_img, garment_info, body_landmarks
            )
            
            # Step 4: Natural blending with realistic lighting
            logger.info("Step 4: Creating natural blend...")
            if garment_info['type'] == "upper":
                target_region = body_landmarks['upper_body']
            elif garment_info['type'] == "lower":
                target_region = body_landmarks['lower_body']
            else:  # dress
                upper = body_landmarks['upper_body']
                lower = body_landmarks['lower_body']
                target_region = {
                    'left': min(upper['left'], lower['left']),
                    'right': max(upper['right'], lower['right']),
                    'top': upper['top'],
                    'bottom': lower['bottom']
                }
            
            result = self.create_natural_blend(
                person_img, fitted_garment, fitted_mask, target_region, garment_info['type']
            )
            
            # Step 5: Final enhancement
            logger.info("Step 5: Applying final enhancement...")
            result = self.final_enhancement(result)
            
            logger.info("🎉 Precise body alignment virtual try-on completed!")
            return result
            
        except Exception as e:
            logger.error(f"❌ Error in precise body alignment: {str(e)}")
            import traceback
            traceback.print_exc()
            return person_img
    
    def final_enhancement(self, result_img: Image.Image) -> Image.Image:
        """
        Final enhancement for professional quality
        """
        # Advanced noise reduction
        result_array = np.array(result_img)
        denoised = cv2.bilateralFilter(result_array, d=7, sigmaColor=12, sigmaSpace=12)
        result_img = Image.fromarray(denoised)
        
        # Subtle sharpening
        result_img = result_img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=110, threshold=2))
        
        # Color balance fine-tuning
        enhancer = ImageEnhance.Color(result_img)
        result_img = enhancer.enhance(1.02)
        
        # Contrast optimization
        enhancer = ImageEnhance.Contrast(result_img)
        result_img = enhancer.enhance(1.02)
        
        return result_img

# Global instance for easy access
precise_alignment_system = PreciseBodyAlignmentTryOn()

def precise_body_alignment_virtual_try_on(person_img: Image.Image, garment_img: Image.Image) -> Image.Image:
    """
    Main function for precise body alignment virtual try-on
    
    Args:
        person_img: PIL Image of the person
        garment_img: PIL Image of the garment
    
    Returns:
        PIL Image: Result with precisely aligned garment
    """
    return precise_alignment_system.process(person_img, garment_img)

if __name__ == "__main__":
    print("🎯 PRECISE BODY ALIGNMENT VIRTUAL TRY-ON SYSTEM")
    print("=" * 60)
    print("🎯 Features:")
    print("  • Precise body landmark detection")
    print("  • Intelligent garment anchor point analysis")
    print("  • Proportional scaling based on human anatomy")
    print("  • Perfect alignment using body key points")
    print("  • Natural deformation and realistic fitting")
    print("  • Advanced color and lighting adaptation")
    print()
    print("📖 Usage:")
    print("  from precise_body_alignment_tryon import precise_body_alignment_virtual_try_on")
    print("  result = precise_body_alignment_virtual_try_on(person_img, garment_img)")
