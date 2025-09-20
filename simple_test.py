from PIL import Image, ImageChops, ImageOps
import numpy as np

def simple_inference(person_img, garment_img):
    """Simple alpha blending fallback for virtual try-on"""
    try:
        # Resize garment to approximately 30% of person size (chest area)
        person_width, person_height = person_img.size
        garment_size = (int(person_width * 0.7), int(person_height * 0.4))
        
        garment_img = garment_img.resize(garment_size, Image.LANCZOS)
        
        # Create a transparent version of the garment
        garment_rgba = garment_img.convert("RGBA")
        
        # Position garment on person (center upper body)
        x_position = (person_width - garment_size[0]) // 2
        y_position = int(person_height * 0.2)  # Below neck area
        
        # Create result image
        result = person_img.convert("RGBA")
        
        # Paste garment with transparency
        result.paste(garment_rgba, (x_position, y_position), garment_rgba)
        
        return result.convert("RGB")
        
    except Exception as e:
        print(f"Simple inference error: {e}")
        return person_img  # Return original if fails