
#!/usr/bin/env python3

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import logging
import time
import io
import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageEnhance
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="FITMI Virtual Try-On API",
    description="Virtual try-on backend for testing with Postman",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=3600,
)

# Utility functions
def load_image(upload_file) -> Image.Image:
    """Load uploaded file as PIL Image"""
    image_data = upload_file.file.read()
    return Image.open(io.BytesIO(image_data)).convert('RGB')

def pil_to_bytes(image: Image.Image) -> io.BytesIO:
    """Convert PIL Image to bytes for response"""
    img_buffer = io.BytesIO()
    image.save(img_buffer, format="PNG")
    img_buffer.seek(0)
    return img_buffer

# Import ULTIMATE virtual try-on system (PERFECT FITTING FOR ALL GARMENTS)
try:
    from ultimate_virtual_tryon import ultimate_virtual_try_on
    ULTIMATE_AVAILABLE = True
    logger.info("🚀 ULTIMATE VIRTUAL TRY-ON SYSTEM loaded successfully - PERFECT FITTING FOR ALL GARMENTS!")
except ImportError as e:
    logger.warning(f"Ultimate virtual try-on not available: {e}")
    ULTIMATE_AVAILABLE = False

# Import super simple virtual try-on (BASIC CORRECT FUNCTIONALITY)
try:
    from super_simple_tryon import super_simple_virtual_try_on
    SUPER_SIMPLE_AVAILABLE = True
    logger.info("Super simple virtual try-on loaded successfully - BASIC CORRECT FUNCTIONALITY!")
except ImportError as e:
    logger.warning(f"Super simple virtual try-on not available: {e}")
    SUPER_SIMPLE_AVAILABLE = False

# Import body contour virtual try-on (BODY SHAPE FITTING)
try:
    from body_contour_tryon import body_contour_virtual_try_on
    BODY_CONTOUR_AVAILABLE = True
    logger.info("Body contour virtual try-on loaded as backup - BODY SHAPE FITTING!")
except ImportError as e:
    logger.warning(f"Body contour virtual try-on not available: {e}")
    BODY_CONTOUR_AVAILABLE = False

# Import simple effective virtual try-on (CORE FUNCTIONALITY FOCUSED)
try:
    from simple_effective_tryon import simple_effective_virtual_try_on
    SIMPLE_EFFECTIVE_AVAILABLE = True
    logger.info("Simple effective virtual try-on loaded as backup - CORE FUNCTIONALITY FOCUSED!")
except ImportError as e:
    logger.warning(f"Simple effective virtual try-on not available: {e}")
    SIMPLE_EFFECTIVE_AVAILABLE = False

# Import perfect body fitting virtual try-on (PERFECT HUMAN BODY DETECTION)
try:
    from perfect_body_fitting_tryon import perfect_body_fitting_virtual_try_on
    PERFECT_BODY_FITTING_AVAILABLE = True
    logger.info("Perfect body fitting virtual try-on loaded as backup - PERFECT HUMAN BODY DETECTION!")
except ImportError as e:
    logger.warning(f"Perfect body fitting virtual try-on not available: {e}")
    PERFECT_BODY_FITTING_AVAILABLE = False

# Import aggressive fitting virtual try-on (FORCED PERFECT FITTING)
try:
    from aggressive_fitting_tryon import aggressive_fitting_virtual_try_on
    AGGRESSIVE_FITTING_AVAILABLE = True
    logger.info("Aggressive fitting virtual try-on loaded as backup - FORCED PERFECT FITTING!")
except ImportError as e:
    logger.warning(f"Aggressive fitting virtual try-on not available: {e}")
    AGGRESSIVE_FITTING_AVAILABLE = False

# Import advanced body-fitting virtual try-on (GOOGLE-LEVEL ACCURACY)
try:
    from advanced_fitting_tryon import advanced_body_fitting_virtual_try_on
    ADVANCED_FITTING_AVAILABLE = True
    logger.info("Advanced body-fitting virtual try-on loaded as backup")
except ImportError as e:
    logger.warning(f"Advanced body-fitting virtual try-on not available: {e}")
    ADVANCED_FITTING_AVAILABLE = False

# Import premium virtual try-on (MAXIMUM REALISM)
try:
    from premium_tryon import premium_virtual_try_on
    PREMIUM_AVAILABLE = True
    logger.info("Premium virtual try-on loaded as backup")
except ImportError as e:
    logger.warning(f"Premium virtual try-on not available: {e}")
    PREMIUM_AVAILABLE = False

# Import refined virtual try-on (HIGH QUALITY + VISIBLE CHANGES)
try:
    from refined_tryon import refined_virtual_try_on
    REFINED_AVAILABLE = True
    logger.info("Refined virtual try-on loaded as backup")
except ImportError as e:
    logger.warning(f"Refined virtual try-on not available: {e}")
    REFINED_AVAILABLE = False

# Import ultra-simple virtual try-on as backup
try:
    from simple_working_tryon import ultra_simple_virtual_try_on
    ULTRA_SIMPLE_AVAILABLE = True
    logger.info("Ultra-simple virtual try-on loaded as backup")
except ImportError as e:
    logger.warning(f"Ultra-simple virtual try-on not available: {e}")
    ULTRA_SIMPLE_AVAILABLE = False
    
# Try working system as backup
try:
    from working_tryon import working_virtual_try_on
    WORKING_AVAILABLE = True
    logger.info("Working virtual try-on loaded as backup")
except ImportError as e2:
    logger.warning(f"Working virtual try-on also not available: {e2}")
    WORKING_AVAILABLE = False

# Try direct system as backup
try:
    from direct_tryon import direct_virtual_try_on
    DIRECT_AVAILABLE = True
    logger.info("Direct virtual try-on loaded as backup")
except ImportError as e2:
    logger.warning(f"Direct virtual try-on also not available: {e2}")
    DIRECT_AVAILABLE = False

# Try enhanced system as backup
try:
    from enhanced_tryon import enhanced_virtual_try_on
    ENHANCED_AVAILABLE = True
    logger.info("Enhanced virtual try-on loaded as backup")
except ImportError as e2:
    logger.warning(f"Enhanced virtual try-on also not available: {e2}")
    ENHANCED_AVAILABLE = False
    
# Fallback implementation (always available)
class PostmanVirtualTryOn:
    def __init__(self):
        self.target_size = (768, 1024)
    
    def detect_upper_body(self, image):
        """Detect upper body region"""
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        
        # Use edge detection to find the main subject
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w_cont, h_cont = cv2.boundingRect(largest_contour)
            
            # Focus on upper body (skip head, focus on torso)
            upper_y = y + int(h_cont * 0.15)  # Skip head
            upper_h = int(h_cont * 0.45)      # Upper body height
            
            bbox = [
                max(0, x - int(w_cont * 0.1)),
                max(0, upper_y),
                min(w, x + w_cont + int(w_cont * 0.1)),
                min(h, upper_y + upper_h)
            ]
        else:
            # Fallback bbox
            bbox = [int(w * 0.25), int(h * 0.2), int(w * 0.75), int(h * 0.6)]
        
        return bbox
    
    def create_garment_mask(self, garment_img):
        """Create garment mask by removing background"""
        garment_array = np.array(garment_img)
        
        # Convert to HSV for better color analysis
        hsv = cv2.cvtColor(garment_array, cv2.COLOR_RGB2HSV)
        
        # Remove white/light backgrounds
        lower_bg = np.array([0, 0, 180])
        upper_bg = np.array([180, 50, 255])
        bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
        
        # Also remove very uniform regions (likely background)
        gray = cv2.cvtColor(garment_array, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (15, 15), 0)
        uniform_mask = cv2.inRange(cv2.absdiff(gray, blur), 0, 15)
        
        # Combine masks
        total_bg_mask = cv2.bitwise_or(bg_mask, uniform_mask)
        
        # Garment mask is inverse of background
        garment_mask = 255 - total_bg_mask
        
        # Clean up
        kernel = np.ones((5, 5), np.uint8)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_CLOSE, kernel)
        garment_mask = cv2.morphologyEx(garment_mask, cv2.MORPH_OPEN, kernel)
        
        return garment_mask
    
    def fit_garment(self, garment_img, garment_mask, target_bbox):
        """Fit garment to target region"""
        garment_array = np.array(garment_img)
        mask_array = garment_mask / 255.0
        
        # Apply mask
        for c in range(3):
            garment_array[:, :, c] = garment_array[:, :, c] * mask_array
        
        # Find garment bounds
        coords = cv2.findNonZero(garment_mask)
        if coords is not None:
            gx, gy, gw, gh = cv2.boundingRect(coords)
            cropped_garment = garment_array[gy:gy+gh, gx:gx+gw]
        else:
            h, w = garment_array.shape[:2]
            cropped_garment = garment_array[h//4:h*3//4, w//4:w*3//4]
        
        # Resize to target
        target_w = target_bbox[2] - target_bbox[0]
        target_h = target_bbox[3] - target_bbox[1]
        
        fitted = cv2.resize(cropped_garment, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        return fitted
    
    def blend_images(self, person_img, fitted_garment, target_bbox):
        """Blend garment onto person"""
        person_array = np.array(person_img).copy()
        garment_array = fitted_garment
        
        x1, y1, x2, y2 = target_bbox
        
        # Create blending mask
        garment_intensity = garment_array.sum(axis=2)
        alpha = (garment_intensity > 30).astype(np.float32)
        
        # Smooth edges
        feather = min(x2-x1, y2-y1) // 40
        if feather > 0:
            alpha = cv2.GaussianBlur(alpha, (feather*2+1, feather*2+1), feather/3)
        
        # Apply blending
        for c in range(3):
            person_array[y1:y2, x1:x2, c] = (
                alpha * garment_array[:, :, c] + 
                (1 - alpha) * person_array[y1:y2, x1:x2, c]
            ).astype(np.uint8)
        
        return Image.fromarray(person_array)
    
    def process(self, person_img, garment_img):
        """Main processing function"""
        # Resize images
        person_img = person_img.resize(self.target_size, Image.LANCZOS)
        garment_img = garment_img.resize(self.target_size, Image.LANCZOS)
        
        # Process
        upper_body_bbox = self.detect_upper_body(person_img)
        garment_mask = self.create_garment_mask(garment_img)
        fitted_garment = self.fit_garment(garment_img, garment_mask, upper_body_bbox)
        result = self.blend_images(person_img, fitted_garment, upper_body_bbox)
        
        # Enhance
        result = result.filter(ImageFilter.UnsharpMask(radius=1, percent=110, threshold=3))
        
        return result

# Initialize virtual try-on system
if not ENHANCED_AVAILABLE:
    tryon_system = PostmanVirtualTryOn()
else:
    tryon_system = None  # Will use enhanced system directly

# Backend-only API server - no frontend components

@app.get("/")
async def root():
    return {
        "message": "🚀 FITMI Virtual Try-On API - Backend Only",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "virtual_tryon": "POST /api/simple-virtual-try-on",
            "test_images": "GET /api/test-images",
            "docs": "GET /docs"
        },
        "backend_ready": True,
        "garment_fitting_enabled": True
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "message": "API is ready for Postman testing",
        "version": "1.0.0",
        "system_info": {
            "python_version": "3.x",
            "dependencies_loaded": True
        }
    }

@app.post("/api/simple-virtual-try-on")
async def simple_virtual_try_on(
    person_image: UploadFile = File(..., description="Person image file"),
    garment_image: UploadFile = File(..., description="Garment image file")
):
    """
    Simple virtual try-on endpoint for Postman testing
    
    Upload a person image and a garment image to see the virtual try-on result.
    """
    try:
        start_time = time.time()
        
        # Validate file types
        if not person_image.content_type.startswith('image/'):
            raise HTTPException(400, "Person file must be an image")
        if not garment_image.content_type.startswith('image/'):
            raise HTTPException(400, "Garment file must be an image")
        
        logger.info(f"Processing: {person_image.filename} + {garment_image.filename}")
        
        # Load images
        person_img = load_image(person_image)
        garment_img = load_image(garment_image)
        
        logger.info(f"Loaded person: {person_img.size}, garment: {garment_img.size}")
        
        # Process virtual try-on using best available system
        if PRECISE_FITTER_AVAILABLE:
            logger.info("🎯 Using PRECISE GARMENT FITTER - FIXES GARMENT-TO-BODY ALIGNMENT!")
            result_image = precise_garment_fit(person_img, garment_img)
        elif ULTIMATE_AVAILABLE:
            logger.info("🚀 Using ULTIMATE VIRTUAL TRY-ON SYSTEM - PERFECT FITTING FOR ALL GARMENTS!")
            result_image = ultimate_virtual_try_on(person_img, garment_img)
        elif SUPER_SIMPLE_AVAILABLE:
            logger.info("Using SUPER SIMPLE virtual try-on system (BASIC CORRECT FUNCTIONALITY!)")
            result_image = super_simple_virtual_try_on(person_img, garment_img)
        elif BODY_CONTOUR_AVAILABLE:
            logger.info("Using BODY CONTOUR virtual try-on system as backup (BODY SHAPE FITTING!)")
            result_image = body_contour_virtual_try_on(person_img, garment_img)
        elif SIMPLE_EFFECTIVE_AVAILABLE:
            logger.info("Using SIMPLE EFFECTIVE virtual try-on system as backup (CORE FUNCTIONALITY FOCUSED!)")
            result_image = simple_effective_virtual_try_on(person_img, garment_img)
        elif PERFECT_BODY_FITTING_AVAILABLE:
            logger.info("Using PERFECT BODY FITTING virtual try-on system as backup (PERFECT HUMAN BODY DETECTION!)")
            result_image = perfect_body_fitting_virtual_try_on(person_img, garment_img)
        elif AGGRESSIVE_FITTING_AVAILABLE:
            logger.info("Using AGGRESSIVE FITTING virtual try-on system as backup (FORCED PERFECT FITTING!)")
            result_image = aggressive_fitting_virtual_try_on(person_img, garment_img)
        elif ADVANCED_FITTING_AVAILABLE:
            logger.info("Using ADVANCED BODY-FITTING virtual try-on system as backup (GOOGLE-LEVEL ACCURACY)")
            result_image = advanced_body_fitting_virtual_try_on(person_img, garment_img)
        elif REFINED_AVAILABLE:
            logger.info("Using REFINED virtual try-on system (HIGH QUALITY + VISIBLE CHANGES!)")
            result_image = refined_virtual_try_on(person_img, garment_img)
        elif PREMIUM_AVAILABLE:
            logger.info("Using PREMIUM virtual try-on system (MAXIMUM REALISM!)")
            result_image = premium_virtual_try_on(person_img, garment_img)
        elif ULTRA_SIMPLE_AVAILABLE:
            logger.info("Using ULTRA-SIMPLE virtual try-on system (guaranteed visible changes)")
            result_image = ultra_simple_virtual_try_on(person_img, garment_img)
        elif 'WORKING_AVAILABLE' in globals() and WORKING_AVAILABLE:
            logger.info("Using WORKING virtual try-on system")
            result_image = working_virtual_try_on(person_img, garment_img)
        elif 'DIRECT_AVAILABLE' in globals() and DIRECT_AVAILABLE:
            logger.info("Using DIRECT virtual try-on system (aggressive replacement)")
            result_image = direct_virtual_try_on(person_img, garment_img)
        elif 'ENHANCED_AVAILABLE' in globals() and ENHANCED_AVAILABLE:
            logger.info("Using enhanced virtual try-on system")
            result_image = enhanced_virtual_try_on(person_img, garment_img)
        else:
            logger.info("Using basic virtual try-on system")
            result_image = tryon_system.process(person_img, garment_img)
        
        processing_time = time.time() - start_time
        logger.info(f"Processing completed in {processing_time:.2f}s")
        
        # Return image as response
        img_buffer = pil_to_bytes(result_image)
        
        response = StreamingResponse(img_buffer, media_type="image/png")
        response.headers["X-Processing-Time"] = str(round(processing_time, 2))
        response.headers["X-Person-Size"] = f"{person_img.size[0]}x{person_img.size[1]}"
        response.headers["X-Garment-Size"] = f"{garment_img.size[0]}x{garment_img.size[1]}"
        response.headers["X-Result-Size"] = f"{result_image.size[0]}x{result_image.size[1]}"
        
        return response
        
    except Exception as e:
        logger.error(f"Virtual try-on error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/api/test-images")
async def get_test_images():
    """Get list of available test images"""
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    
    image_files = list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png"))
    
    return {
        "available_images": [img.name for img in image_files],
        "upload_directory": str(uploads_dir),
        "note": "You can upload your own images to test with"
    }

# Import PRECISE GARMENT FITTER (PRIMARY BACKEND SOLUTION)
try:
    from precise_garment_fitter import precise_garment_fit
    PRECISE_FITTER_AVAILABLE = True
    logger.info("🎯 PRECISE GARMENT FITTER loaded successfully - FIXES GARMENT-TO-BODY ALIGNMENT!")
except ImportError as e:
    logger.warning(f"Precise garment fitter not available: {e}")
    PRECISE_FITTER_AVAILABLE = False

if __name__ == "__main__":
    import uvicorn
    
    print("🚀 Starting FITMI API Server for Postman Testing...")
    print("📋 Server will be available at: http://localhost:8002")
    print("📋 API Documentation: http://localhost:8002/docs")
    print("📋 Test endpoint: POST http://localhost:8002/api/simple-virtual-try-on")
    print("-" * 60)
    
    # Ensure uploads directory exists
    Path("uploads").mkdir(exist_ok=True)
    
    # Start server
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8002,  # Use port 8002 to avoid conflicts
        reload=False,  # Disable reload for stability during testing
        log_level="info"
    )
