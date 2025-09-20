# FITMI Backend - Virtual Try-On System

A comprehensive virtual try-on backend system that allows users to visualize how clothing items would look on a person's image.

## 🚀 Features

- **Virtual Try-On**: Advanced clothing fitting using VITON-HD and simple fallback methods
- **Multi-Garment Support**: Try on multiple clothing items simultaneously
- **AI Body Analysis**: Intelligent body shape analysis and size recommendations
- **Style Advice**: AI-powered fashion styling suggestions
- **Real-time Performance**: Optimized for fast processing
- **RESTful API**: Easy integration with web and mobile applications

## 📋 Quick Start

### 1. Setup Environment

```bash
# Activate virtual environment
./fitmi-backend-env/Scripts/Activate.ps1  # Windows PowerShell
# or
source fitmi-backend-env/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Quick Test (Immediate)

Run a simple test without any model setup:

```bash
python simple_test.py
```

This will:
- Create sample test images
- Run basic virtual try-on
- Save results to `uploads/` directory

### 3. Full Setup (Advanced)

For production-quality results, set up the complete system:

```bash
# Run setup script
python setup.py

# Download VITON-HD checkpoints (manual step)
# Download from: https://drive.google.com/drive/folders/0B8kXrnobEVh9...
# Place in: data/viton_hd/checkpoints/

# Run comprehensive tests
python test_virtual_tryon.py
```

### 4. Start the API Server

```bash
python scripts/app/main.py
```

The API will be available at `http://localhost:8000`

## 🔧 API Endpoints

### Virtual Try-On

#### Simple Try-On (Works Immediately)
```bash
POST /api/simple-virtual-try-on
```

**Parameters:**
- `person_image`: Image file of the person
- `garment_image`: Image file of the clothing item

**Example using curl:**
```bash
curl -X POST "http://localhost:8000/api/simple-virtual-try-on" \
  -F "person_image=@uploads/simple_person.jpg" \
  -F "garment_image=@uploads/simple_garment.jpg" \
  --output result.png
```

#### Advanced Try-On (Requires Model Checkpoints)
```bash
POST /api/virtual-try-on
```

**Parameters:**
- `category`: Clothing category ("upper", "lower", "dress")
- `gender`: Person's gender ("male", "female")
- `person_image`: Image file of the person
- `garment_image`: Image file of the clothing item
- `enable_analysis`: Enable AI analysis (optional)

### Health Check
```bash
GET /health
```

### Performance Metrics
```bash
GET /performance
```

## 🏗️ Architecture

### Core Components

1. **Simple Try-On (`simple_tryon.py`)**
   - Basic image processing using OpenCV and PIL
   - No external model dependencies
   - Fast processing for immediate results

2. **Advanced Try-On (`inference.py`)**
   - Full VITON-HD implementation
   - High-quality results with proper human parsing
   - Requires pre-trained model checkpoints

3. **Preprocessing Modules**
   - `upper_body.py`: VITON-HD preprocessing pipeline
   - `lower_body_dress.py`: Dress-Code preprocessing pipeline

4. **API Layer (`main.py`)**
   - FastAPI-based REST API
   - File upload handling
   - Response streaming

### Data Flow

```
Input Images → Preprocessing → Model Inference → Post-processing → Result Image
     ↓              ↓               ↓              ↓               ↓
Person Image → Human Parsing → Virtual Try-On → Enhancement → Final Output
Garment Image → Garment Mask → Cloth Warping → Blending → Response
```

## 📁 Project Structure

```
FITMI-Backend/
├── scripts/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── inference.py         # Advanced inference engine
│   │   ├── simple_tryon.py      # Simple fallback implementation
│   │   ├── config.py            # Configuration settings
│   │   ├── utils.py             # Utility functions
│   │   └── routers/
│   │       ├── upper_body.py    # Upper body preprocessing
│   │       └── lower_body_dress.py
│   └── preprocess.py            # Data preprocessing scripts
├── data/
│   ├── viton_hd/               # VITON-HD models and data
│   └── dress_code/             # Dress-Code models and data
├── uploads/                    # Test images and uploads
├── cache/                      # Model cache
├── logs/                       # Application logs
├── requirements.txt            # Python dependencies
├── setup.py                    # Setup script
├── simple_test.py             # Quick test script
├── test_virtual_tryon.py      # Comprehensive test suite
└── README.md                   # This file
```

## 🛠️ Installation Details

### System Requirements

- **Python**: 3.8 or higher
- **Memory**: 8GB RAM minimum (16GB recommended)
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
- **Storage**: 5GB free space for models and cache

### Dependencies

#### Core Dependencies
- PyTorch (for deep learning models)
- OpenCV (for image processing)
- PIL/Pillow (for image manipulation)
- NumPy (for numerical operations)

#### API Dependencies
- FastAPI (for REST API)
- Uvicorn (for ASGI server)
- Pydantic (for data validation)

#### Optional Dependencies
- MediaPipe (for advanced pose estimation)
- TorchGeometry (for geometric transformations)
- Detectron2 (for human parsing)

## 🧪 Testing

### Quick Test
```bash
python simple_test.py
```
- Tests basic functionality immediately
- No model setup required
- Creates sample images and processes them

### Comprehensive Test
```bash
python test_virtual_tryon.py
```
- Tests all components
- Validates model loading
- Tests API endpoints
- Requires full setup

### API Testing
```bash
# Start server first
python scripts/app/main.py

# In another terminal, test endpoints
curl http://localhost:8000/health
curl http://localhost:8000/performance
```

## 🎯 Usage Examples

### Python Script Usage
```python
from simple_tryon import SimpleVirtualTryOn
from PIL import Image

# Initialize
tryon = SimpleVirtualTryOn()

# Load images
person_img = Image.open("person.jpg")
garment_img = Image.open("garment.jpg")

# Perform try-on
result = tryon.virtual_try_on(person_img, garment_img)

# Save result
result.save("result.jpg")
```

### API Usage (Python)
```python
import requests

# Simple try-on
with open("person.jpg", "rb") as person_file, \
     open("garment.jpg", "rb") as garment_file:
    
    files = {
        'person_image': person_file,
        'garment_image': garment_file
    }
    
    response = requests.post(
        "http://localhost:8000/api/simple-virtual-try-on",
        files=files
    )
    
    if response.status_code == 200:
        with open("result.png", "wb") as f:
            f.write(response.content)
```

### API Usage (JavaScript)
```javascript
const formData = new FormData();
formData.append('person_image', personFile);
formData.append('garment_image', garmentFile);

fetch('http://localhost:8000/api/simple-virtual-try-on', {
    method: 'POST',
    body: formData
})
.then(response => response.blob())
.then(blob => {
    const url = URL.createObjectURL(blob);
    document.getElementById('result').src = url;
});
```

## 🔧 Troubleshooting

### Common Issues

1. **"No module named 'mediapipe'"**
   - Solution: Use simple_test.py instead, which doesn't require MediaPipe
   - Or install MediaPipe: `pip install mediapipe`

2. **"Models not loaded properly"**
   - Solution: Download VITON-HD checkpoints and place in correct directory
   - Fallback: System will automatically use simple implementation

3. **"CUDA out of memory"**
   - Solution: Reduce batch size in config.py
   - Or use CPU: Set `DEVICE=cpu` in configuration

4. **Poor fitting quality**
   - Check image quality (use high-resolution images)
   - Ensure person is facing forward
   - Use garments with clear backgrounds

### Debug Information

The system saves debug images during processing:
- `debug_human_mask.png`: Human segmentation
- `debug_garment_mask.png`: Garment mask
- `agnostic.png`: Person without original clothing
- `pose_map.png`: Pose keypoints visualization

## 📈 Performance Tips

1. **Use GPU**: Significantly faster than CPU
2. **Optimize Image Size**: Use 768x1024 for best results
3. **Batch Processing**: Process multiple requests together
4. **Caching**: Enable caching for repeated requests
5. **Preprocessing**: Use properly preprocessed images

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is for research and educational purposes. Please respect the licenses of the underlying models (VITON-HD, etc.).

## 🆘 Support

If you encounter issues:

1. Run `python simple_test.py` for immediate testing
2. Check the debug images in `uploads/` directory
3. Review logs in `logs/` directory
4. Ensure all dependencies are installed

## 🔮 Future Improvements

- [ ] Integration with more advanced models (StableVITON, etc.)
- [ ] Real-time video try-on
- [ ] 3D garment simulation
- [ ] Advanced body measurements
- [ ] Style recommendation engine
- [ ] Mobile app integration

---

**Happy Virtual Try-On! 👗✨**
