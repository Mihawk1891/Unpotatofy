# Unpotatofy - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Verify Installation
```bash
bash setup.ps1
```

### Step 2: Run Demo
```bash
python3 demo.py
```
This creates test images and processes them to demonstrate the system.

### Step 3: Test Your Own Image
```bash
# Basic usage
python3 main.py your_image.jpg

# Specify output
python3 main.py input.jpg -o enhanced_output.jpg

# Batch process a folder
python3 main.py -d ./my_photos -o ./enhanced_photos
```

## 📊 What It Does

The system analyzes each image and automatically applies only the necessary enhancements:

```
┌─────────────────┐
│  Input Image    │
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Blur Check     │  Laplacian Variance < 100?
│  ✓ Blurred      │  → Apply Deblurring
│  ✗ Sharp        │  → Skip Deblurring
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Resolution     │  Always Applied
│  Enhancement    │  → Super-Resolution (2x)
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│  Color Check    │  Channel Variance < 10?
│  ✓ Grayscale    │  → Apply Colorization
│  ✗ Color        │  → Skip Colorization
└────────┬────────┘
         │
         ↓
┌─────────────────┐
│ Enhanced Output │
└─────────────────┘
```

## 🎯 System Features

### Intelligent Analysis
- **Blur Detection**: Uses Laplacian variance to detect motion blur and defocus
- **Color Detection**: Analyzes channel variance to identify grayscale images
- **Resolution Analysis**: Determines if upscaling would be beneficial

### Conditional Processing
Only applies enhancements that are needed:
- Blurred images → Get deblurred
- Low-res images → Get upscaled 2x
- Grayscale images → Get colorized
- Sharp color images → Only get detail enhancement

### Memory Efficient
- Loads one model at a time
- Automatically unloads models after use
- Clears GPU cache between steps
- Works on 4GB GPU, 16GB RAM systems

## 📁 File Structure

```
Unpotatofy/
├── image_enhancer.py        # Main pipeline
├── model_integration.py     # Model setup guide
├── demo.py                  # Interactive demo
├── test_system.py          # Test suite
├── setup.sh                # Setup script
├── README.md               # Full documentation
├── QUICKSTART.md           # This file
│
├── models/                 # Place downloaded models here
│   ├── deblur.pth         # NAFNet (50MB)
│   ├── super_resolution.pth  # Real-ESRGAN (17MB)
│   └── colorization.pth   # DeOldify (120MB)
│
├── input_images/           # Your input images
├── output_images/          # Enhanced outputs
└── demo_results/           # Demo output files
```

## 💾 Model Download (Optional but Recommended)

For production-quality results, download the GAN models:

```bash
cd models

# Deblurring (50MB)
wget https://github.com/megvii-research/NAFNet/releases/download/v1.0/NAFNet-GoPro-width64.pth -O deblur.pth

# Super-Resolution (17MB)
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth -O super_resolution.pth

# Colorization (120MB)
wget https://data.deepai.org/deoldify/ColorizeStable_gen.pth -O colorization.pth

cd ..
```

**Note**: Demo works without models using classical CV techniques. Real GAN models provide much better quality.

## 🔧 Configuration

### Adjust Detection Thresholds

Edit thresholds in your Python code:

```python
from image_enhancer import ImageAnalyzer

analyzer = ImageAnalyzer()
analyzer.blur_threshold = 150.0      # Default: 100.0 (higher = more sensitive)
analyzer.grayscale_threshold = 15.0  # Default: 10.0 (higher = more sensitive)
```

### Choose GPU or CPU

```bash
# Auto-select (default)
python3 main.py image.jpg

# Force CPU mode
python3 main.py image.jpg --device cpu

# Force GPU mode
python3 main.py image.jpg --device cuda
```

## 📈 Performance

### With Classical CV (Demo Mode)
- 512x512 image: ~0.02s
- 1024x1024 image: ~0.08s
- Very fast but lower quality

### With GAN Models (GPU)
- 512x512 image: ~3.5s
- 1024x1024 image: ~11s
- High quality restoration

### With GAN Models (CPU)
- 512x512 image: ~35s
- 1024x1024 image: ~113s
- High quality but slower

## 🧪 Testing

Run the test suite to verify everything works:

```bash
python3 test_system.py
```

This tests:
- ✓ Blur detection accuracy
- ✓ Grayscale detection accuracy
- ✓ Resolution analysis
- ✓ Pipeline decision logic
- ✓ Memory management
- ✓ Processing speed

## 📖 Examples

### Example 1: Old Family Photo
```bash
# Scan: old_family_photo.jpg (blurred, grayscale, low-res)
python3 main.py old_family_photo.jpg

# Output: Deblurred + Upscaled 2x + Colorized
```

### Example 2: Screenshot
```bash
# Screenshot: game_screenshot.jpg (sharp, color, low-res)
python3 main.py game_screenshot.jpg

# Output: Upscaled 2x only
```

### Example 3: Batch Processing
```bash
# Process entire vacation album
python3 main.py -d ./vacation_photos -o ./enhanced_vacation

# Creates enhanced_vacation/ with all processed images
```

## 🐛 Troubleshooting

### "Model not found"
- Download models to `models/` directory
- Or run in demo mode (uses classical CV)

### "Out of memory"
- Use CPU mode: `--device cpu`
- Process smaller images
- Close other applications

### "Slow processing"
- Normal on CPU (30-200s per image)
- Use GPU for 10-20x speedup
- Reduce image size before processing

## 📚 Learn More

- **Full Documentation**: See `README.md`
- **Model Details**: See `model_integration.py`
- **API Reference**: See docstrings in `image_enhancer.py`

## 🎓 Understanding the Analysis

When you process an image, you'll see output like:

```
📊 ANALYSIS RESULTS:
  Resolution: 800x600 (480,000 pixels)
  Blur Score: 45.23 (BLURRED ❌)
  Color Variance: 1250.45 (COLOR ✓)

📋 PIPELINE: deblur → super_resolution
```

**Interpretation**:
- **Blur Score < 100**: Image is blurred → needs deblurring
- **Blur Score > 100**: Image is sharp → skip deblurring
- **Color Variance < 10**: Grayscale → needs colorization
- **Color Variance > 10**: Color image → skip colorization
- **Pixels < 1M**: Low resolution → recommend 2x upscaling

## 🎯 Best Practices

### For Old Photos
1. Scan at highest DPI possible
2. Save as JPEG or PNG
3. Process with the system
4. Manually adjust colorization if needed

### For Screenshots/Digital Images
1. Save original quality
2. Let system auto-detect needs
3. Review enhanced vs original
4. Keep both versions

### For Batch Processing
1. Organize images in folders
2. Process one folder at a time
3. Review results in output folder
4. Keep original folder as backup

## ⚡ Pro Tips

1. **Test on a few images first** before batch processing
2. **Keep original images** - enhancement is not reversible
3. **Adjust thresholds** if detection is too sensitive/insensitive
4. **Use GPU** when available for 10-20x speed improvement
5. **Process in batches** of similar image types for consistency

## 🤝 Getting Help

If you encounter issues:

1. Check the test output: `python3 test_system.py`
2. Review demo results: `ls demo_results/`
3. Read the full documentation: `README.md`
4. Check model integration guide: `model_integration.py`

---

**Ready to enhance your images? Start with the demo!**

```bash
python3 demo.py
```