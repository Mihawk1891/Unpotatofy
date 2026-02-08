#!/bin/bash


echo "=================================================="
echo "Image Enhancement System - Setup"
echo "=================================================="
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "  Python version: $python_version"

# Create directory structure
echo ""
echo "Creating directory structure..."
mkdir -p models
mkdir -p input_images
mkdir -p output_images
mkdir -p logs
echo -e "${GREEN}✓ Directories created${NC}"

# Check if pip packages are installed
echo ""
echo "Checking dependencies..."

check_package() {
    python3 -c "import $1" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo -e "  ${GREEN}✓${NC} $1 installed"
        return 0
    else
        echo -e "  ${RED}✗${NC} $1 not installed"
        return 1
    fi
}

# Check each package
missing_packages=0

if ! check_package "cv2"; then
    echo "    Install with: pip install opencv-python"
    missing_packages=$((missing_packages + 1))
fi

if ! check_package "numpy"; then
    echo "    Install with: pip install numpy"
    missing_packages=$((missing_packages + 1))
fi

if ! check_package "PIL"; then
    echo "    Install with: pip install pillow"
    missing_packages=$((missing_packages + 1))
fi

# Optional packages
echo ""
echo "Checking optional dependencies..."

if ! check_package "torch"; then
    echo -e "  ${YELLOW}⚠${NC} PyTorch not installed (required for GAN models)"
    echo "    Install with: pip install torch torchvision"
fi

if ! check_package "skimage"; then
    echo -e "  ${YELLOW}⚠${NC} scikit-image not installed (optional, for metrics)"
    echo "    Install with: pip install scikit-image"
fi

# Summary
echo ""
echo "=================================================="
echo "Setup Summary"
echo "=================================================="
echo ""

if [ $missing_packages -eq 0 ]; then
    echo -e "${GREEN}✓ All required packages installed${NC}"
    echo ""
    echo "Next steps:"
    echo "  1. Download GAN models to models/ directory"
    echo "  2. Run demo: python3 demo.py"
    echo "  3. Process images: python3 image_enhancer.py input.jpg"
else
    echo -e "${RED}✗ Missing $missing_packages required packages${NC}"
    echo ""
    echo "Install missing packages with:"
    echo "  pip install opencv-python numpy pillow"
    echo ""
    echo "For GAN model support, also install:"
    echo "  pip install torch torchvision"
fi

echo ""
echo "=================================================="
echo "Directory Structure:"
echo "=================================================="
tree -L 1 -d 2>/dev/null || ls -la | grep "^d"

echo ""
echo "=================================================="
echo "Model Download Instructions"
echo "=================================================="
echo ""
echo "Download lightweight GAN models:"
echo ""
echo "1. Deblurring (NAFNet - 50MB):"
echo "   wget -O models/deblur.pth \\"
echo "     https://github.com/megvii-research/NAFNet/releases/download/v1.0/NAFNet-GoPro-width64.pth"
echo ""
echo "2. Super-Resolution (Real-ESRGAN - 17MB):"
echo "   wget -O models/super_resolution.pth \\"
echo "     https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
echo ""
echo "3. Colorization (DeOldify - 120MB):"
echo "   wget -O models/colorization.pth \\"
echo "     https://data.deepai.org/deoldify/ColorizeStable_gen.pth"
echo ""
echo "See model_integration.py for detailed instructions"
echo ""
echo "=================================================="