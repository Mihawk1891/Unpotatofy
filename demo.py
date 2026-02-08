import cv2
import numpy as np
from pathlib import Path
import json


class DemoImageAnalyzer:
    """Demo analyzer using classical CV techniques."""

    def __init__(self):
        self.blur_threshold = 100.0
        self.grayscale_threshold = 10.0

    def detect_blur(self, image):
        """Detect blur using Laplacian variance."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()

        is_blurred = variance < self.blur_threshold
        return is_blurred, float(variance)

    def detect_grayscale(self, image):
        """Detect if image is grayscale."""
        if len(image.shape) == 2:
            return True, 0.0

        if image.shape[2] == 1:
            return True, 0.0

        channel_means = np.mean(image, axis=(0, 1))
        color_variance = np.var(channel_means)

        is_grayscale = color_variance < self.grayscale_threshold
        return is_grayscale, float(color_variance)

    def analyze_resolution(self, image):
        """Analyze image resolution."""
        height, width = image.shape[:2]
        total_pixels = height * width
        needs_upscaling = total_pixels < 1_000_000

        return {
            'width': width,
            'height': height,
            'total_pixels': total_pixels,
            'needs_upscaling': needs_upscaling,
            'recommended_scale': 2 if needs_upscaling else 1
        }

    def analyze(self, image):
        """Complete analysis."""
        is_blurred, blur_score = self.detect_blur(image)
        is_grayscale, color_var = self.detect_grayscale(image)
        resolution_info = self.analyze_resolution(image)

        analysis = {
            'blur': {
                'is_blurred': is_blurred,
                'score': blur_score,
                'needs_deblurring': is_blurred
            },
            'color': {
                'is_grayscale': is_grayscale,
                'variance': color_var,
                'needs_colorization': is_grayscale
            },
            'resolution': resolution_info,
            'pipeline_steps': []
        }

        if is_blurred:
            analysis['pipeline_steps'].append('deblur')
        analysis['pipeline_steps'].append('super_resolution')
        if is_grayscale:
            analysis['pipeline_steps'].append('colorize')

        return analysis


class DemoImageEnhancer:
    """Demo enhancer using classical CV techniques."""

    def deblur(self, image):
        """Simulate deblurring using unsharp masking."""
        print("  → Applying classical unsharp mask (deblurring simulation)...")

        # Create Gaussian blur
        gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)

        # Unsharp mask
        sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)

        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def super_resolve(self, image, scale=2):
        """Simulate super-resolution using bicubic interpolation."""
        print(f"  → Applying bicubic upscaling (x{scale}) with edge enhancement...")

        h, w = image.shape[:2]

        # Bicubic upscaling
        upscaled = cv2.resize(
            image,
            (w * scale, h * scale),
            interpolation=cv2.INTER_CUBIC
        )

        # Edge enhancement
        if len(upscaled.shape) == 3:
            gray = cv2.cvtColor(upscaled, cv2.COLOR_RGB2GRAY)
        else:
            gray = upscaled

        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, None)
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB) if len(upscaled.shape) == 3 else edges

        enhanced = cv2.addWeighted(upscaled, 1.0, edges_3ch, 0.1, 0)

        return np.clip(enhanced, 0, 255).astype(np.uint8)

    def colorize(self, image):
        """Simulate colorization using sepia tone."""
        print("  → Applying sepia tone (colorization simulation)...")

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # Sepia transformation matrix
        sepia_kernel = np.array([
            [0.272, 0.534, 0.131],
            [0.349, 0.686, 0.168],
            [0.393, 0.769, 0.189]
        ])

        # Apply sepia
        colorized = cv2.transform(image, sepia_kernel.T)

        return np.clip(colorized, 0, 255).astype(np.uint8)


def create_test_images():
    """Create sample test images for demonstration."""
    output_dir = Path("demo_images")
    output_dir.mkdir(exist_ok=True)

    print("Creating test images...")

    # 1. Sharp color image
    sharp = np.zeros((400, 600, 3), dtype=np.uint8)
    cv2.rectangle(sharp, (50, 50), (550, 350), (255, 100, 100), -1)
    cv2.circle(sharp, (300, 200), 80, (100, 255, 100), -1)
    cv2.putText(sharp, "SHARP COLOR", (150, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    cv2.imwrite(str(output_dir / "sharp_color.jpg"),
                cv2.cvtColor(sharp, cv2.COLOR_RGB2BGR))

    # 2. Blurred color image
    blurred = cv2.GaussianBlur(sharp, (25, 25), 0)
    cv2.imwrite(str(output_dir / "blurred_color.jpg"),
                cv2.cvtColor(blurred, cv2.COLOR_RGB2BGR))

    # 3. Grayscale sharp image
    gray = cv2.cvtColor(sharp, cv2.COLOR_RGB2GRAY)
    cv2.imwrite(str(output_dir / "sharp_grayscale.jpg"), gray)

    # 4. Low resolution image
    low_res = cv2.resize(sharp, (200, 133))
    cv2.imwrite(str(output_dir / "low_resolution.jpg"),
                cv2.cvtColor(low_res, cv2.COLOR_RGB2BGR))

    # 5. Combined challenge (blurred + grayscale + low-res)
    challenge = cv2.resize(gray, (200, 133))
    challenge = cv2.GaussianBlur(challenge, (15, 15), 0)
    cv2.imwrite(str(output_dir / "challenge.jpg"), challenge)

    print(f"✓ Created 5 test images in {output_dir}/")
    return output_dir


def demo_pipeline(image_path, output_dir):
    """Demonstrate the enhancement pipeline."""
    print(f"\n{'=' * 70}")
    print(f"Processing: {Path(image_path).name}")
    print(f"{'=' * 70}\n")

    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Analyze
    analyzer = DemoImageAnalyzer()
    analysis = analyzer.analyze(image_rgb)

    print("📊 ANALYSIS RESULTS:")
    print(f"  Resolution: {analysis['resolution']['width']}x{analysis['resolution']['height']} " +
          f"({analysis['resolution']['total_pixels']:,} pixels)")
    print(f"  Blur Score: {analysis['blur']['score']:.2f} " +
          f"({'BLURRED ❌' if analysis['blur']['is_blurred'] else 'SHARP ✓'})")
    print(f"  Color Variance: {analysis['color']['variance']:.2f} " +
          f"({'GRAYSCALE' if analysis['color']['is_grayscale'] else 'COLOR ✓'})")

    print(f"\n📋 PIPELINE: {' → '.join(analysis['pipeline_steps'])}")
    print()

    # Process
    enhancer = DemoImageEnhancer()
    current_image = image_rgb.copy()

    for i, step in enumerate(analysis['pipeline_steps'], 1):
        print(f"[{i}/{len(analysis['pipeline_steps'])}] {step.upper()}")

        if step == 'deblur':
            current_image = enhancer.deblur(current_image)
        elif step == 'super_resolution':
            scale = analysis['resolution']['recommended_scale']
            current_image = enhancer.super_resolve(current_image, scale)
        elif step == 'colorize':
            current_image = enhancer.colorize(current_image)

        print(f"     Output size: {current_image.shape[1]}x{current_image.shape[0]}")

    # Save results
    output_path = output_dir / f"{Path(image_path).stem}_enhanced.jpg"
    cv2.imwrite(str(output_path), cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR))

    # Save analysis
    analysis_path = output_dir / f"{Path(image_path).stem}_analysis.json"

    # Convert numpy bools to Python bools for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(item) for item in obj]
        elif isinstance(obj, (np.bool_, np.integer)):
            return bool(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return obj

    analysis_json = convert_for_json(analysis)

    with open(analysis_path, 'w') as f:
        json.dump(analysis_json, f, indent=2)

    print(f"\n✓ COMPLETE")
    print(f"  Enhanced: {output_path}")
    print(f"  Analysis: {analysis_path}")


def main():
    """Run the demo."""
    print("\n" + "=" * 70)
    print("IMAGE ENHANCEMENT SYSTEM - DEMO")
    print("=" * 70)
    print("\nThis demo uses classical CV techniques to simulate the pipeline.")
    print("Replace with actual GAN models for production use.")
    print("=" * 70)

    # Create test images
    test_dir = create_test_images()

    # Create output directory
    output_dir = Path("demo_results")
    output_dir.mkdir(exist_ok=True)

    # Process all test images
    print(f"\n{'=' * 70}")
    print("PROCESSING TEST IMAGES")
    print(f"{'=' * 70}")

    for image_path in sorted(test_dir.glob("*.jpg")):
        demo_pipeline(image_path, output_dir)

    print("DEMO COMPLETE")
    print(f"\nResults saved to: {output_dir}/")
    print("\nTest image scenarios:")
    print("  1. sharp_color.jpg       - No blur, color → SR only")
    print("  2. blurred_color.jpg     - Blur, color → Deblur + SR")
    print("  3. sharp_grayscale.jpg   - No blur, grayscale → SR + Colorize")
    print("  4. low_resolution.jpg    - Low-res → SR x2")
    print("  5. challenge.jpg         - All issues → Full pipeline")
    print("\nNext steps:")
    print("  1. Review demo_results/ to see enhancements")
    print("  2. Check *_analysis.json files for pipeline decisions")
    print("  3. Download GAN models for production quality")
    print("  4. Run: python image_enhancer.py <your_image.jpg>")
    print()


if __name__ == "__main__":
    main()