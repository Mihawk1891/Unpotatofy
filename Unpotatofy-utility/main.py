import os
import json
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from datetime import datetime


class ImageAnalyzer:
    """Analyzes image quality to determine which enhancements are needed."""

    def __init__(self):
        self.blur_threshold = 100.0  # Laplacian variance threshold
        self.grayscale_threshold = 10.0  # Color variance threshold

    def detect_blur(self, image) -> Tuple[bool, float]:
        """
        Detect if image is blurred using Laplacian variance.

        Args:
            image: numpy array (H, W, C) or (H, W)

        Returns:
            Tuple of (is_blurred, blur_score)
        """
        try:
            import cv2
            import numpy as np

            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image

            # Calculate Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()

            is_blurred = variance < self.blur_threshold

            return is_blurred, float(variance)

        except Exception as e:
            print(f"Blur detection failed: {e}")
            return False, 0.0

    def detect_grayscale(self, image) -> Tuple[bool, float]:
        """
        Detect if image is grayscale/black-and-white.

        Args:
            image: numpy array (H, W, C)

        Returns:
            Tuple of (is_grayscale, color_variance)
        """
        try:
            import numpy as np

            if len(image.shape) == 2:
                return True, 0.0

            if image.shape[2] == 1:
                return True, 0.0

            # Calculate variance across color channels
            channel_means = np.mean(image, axis=(0, 1))
            color_variance = np.var(channel_means)

            is_grayscale = color_variance < self.grayscale_threshold

            return is_grayscale, float(color_variance)

        except Exception as e:
            print(f"Grayscale detection failed: {e}")
            return False, 0.0

    def analyze_resolution(self, image) -> Dict[str, any]:
        """Analyze image resolution and recommend upscaling."""
        import numpy as np

        height, width = image.shape[:2]
        total_pixels = height * width

        # Determine if upscaling is beneficial
        needs_upscaling = total_pixels < 1_000_000  # Less than 1MP

        return {
            'width': width,
            'height': height,
            'total_pixels': total_pixels,
            'needs_upscaling': needs_upscaling,
            'recommended_scale': 2 if needs_upscaling else 1
        }

    def analyze(self, image) -> Dict:
        """
        Complete image analysis to determine enhancement pipeline.

        Returns:
            Dictionary with analysis results and recommendations
        """
        is_blurred, blur_score = self.detect_blur(image)
        is_grayscale, color_var = self.detect_grayscale(image)
        resolution_info = self.analyze_resolution(image)

        analysis = {
            'timestamp': datetime.now().isoformat(),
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

        # Build recommended pipeline
        if is_blurred:
            analysis['pipeline_steps'].append('deblur')

        analysis['pipeline_steps'].append('super_resolution')

        if is_grayscale:
            analysis['pipeline_steps'].append('colorize')

        return analysis


class ModelManager:
    """Manages loading and memory management of enhancement models."""

    def __init__(self, models_dir: str = "models", device: str = "auto"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.device = self._setup_device(device)
        self.loaded_models = {}

    def _setup_device(self, device: str) -> str:
        """Setup computation device (CPU/CUDA)."""
        try:
            import torch

            if device == "auto":
                if torch.cuda.is_available():
                    # Check GPU memory
                    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                    if gpu_mem >= 4:
                        return "cuda"
                return "cpu"
            return device

        except ImportError:
            print("PyTorch not available, using CPU simulation mode")
            return "cpu"

    def load_model(self, model_type: str):
        """Load a specific model type."""
        if model_type in self.loaded_models:
            return self.loaded_models[model_type]

        model_path = self.models_dir / f"{model_type}.pth"

        if not model_path.exists():
            print(f"Model {model_type} not found at {model_path}")
            print(f"Please download the model and place it in {self.models_dir}")
            return None

        try:
            import torch

            # Load with memory mapping to save RAM
            model = torch.load(
                model_path,
                map_location=self.device,
                weights_only=False
            )

            if hasattr(model, 'eval'):
                model.eval()

            self.loaded_models[model_type] = model
            print(f"✓ Loaded {model_type} model on {self.device}")

            return model

        except Exception as e:
            print(f"Failed to load {model_type}: {e}")
            return None

    def unload_model(self, model_type: str):
        """Unload a model to free memory."""
        if model_type in self.loaded_models:
            del self.loaded_models[model_type]

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            print(f"✓ Unloaded {model_type} model")

    def clear_all(self):
        """Clear all loaded models."""
        for model_type in list(self.loaded_models.keys()):
            self.unload_model(model_type)


class ImageEnhancer:
    """Applies enhancement operations using loaded models."""

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def deblur(self, image):
        """
        Remove blur from image using deblurring GAN.
        Recommended model: DeblurGAN-v2 or NAFNet
        """
        try:
            import torch
            import numpy as np

            model = self.model_manager.load_model("deblur")
            if model is None:
                print("⚠ Deblur model not available, skipping")
                return image

            # Prepare input
            input_tensor = self._prepare_input(image)

            with torch.no_grad():
                output = model(input_tensor)

            result = self._postprocess_output(output)

            # Unload to save memory
            self.model_manager.unload_model("deblur")

            return result

        except Exception as e:
            print(f"Deblurring failed: {e}")
            return image

    def super_resolve(self, image, scale: int = 2):
        """
        Enhance resolution and details.
        Recommended model: Real-ESRGAN (lightweight version) or SwinIR
        """
        try:
            import torch
            import numpy as np

            model = self.model_manager.load_model("super_resolution")
            if model is None:
                print("⚠ Super-resolution model not available, skipping")
                return image

            # Prepare input
            input_tensor = self._prepare_input(image)

            with torch.no_grad():
                output = model(input_tensor)

            result = self._postprocess_output(output)

            # Unload to save memory
            self.model_manager.unload_model("super_resolution")

            return result

        except Exception as e:
            print(f"Super-resolution failed: {e}")
            return image

    def colorize(self, image):
        """
        Colorize grayscale images.
        Recommended model: DeOldify or ChromaGAN
        """
        try:
            import torch
            import numpy as np

            model = self.model_manager.load_model("colorization")
            if model is None:
                print("⚠ Colorization model not available, skipping")
                return image

            # Convert to grayscale if needed (model expects 1 channel)
            if len(image.shape) == 3 and image.shape[2] == 3:
                import cv2
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                gray = np.expand_dims(gray, axis=2)
            else:
                gray = image

            # Prepare input
            input_tensor = self._prepare_input(gray)

            with torch.no_grad():
                output = model(input_tensor)

            result = self._postprocess_output(output)

            # Unload to save memory
            self.model_manager.unload_model("colorization")

            return result

        except Exception as e:
            print(f"Colorization failed: {e}")
            return image

    def _prepare_input(self, image):
        """Convert numpy image to tensor."""
        import torch
        import numpy as np

        # Normalize to [0, 1]
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0

        # Convert to CHW format
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=0)
        else:
            image = np.transpose(image, (2, 0, 1))

        # Add batch dimension and convert to tensor
        tensor = torch.from_numpy(image).unsqueeze(0)

        return tensor.to(self.model_manager.device)

    def _postprocess_output(self, tensor):
        """Convert tensor output back to numpy image."""
        import numpy as np

        # Remove batch dimension and convert to numpy
        output = tensor.squeeze(0).cpu().numpy()

        # Convert from CHW to HWC
        if output.shape[0] in [1, 3]:
            output = np.transpose(output, (1, 2, 0))

        # Clip and convert to uint8
        output = np.clip(output * 255.0, 0, 255).astype(np.uint8)

        if output.shape[2] == 1:
            output = output.squeeze(2)

        return output


class ImageEnhancementPipeline:
    """Main pipeline orchestrating the enhancement process."""

    def __init__(self, models_dir: str = "models", device: str = "auto"):
        self.analyzer = ImageAnalyzer()
        self.model_manager = ModelManager(models_dir, device)
        self.enhancer = ImageEnhancer(self.model_manager)

    def process(self, image_path: str, output_path: str = None,
                save_intermediate: bool = False) -> Dict:
        """
        Process an image through the enhancement pipeline.

        Args:
            image_path: Path to input image
            output_path: Path for output image (optional)
            save_intermediate: Save intermediate results

        Returns:
            Dictionary with processing results and metadata
        """
        import cv2
        import numpy as np
        from pathlib import Path

        print(f"\n{'=' * 60}")
        print(f"Processing: {Path(image_path).name}")
        print(f"{'=' * 60}\n")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_image = image.copy()

        # Analyze image
        print("📊 Analyzing image...")
        analysis = self.analyzer.analyze(image)

        print(f"\nAnalysis Results:")
        print(f"  Resolution: {analysis['resolution']['width']}x{analysis['resolution']['height']}")
        print(f"  Blur Score: {analysis['blur']['score']:.2f} " +
              f"({'BLURRED' if analysis['blur']['is_blurred'] else 'SHARP'})")
        print(f"  Color Variance: {analysis['color']['variance']:.2f} " +
              f"({'GRAYSCALE' if analysis['color']['is_grayscale'] else 'COLOR'})")
        print(f"\n📋 Pipeline Steps: {' → '.join(analysis['pipeline_steps'])}\n")

        # Process through pipeline
        results = {
            'input_path': image_path,
            'analysis': analysis,
            'steps_applied': [],
            'intermediate_results': {}
        }

        current_image = image
        step_num = 1

        for step in analysis['pipeline_steps']:
            print(f"[{step_num}/{len(analysis['pipeline_steps'])}] Applying {step}...")

            if step == 'deblur':
                current_image = self.enhancer.deblur(current_image)
                results['steps_applied'].append('deblur')

            elif step == 'super_resolution':
                scale = analysis['resolution']['recommended_scale']
                current_image = self.enhancer.super_resolve(current_image, scale)
                results['steps_applied'].append(f'super_resolution_x{scale}')

            elif step == 'colorize':
                current_image = self.enhancer.colorize(current_image)
                results['steps_applied'].append('colorize')

            if save_intermediate:
                results['intermediate_results'][step] = current_image.copy()

            step_num += 1

        # Save output
        if output_path is None:
            input_path = Path(image_path)
            output_path = input_path.parent / f"{input_path.stem}_enhanced{input_path.suffix}"

        output_image = cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), output_image)

        results['output_path'] = str(output_path)

        print(f"\n✓ Enhancement complete!")
        print(f"  Saved to: {output_path}")
        print(f"  Steps applied: {len(results['steps_applied'])}")

        # Clean up
        self.model_manager.clear_all()

        return results

    def batch_process(self, input_dir: str, output_dir: str = None,
                      file_extensions: List[str] = None) -> List[Dict]:
        """
        Process multiple images in a directory.

        Args:
            input_dir: Directory containing input images
            output_dir: Directory for output images
            file_extensions: List of file extensions to process

        Returns:
            List of result dictionaries
        """
        from pathlib import Path

        if file_extensions is None:
            file_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

        input_path = Path(input_dir)
        if output_dir is None:
            output_dir = input_path / "enhanced"

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Find all images
        image_files = []
        for ext in file_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))

        print(f"\nFound {len(image_files)} images to process")

        results = []
        for i, image_file in enumerate(image_files, 1):
            print(f"\n{'=' * 60}")
            print(f"Batch Progress: {i}/{len(image_files)}")
            print(f"{'=' * 60}")

            try:
                output_file = output_path / f"{image_file.stem}_enhanced{image_file.suffix}"
                result = self.process(str(image_file), str(output_file))
                results.append(result)

            except Exception as e:
                print(f"❌ Failed to process {image_file.name}: {e}")
                results.append({
                    'input_path': str(image_file),
                    'error': str(e)
                })

        # Save batch summary
        summary_path = output_path / "batch_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\n{'=' * 60}")
        print(f"Batch Processing Complete")
        print(f"  Total: {len(results)}")
        print(f"  Successful: {sum(1 for r in results if 'error' not in r)}")
        print(f"  Failed: {sum(1 for r in results if 'error' in r)}")
        print(f"  Summary: {summary_path}")
        print(f"{'=' * 60}\n")

        return results


def main():
    """Example usage of the image enhancement pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Local Image Enhancement System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single image
  python main.py input.jpg

  # Process with specific output path
  python main.py input.jpg -o output.jpg

  # Batch process directory
  python main.py -d ./images -o ./enhanced

  # Use CPU only
  python main.py input.jpg --device cpu
        """
    )

    parser.add_argument('input', nargs='?', help='Input image path')
    parser.add_argument('-o', '--output', help='Output image path')
    parser.add_argument('-d', '--directory', help='Process all images in directory')
    parser.add_argument('-m', '--models-dir', default='models',
                        help='Directory containing model files')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                        help='Device to use for processing')
    parser.add_argument('--save-intermediate', action='store_true',
                        help='Save intermediate results')

    args = parser.parse_args()

    # Create pipeline
    pipeline = ImageEnhancementPipeline(
        models_dir=args.models_dir,
        device=args.device
    )

    # Process
    if args.directory:
        pipeline.batch_process(args.directory, args.output)
    elif args.input:
        pipeline.process(args.input, args.output, args.save_intermediate)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()