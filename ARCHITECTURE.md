# System Architecture

## Overview

The Unpotatofy System is built with a modular, pipeline-based architecture that enables conditional processing based on automatic image quality analysis.

## Core Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│                    Unpotatofy Pipeline                      │
└───────────────────────────────────────────────────────────────────┘
                                  │
                                  ↓
┌───────────────────────────────────────────────────────────────────┐
│                         INPUT LAYER                                │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  Image Loader                                               │  │
│  │  • Supports: JPG, PNG, BMP, TIFF                          │  │
│  │  • Color space: RGB conversion                             │  │
│  │  • Size validation                                         │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
                                  │
                                  ↓
┌───────────────────────────────────────────────────────────────────┐
│                       ANALYSIS LAYER                               │
│  ┌──────────────────┐  ┌──────────────────┐  ┌─────────────────┐ │
│  │ Blur Detection   │  │ Color Analysis   │  │ Resolution      │ │
│  │                  │  │                  │  │ Analysis        │ │
│  │ • Laplacian     │  │ • Channel        │  │                 │ │
│  │   Variance      │  │   Variance       │  │ • Pixel Count   │ │
│  │ • Threshold:    │  │ • Threshold:     │  │ • Upscale       │ │
│  │   100.0         │  │   10.0           │  │   Recommendation│ │
│  │                  │  │                  │  │                 │ │
│  │ Output:          │  │ Output:          │  │ Output:         │ │
│  │ is_blurred: bool │  │ is_gray: bool   │  │ needs_upscale:  │ │
│  │ score: float     │  │ variance: float  │  │ bool, scale: int│ │
│  └──────────────────┘  └──────────────────┘  └─────────────────┘ │
└───────────────────────────────────────────────────────────────────┘
                                  │
                                  ↓
┌───────────────────────────────────────────────────────────────────┐
│                    DECISION LAYER                                  │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  Pipeline Builder                                           │  │
│  │                                                             │  │
│  │  IF blur_score < 100.0:                                    │  │
│  │      steps.append('deblur')                                │  │
│  │                                                             │  │
│  │  ALWAYS:                                                    │  │
│  │      steps.append('super_resolution')                       │  │
│  │                                                             │  │
│  │  IF color_variance < 10.0:                                 │  │
│  │      steps.append('colorize')                              │  │
│  │                                                             │  │
│  │  Output: List[str] = ['deblur'?, 'super_resolution',       │  │
│  │                       'colorize'?]                          │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
                                  │
                                  ↓
┌───────────────────────────────────────────────────────────────────┐
│                     PROCESSING LAYER                               │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  FOR EACH step IN pipeline:                                 │  │
│  │                                                             │  │
│  │    ┌──────────────────────────────────────────┐            │  │
│  │    │ Model Manager                            │            │  │
│  │    │ • Load model from disk                  │            │  │
│  │    │ • Move to GPU/CPU                       │            │  │
│  │    │ • Track memory usage                    │            │  │
│  │    └──────────────────────────────────────────┘            │  │
│  │                     ↓                                       │  │
│  │    ┌──────────────────────────────────────────┐            │  │
│  │    │ Image Enhancer                          │            │  │
│  │    │ • Preprocess (normalize, tensorize)    │            │  │
│  │    │ • Forward pass through model           │            │  │
│  │    │ • Postprocess (denormalize, to numpy)  │            │  │
│  │    └──────────────────────────────────────────┘            │  │
│  │                     ↓                                       │  │
│  │    ┌──────────────────────────────────────────┐            │  │
│  │    │ Model Manager                            │            │  │
│  │    │ • Unload model                          │            │  │
│  │    │ • Clear GPU cache                       │            │  │
│  │    │ • Free memory                           │            │  │
│  │    └──────────────────────────────────────────┘            │  │
│  │                                                             │  │
│  │  NEXT step                                                  │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
                                  │
                                  ↓
┌───────────────────────────────────────────────────────────────────┐
│                        OUTPUT LAYER                                │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  Image Writer                                               │  │
│  │  • Save enhanced image                                      │  │
│  │  • Generate analysis JSON                                   │  │
│  │  • Optionally save intermediate results                     │  │
│  └─────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. ImageAnalyzer

**Purpose**: Analyze input images to determine quality issues

**Methods**:
- `detect_blur(image) → (is_blurred, score)`
  - Algorithm: Laplacian variance
  - Threshold: 100.0
  - Lower variance = more blur
  
- `detect_grayscale(image) → (is_grayscale, variance)`
  - Algorithm: Channel variance
  - Threshold: 10.0
  - Lower variance = less color

- `analyze_resolution(image) → dict`
  - Criterion: Total pixels < 1,000,000
  - Recommendation: 2x upscale if needed

- `analyze(image) → dict`
  - Comprehensive analysis
  - Builds recommended pipeline

### 2. ModelManager

**Purpose**: Manage model lifecycle and memory

**Features**:
- Lazy loading (load only when needed)
- Automatic device selection (CUDA/CPU)
- Sequential unloading (one model at a time)
- GPU cache clearing

**Methods**:
- `load_model(model_type) → model`
- `unload_model(model_type)`
- `clear_all()`

**Memory Strategy**:
```
Before: [Model A: 2GB]
Load B: [Model A: 2GB, Model B: 2GB] = 4GB
Unload A: [Model B: 2GB]
```

### 3. ImageEnhancer

**Purpose**: Apply enhancement operations

**Methods**:
- `deblur(image) → enhanced_image`
  - Model: NAFNet
  - Input: RGB image
  - Output: Deblurred RGB image

- `super_resolve(image, scale=2) → enhanced_image`
  - Model: Real-ESRGAN
  - Input: RGB image
  - Output: Upscaled image (2x or 4x)

- `colorize(image) → enhanced_image`
  - Model: DeOldify
  - Input: Grayscale image
  - Output: Colorized RGB image

**Processing Pipeline**:
```
Input (H, W, C) uint8
    ↓
Normalize [0, 1] float32
    ↓
Transpose to (C, H, W)
    ↓
Add batch dim (1, C, H, W)
    ↓
To tensor on device
    ↓
Model forward pass
    ↓
Remove batch dim
    ↓
Transpose to (H, W, C)
    ↓
Denormalize [0, 255] uint8
    ↓
Output (H', W', C) uint8
```

### 4. ImageEnhancementPipeline

**Purpose**: Orchestrate the entire workflow

**Flow**:
```python
def process(image_path):
    # 1. Load image
    image = load_image(image_path)
    
    # 2. Analyze
    analysis = analyzer.analyze(image)
    
    # 3. Build pipeline
    steps = analysis['pipeline_steps']
    
    # 4. Process sequentially
    current = image
    for step in steps:
        current = enhancer.apply(step, current)
    
    # 5. Save output
    save_image(current, output_path)
    
    return result
```

## Data Flow

### Single Image Processing

```
┌─────────────┐
│ user_photo  │
│   .jpg      │
└──────┬──────┘
       │
       ↓ [Load]
┌──────────────────┐
│ RGB Array        │
│ (800, 600, 3)   │
│ uint8            │
└──────┬───────────┘
       │
       ↓ [Analyze]
┌──────────────────┐
│ Analysis         │
│ • is_blurred: T  │
│ • is_gray: F     │
│ • needs_up: T    │
└──────┬───────────┘
       │
       ↓ [Build Pipeline]
┌──────────────────┐
│ Steps:           │
│ 1. deblur        │
│ 2. super_res     │
└──────┬───────────┘
       │
       ↓ [Step 1: Deblur]
┌──────────────────┐
│ Load NAFNet      │
│ Process image    │
│ Unload NAFNet    │
└──────┬───────────┘
       │
       ↓ [Deblurred Image]
┌──────────────────┐
│ (800, 600, 3)   │
└──────┬───────────┘
       │
       ↓ [Step 2: Super-Res]
┌──────────────────┐
│ Load Real-ESRGAN │
│ Process image    │
│ Unload model     │
└──────┬───────────┘
       │
       ↓ [Enhanced Image]
┌──────────────────┐
│ (1600, 1200, 3) │
└──────┬───────────┘
       │
       ↓ [Save]
┌──────────────────┐
│ enhanced_photo   │
│   .jpg           │
└──────────────────┘
```

### Batch Processing

```
┌─────────────────────┐
│ input_directory/    │
│ ├── img1.jpg        │
│ ├── img2.jpg        │
│ └── img3.jpg        │
└──────┬──────────────┘
       │
       ↓ [Scan]
┌──────────────────────┐
│ File List            │
│ [img1, img2, img3]  │
└──────┬───────────────┘
       │
       ↓ [For Each]
       │
       ├─→ Process img1 → save → clear memory
       │
       ├─→ Process img2 → save → clear memory
       │
       └─→ Process img3 → save → clear memory
       │
       ↓
┌─────────────────────┐
│ output_directory/   │
│ ├── img1_enh.jpg    │
│ ├── img2_enh.jpg    │
│ └── img3_enh.jpg    │
└─────────────────────┘
```

## Memory Management

### Peak Memory Usage (4GB GPU)

```
Baseline:                  500 MB
+ Input Image (1920x1080): 10 MB
+ Model (NAFNet):          1500 MB
+ Activations:             800 MB
+ Output Buffer:           20 MB
─────────────────────────────────
Total:                     2830 MB (within 4GB limit)
```

### Optimization Strategies

1. **Sequential Loading**
   - Only one model in memory at a time
   - Immediate unloading after use

2. **Tile Processing** (for very large images)
   ```python
   # Instead of processing 4K image at once
   # Process in 512x512 tiles
   for tile in split_image(image, tile_size=512):
       processed_tile = process(tile)
       merge_into_output(processed_tile)
   ```

3. **Mixed Precision**
   ```python
   model = model.half()  # FP32 → FP16
   # Reduces memory by ~50%
   ```

## Error Handling

### Graceful Degradation

```
Model Not Found
    ↓
Warn user
    ↓
Skip that step
    ↓
Continue with available enhancements
```

### Memory Overflow

```
CUDA Out of Memory
    ↓
Catch exception
    ↓
Clear cache
    ↓
Retry with CPU
    OR
    Process in smaller tiles
```

## Extension Points

### Adding New Enhancements

1. Create model wrapper:
```python
class NewEnhancer:
    def enhance(self, image):
        # Your enhancement logic
        return enhanced_image
```

2. Add to ImageEnhancer:
```python
def new_enhancement(self, image):
    model = self.model_manager.load_model("new_model")
    result = model(image)
    self.model_manager.unload_model("new_model")
    return result
```

3. Update analysis logic:
```python
def analyze(self, image):
    # ... existing analysis ...
    if some_condition:
        pipeline_steps.append('new_enhancement')
```

### Custom Analysis Metrics

```python
class CustomAnalyzer(ImageAnalyzer):
    def custom_check(self, image):
        # Your analysis logic
        return result
    
    def analyze(self, image):
        analysis = super().analyze(image)
        analysis['custom'] = self.custom_check(image)
        return analysis
```

## Performance Characteristics

### Time Complexity

- **Analysis**: O(H×W) - single pass per check
- **Deblur**: O(H×W) - per-pixel operations
- **Super-Resolution**: O(H×W×scale²) - upsampling
- **Colorization**: O(H×W) - per-pixel operations

### Space Complexity

- **Input**: O(H×W×C) - image storage
- **Intermediate**: O(H×W×C) - per step
- **Model Weights**: O(M) where M = model size (~50-120MB)
- **Activations**: O(H×W×F) where F = feature channels

## Scalability

### Horizontal Scaling (Multiple GPUs)

```python
# Not implemented but possible:
devices = ['cuda:0', 'cuda:1', 'cuda:2']
model_assignment = {
    'deblur': 'cuda:0',
    'super_resolution': 'cuda:1',
    'colorize': 'cuda:2'
}
```

### Vertical Scaling (Better Hardware)

- More GPU memory → Larger batch sizes
- More RAM → Larger images
- Better CPU → Faster preprocessing

## Testing Strategy

### Unit Tests
- Individual component testing
- Mock model loading
- Verify analysis logic

### Integration Tests
- End-to-end pipeline
- Multiple image types
- Error conditions

### Performance Tests
- Memory usage monitoring
- Speed benchmarks
- Batch processing tests

---

This architecture provides:
- ✓ Modularity: Easy to extend
- ✓ Efficiency: Memory-conscious design
- ✓ Robustness: Graceful error handling
- ✓ Maintainability: Clear separation of concerns