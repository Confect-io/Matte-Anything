"""
Standardized inference script for Matte-Anything
Structure: preprocess -> load_model -> infer -> post_process
"""
import os
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision.transforms import functional as F
from detectron2.config import LazyConfig, instantiate
from detectron2.checkpoint import DetectionCheckpointer


# ============================================================================
# 1. PREPROCESSING
# ============================================================================
def preprocess(image_paths, trimap_paths, device='cuda'):
    """
    Preprocess input images and trimaps for batch inference.

    Args:
        image_paths: List of image file paths
        trimap_paths: List of trimap file paths
        device: Device to load tensors to

    Returns:
        batched_inputs: Dictionary with batched 'image' and 'trimap' tensors
    """
    images = []
    trimaps = []

    for img_path, trimap_path in zip(image_paths, trimap_paths):
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = F.to_tensor(image)
        images.append(image)

        # Load trimap
        trimap = Image.open(trimap_path).convert('L')
        trimap = F.to_tensor(trimap)
        trimaps.append(trimap)

    # Stack into batches
    batched_inputs = {
        'image': torch.stack(images).to(device),
        'trimap': torch.stack(trimaps).to(device)
    }

    return batched_inputs


# ============================================================================
# 2. MODEL LOADING
# ============================================================================
def load_model(model_type='vit_b', checkpoint_path='./pretrained/ViTMatte_B_DIS.pth',
               config_path='./configs/matte_anything.py', device='cuda'):
    """
    Load the ViTMatte model with pretrained weights.

    Args:
        model_type: Model type ('vit_s' or 'vit_b')
        checkpoint_path: Path to checkpoint file
        config_path: Path to config file
        device: Device to load model to

    Returns:
        model: Loaded ViTMatte model in eval mode
    """
    # Load configuration
    cfg = LazyConfig.load(config_path)

    # Instantiate model
    model = instantiate(cfg.model)
    model.to(device)
    model.eval()

    # Load weights
    DetectionCheckpointer(model).load(checkpoint_path)

    return model


# ============================================================================
# 3. INFERENCE
# ============================================================================
def infer(model, batched_inputs):
    """
    Run inference on batched inputs.

    Args:
        model: Loaded ViTMatte model
        batched_inputs: Dictionary with 'image' and 'trimap' tensors

    Returns:
        outputs: Model outputs containing 'phas' (alpha matte predictions)
    """
    with torch.no_grad():
        outputs = model(batched_inputs)

    return outputs


# ============================================================================
# 4. POST-PROCESSING
# ============================================================================
def post_process(outputs, output_dir='./output', save_names=None):
    """
    Post-process model outputs to create final alpha mattes.

    Args:
        outputs: Model outputs from inference
        output_dir: Directory to save output images
        save_names: List of output filenames (without extension)

    Returns:
        alphas: List of alpha matte numpy arrays (values in [0, 1])
    """
    os.makedirs(output_dir, exist_ok=True)

    # Extract alpha predictions
    phas = outputs['phas']
    batch_size = phas.shape[0]

    alphas = []

    for i in range(batch_size):
        # Extract single alpha matte
        alpha = phas[i].squeeze().cpu().numpy()

        # Clip to [0, 1] range
        alpha = np.clip(alpha, 0, 1)

        alphas.append(alpha)

        # Save if output directory and names provided
        if save_names is not None and i < len(save_names):
            # Save as grayscale PNG (0-255)
            alpha_uint8 = (alpha * 255).astype(np.uint8)
            save_path = os.path.join(output_dir, f'{save_names[i]}_alpha.png')
            cv2.imwrite(save_path, alpha_uint8)

    return alphas


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """
    Example usage of the standardized inference pipeline.
    """
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_type = 'vit_b'
    checkpoint_path = './pretrained/ViTMatte_B_DIS.pth'
    config_path = './configs/matte_anything.py'

    # Input images (batch)
    image_paths = [
        './demo/sample_image_1.png',
        './demo/sample_image_2.png'
    ]
    trimap_paths = [
        './demo/sample_trimap_1.png',
        './demo/sample_trimap_2.png'
    ]
    save_names = ['result_1', 'result_2']

    print("=" * 80)
    print("MATTE-ANYTHING STANDARDIZED INFERENCE")
    print("=" * 80)

    # Step 1: Preprocess
    print("\n[1/4] Preprocessing images...")
    batched_inputs = preprocess(image_paths, trimap_paths, device=device)
    print(f"  - Batch size: {batched_inputs['image'].shape[0]}")
    print(f"  - Image shape: {batched_inputs['image'].shape}")

    # Step 2: Load Model
    print("\n[2/4] Loading model...")
    model = load_model(model_type, checkpoint_path, config_path, device=device)
    print(f"  - Model: {model_type}")
    print(f"  - Device: {device}")

    # Step 3: Inference
    print("\n[3/4] Running inference...")
    outputs = infer(model, batched_inputs)
    print(f"  - Output shape: {outputs['phas'].shape}")

    # Step 4: Post-process
    print("\n[4/4] Post-processing outputs...")
    alphas = post_process(outputs, output_dir='./output', save_names=save_names)
    print(f"  - Generated {len(alphas)} alpha mattes")
    print(f"  - Saved to: ./output/")

    print("\n" + "=" * 80)
    print("INFERENCE COMPLETE")
    print("=" * 80)

    return alphas


if __name__ == '__main__':
    main()
