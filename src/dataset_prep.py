"""
Dataset preparation script for Sketch2Life ControlNet training.

This script processes raw images by:
1. Resizing and center cropping to 512x512
2. Generating Canny edge maps for conditioning
3. Creating metadata.jsonl compatible with HuggingFace datasets
"""

import os
import json
import cv2
import numpy as np
from PIL import Image
from pathlib import Path


def process_images(source_dir, output_dir, size=512):
    """
    Process images from source directory and create conditioning maps.
    
    Args:
        source_dir (str): Path to directory containing raw images
        output_dir (str): Path to output directory for processed data
        size (int): Target size for resizing (default: 512)
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Create output directories
    images_dir = output_path / "images"
    conditioning_dir = output_path / "conditioning"
    images_dir.mkdir(parents=True, exist_ok=True)
    conditioning_dir.mkdir(parents=True, exist_ok=True)
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Get all image files
    image_files = [
        f for f in source_path.iterdir()
        if f.suffix.lower() in image_extensions and f.is_file()
    ]
    
    if not image_files:
        print(f"No image files found in {source_dir}")
        return
    
    print(f"Found {len(image_files)} images to process...")
    
    metadata = []
    
    for idx, image_file in enumerate(image_files, 1):
        try:
            # Read image
            img = cv2.imread(str(image_file))
            if img is None:
                print(f"Warning: Could not read {image_file.name}, skipping...")
                continue
            
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize and center crop to size x size
            h, w = img_rgb.shape[:2]
            if h > w:
                # Portrait orientation
                new_w = size
                new_h = int(h * (size / w))
                img_resized = cv2.resize(img_rgb, (new_w, new_h))
                start_y = (new_h - size) // 2
                img_cropped = img_resized[start_y:start_y + size, :]
            else:
                # Landscape orientation
                new_h = size
                new_w = int(w * (size / h))
                img_resized = cv2.resize(img_rgb, (new_w, new_h))
                start_x = (new_w - size) // 2
                img_cropped = img_resized[:, start_x:start_x + size]
            
            # Generate Canny edge map
            img_gray = cv2.cvtColor(img_cropped, cv2.COLOR_RGB2GRAY)
            canny_map = cv2.Canny(img_gray, 100, 200)
            
            # Convert Canny map to RGB (3 channels)
            canny_rgb = cv2.cvtColor(canny_map, cv2.COLOR_GRAY2RGB)
            
            # Generate output filenames
            base_name = image_file.stem
            processed_image_name = f"{base_name}.jpg"
            conditioning_image_name = f"{base_name}.jpg"
            
            # Save processed image
            processed_image_path = images_dir / processed_image_name
            Image.fromarray(img_cropped).save(processed_image_path, "JPEG", quality=95)
            
            # Save conditioning map
            conditioning_image_path = conditioning_dir / conditioning_image_name
            Image.fromarray(canny_rgb).save(conditioning_image_path, "JPEG", quality=95)
            
            # Create metadata entry
            metadata_entry = {
                "text": "modern architectural house design",  # Default prompt, can be customized
                "image": f"images/{processed_image_name}",
                "conditioning_image": f"conditioning/{conditioning_image_name}"
            }
            metadata.append(metadata_entry)
            
            if idx % 10 == 0:
                print(f"Processed {idx}/{len(image_files)} images...")
                
        except Exception as e:
            print(f"Error processing {image_file.name}: {str(e)}")
            continue
    
    # Save metadata.jsonl
    metadata_path = output_path / "metadata.jsonl"
    with open(metadata_path, 'w') as f:
        for entry in metadata:
            f.write(json.dumps(entry) + '\n')
    
    print(f"\nProcessing complete!")
    print(f"Processed {len(metadata)} images")
    print(f"Processed images saved to: {images_dir}")
    print(f"Conditioning maps saved to: {conditioning_dir}")
    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    # Default paths
    source_directory = "data/raw_images"
    output_directory = "data/processed"
    
    # Check if source directory exists
    if not os.path.exists(source_directory):
        print(f"Error: Source directory '{source_directory}' does not exist.")
        print("Please create the directory and add your raw images.")
        exit(1)
    
    # Process images
    process_images(source_directory, output_directory, size=512)

