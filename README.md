# Sketch2Life

A Computer Vision project for training a ControlNet model using Stable Diffusion to transform sketches into realistic images.

## Project Structure

```
Sketch2Life/
├── data/
│   ├── raw_images/          # Place your raw input images here
│   └── processed/           # Processed images and conditioning maps
│       ├── images/          # Processed images (512x512)
│       └── conditioning/   # Canny edge maps for conditioning
├── models/                  # Trained model checkpoints
├── src/
│   ├── dataset_prep.py     # Dataset preparation script
│   ├── train.py            # Training script
│   └── utils.py            # Utility functions
└── app.py                  # Gradio interface (to be implemented)
```

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:
   ```bash
   # On macOS/Linux:
   source venv/bin/activate
   # On Windows:
   venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Prepare Dataset

Place your raw images in `data/raw_images/`, then run:

```bash
python src/dataset_prep.py
```

This will:
- Resize and center crop images to 512x512
- Generate Canny edge maps for conditioning
- Create a `metadata.jsonl` file compatible with HuggingFace datasets

### Training

Training script will be implemented in `src/train.py`.

### Inference

Gradio interface will be implemented in `app.py`.

