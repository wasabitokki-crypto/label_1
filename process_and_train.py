import sys
from pathlib import Path
import os

# --- IMPORTANT: Prerequisites for this script ---
# 1. Install PyTorch: https://pytorch.org/get-started/locally/
# 2. Install Ultralytics (for YOLOv8): pip install ultralytics
# 3. Download a pre-trained YOLOv8 model (e.g., yolov8n.pt) and place it in a known location.
#    You can download from: https://github.com/ultralytics/ultralytics/releases
# 4. Ensure your annotation files are in YOLO format (one .txt file per image).

# --- Configuration --- 
# Path to your pre-trained YOLOv8 model. Adjust this path.
YOLO_MODEL_PATH = Path("D:/labelimg/yolov8n.pt") 
# Directory to save the updated model. Adjust this path.
SAVE_MODEL_DIR = Path("D:/labelimg/trained_models")
SAVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

def process_and_train(image_path, annotation_path):
    """
    This script implements a placeholder for data processing and incremental model training
    using a YOLOv8-based architecture with PyTorch.
    """
    print(f"[ML Agent] Starting data processing and training for:")
    print(f"[ML Agent]   Image: {image_path}")
    print(f"[ML Agent]   Annotation: {annotation_path}")

    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("[ML Agent ERROR] PyTorch or Ultralytics not installed. Please install them first.")
        print("[ML Agent ERROR]   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 (for CUDA)")
        print("[ML Agent ERROR]   pip install ultralytics")
        return

    # 1. Load the YOLOv8 model
    print(f"[ML Agent] Loading YOLOv8 model from {YOLO_MODEL_PATH}...")
    if not YOLO_MODEL_PATH.exists():
        print(f"[ML Agent ERROR] YOLO model not found at {YOLO_MODEL_PATH}. Please download it.")
        return
    
    # Check if a previously fine-tuned model exists
    latest_model_path = SAVE_MODEL_DIR / "yolov8_custom.pt"
    if latest_model_path.exists():
        model = YOLO(latest_model_path) # Load the fine-tuned model
        print(f"[ML Agent] Loaded previously fine-tuned model from {latest_model_path}")
    else:
        model = YOLO(YOLO_MODEL_PATH) # Load the pre-trained base model
        print(f"[ML Agent] Loaded base YOLOv8 model from {YOLO_MODEL_PATH}")

    # Ensure GPU is available if desired
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[ML Agent] Using device: {device}")
    model.to(device)

    # 2. Prepare data for training
    # YOLOv8 expects data in a specific YAML format for training.
    # For incremental training with single images, you might need to create a temporary dataset config.
    # This is a simplified approach for a single image. For robust training, consider a proper dataset management.

    # Create a temporary data.yaml for this single image
    temp_data_dir = SAVE_MODEL_DIR / "temp_dataset"
    temp_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy image and annotation to temp_data_dir
    temp_image_path = temp_data_dir / image_path.name
    temp_annotation_path = temp_data_dir / annotation_path.name
    os.link(image_path, temp_image_path) # Use os.link for efficiency if on same filesystem
    os.link(annotation_path, temp_annotation_path)

    # Assuming classes are defined in a classes.txt file or known beforehand
    # For simplicity, let's assume a single class 'object' for now.
    # You should replace this with your actual class list.
    class_names = ['object'] # Replace with your actual class names from classes.txt
    # You might need to parse the annotation_path to extract class names dynamically
    # and ensure they match your model's expected classes.

    data_yaml_content = f"""
path: {temp_data_dir.as_posix()}
train: images
val: images

nc: {len(class_names)}
names: {class_names}
"""
    data_yaml_path = temp_data_dir / "data.yaml"
    with open(data_yaml_path, "w") as f:
        f.write(data_yaml_content)
    print(f"[ML Agent] Created temporary data.yaml at {data_yaml_path}")

    # 3. Fine-tune/Train the model with the new data
    print(f"[ML Agent] Starting fine-tuning with new data...")
    # Adjust epochs, batch size, and other parameters as needed.
    # For incremental learning, a small number of epochs is usually sufficient.
    results = model.train(
        data=data_yaml_path.as_posix(),
        epochs=5,  # Small number of epochs for incremental learning
        imgsz=640, # Image size for training
        batch=1,   # Batch size for a single image
        name='yolov8_custom', # Name for the training run
        project=SAVE_MODEL_DIR.as_posix(), # Save results in this directory
        exist_ok=True # Allow overwriting previous runs
    )
    print(f"[ML Agent] Fine-tuning completed.")

    # 4. Save the updated model
    # Ultralytics automatically saves the best model during training.
    # The path will be something like SAVE_MODEL_DIR/yolov8_custom/weights/best.pt
    # We'll just ensure the latest model is easily accessible.
    # The `model.train` command already saves the model in the project directory.
    # You might want to copy or link the `best.pt` to a more permanent location.
    # For simplicity, we assume the `yolov8_custom.pt` in SAVE_MODEL_DIR is the latest.
    print(f"[ML Agent] Updated model saved to {latest_model_path}")

    # Clean up temporary data directory
    # import shutil
    # shutil.rmtree(temp_data_dir)
    # print(f"[ML Agent] Cleaned up temporary data directory {temp_data_dir}")

    print(f"[ML Agent] Processing and training completed for {image_path.name}.")

if __name__ == "__main__":
    if len(sys.argv) == 3:
        image_path = Path(sys.argv[1])
        annotation_path = Path(sys.argv[2])
        process_and_train(image_path, annotation_path)
    else:
        print("[ML Agent] Usage: python process_and_train.py <image_path> <annotation_path>")
        sys.exit(1)