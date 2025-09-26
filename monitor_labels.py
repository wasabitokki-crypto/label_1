import os
import time
from pathlib import Path
from process_and_train import process_and_train

# Configuration
MONITOR_DIR = r"D:\labelimg\10 2025.09.16(32 코드기준)"
PROCESSED_LOG = Path("processed_files.log")
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
ANNOTATION_EXTENSION = '.txt'

def load_processed_files():
    """Loads the set of already processed files from the log."""
    if PROCESSED_LOG.exists():
        with open(PROCESSED_LOG, 'r') as f:
            return {Path(line.strip()) for line in f}
    return set()

def save_processed_file(file_path):
    """Saves a file path to the processed log."""
    with open(PROCESSED_LOG, 'a') as f:
        f.write(f"{file_path}\n")
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [LOG] Added to processed list: {file_path}")

def process_new_label(image_path, annotation_path):
    """
    Placeholder function to simulate processing and training.
    In a real scenario, this would call your ML pipeline.
    """
    print(f"--- New Labeled Data Detected ---")
    print(f"Image: {image_path}")
    print(f"Annotation: {annotation_path}")
    print(f"Calling process_and_train function directly...")
    
    process_and_train(image_path, annotation_path)
    
    print(f"Processing and training executed for {image_path.name}")

def monitor_directory():
    """Monitors the directory for new labeled image-annotation pairs."""
    print(f"Monitoring directory: {MONITOR_DIR}")
    processed_files = load_processed_files()

    while True:
        for item in Path(MONITOR_DIR).iterdir():
            if item.is_file():
                if item.suffix.lower() in IMAGE_EXTENSIONS:
                    image_path = item
                    annotation_path = item.with_suffix(ANNOTATION_EXTENSION)

                    if image_path not in processed_files and annotation_path.exists():
                        # Found a new image with a corresponding annotation
                        process_new_label(image_path, annotation_path)
                        processed_files.add(image_path)
                        processed_files.add(annotation_path)
                        save_processed_file(image_path)
                        save_processed_file(annotation_path)
                elif item.suffix.lower() == ANNOTATION_EXTENSION:
                    annotation_path = item
                    # Check if there's a corresponding image file
                    for img_ext in IMAGE_EXTENSIONS:
                        image_path = item.with_suffix(img_ext)
                        if image_path.exists() and image_path not in processed_files and annotation_path not in processed_files:
                            process_new_label(image_path, annotation_path)
                            processed_files.add(image_path)
                            processed_files.add(annotation_path)
                            save_processed_file(image_path)
                            save_processed_file(annotation_path)
                            break # Found a match, move to next annotation

        time.sleep(5) # Check every 5 seconds

if __name__ == "__main__":
    monitor_directory()