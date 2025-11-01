import os
from torchvision import datasets

# Check current directory
print("Current directory:", os.getcwd())
print("Contents:", os.listdir('.'))

# Try to load the dataset
try:
    dataset = datasets.ImageFolder('.')
    print(f"Dataset loaded successfully with {len(dataset)} samples")
    print("Classes:", dataset.classes)
    print("Class to idx:", dataset.class_to_idx)
except Exception as e:
    print(f"Error loading dataset: {e}")
    import traceback
    traceback.print_exc()