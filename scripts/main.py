import multiprocessing
import torch
from ultralytics import YOLO

from PIL import Image
Image.MAX_IMAGE_PIXELS = None


def get_training_device():
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple Metal GPU"
    return "cpu", "CPU"


def main():
    device, device_name = get_training_device()
    print(f"Using device: {device} ({device_name})")

    # Load model
    model = YOLO('yolo26n.pt')

    # Model training configuration
    results = model.train(
        data='dataset/data.yaml',
        epochs=100,
        patience=15,
        batch=16,
        imgsz=640,
        workers=2,
        device=device,
    )

    print("\nTraining completed successfully!")


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()
