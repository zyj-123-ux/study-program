"""Quick training script - no user interaction"""
from ultralytics import YOLO
from pathlib import Path
import shutil

if __name__ == '__main__':
    print("Starting YOLOv8 training...")
    print("-" * 50)

    # Load model
    model = YOLO('yolov8n.pt')

    # Train
    results = model.train(
        data='pepper_disease.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project='runs/detect',
        name='pepper_retrain',
        exist_ok=True,
    )

    print("\nTraining completed!")

    # Copy best model
    runs_dir = Path("runs/detect")
    train_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir() and 'pepper_retrain' in d.name])

    if train_dirs:
        latest_run = train_dirs[-1]
        best_model = latest_run / "weights" / "best.pt"
        
        if best_model.exists():
            shutil.copy2(best_model, "best.pt")
            print(f"Best model copied to: best.pt")
            print(f"Training results: {latest_run}")

    print("\nDone! You can now run: python run_fastapi.py")

