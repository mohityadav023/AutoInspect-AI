from ultralytics import YOLO

print("Loading Car Damage Detection Model...")

model = YOLO("models/best.pt")

print("\nModel loaded successfully!")

print("\nDetected model classes:")

for class_id, class_name in model.names.items():
    print(f"{class_id}: {class_name}")