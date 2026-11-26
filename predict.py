from ultralytics import YOLO
import cv2

# Load trained damage detection model
model = YOLO("models/best.pt")

# Input image
image_path = "sample_images/test_car.jpg"

print("Running damage detection...")

# Run prediction
results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    device="cpu",
    verbose=False
)

# Process results
for result in results:

    print("\nDetection Results:")

    if len(result.boxes) == 0:
        print("No damage detected.")

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(f"Damage: {class_name}")
        print(f"Confidence: {confidence:.2%}")

    # Save annotated image
    result.save(filename="outputs/detection_result.jpg")

print("\nDetection completed!")