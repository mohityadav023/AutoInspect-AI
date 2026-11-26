
import cv2
import os


def process_image(image_path):

    # Create output directory
    os.makedirs("outputs", exist_ok=True)

    # 1. Load image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    print("Image loaded successfully!")

    # 2. Resize image
    resized = cv2.resize(image, (640, 480))

    cv2.imwrite("outputs/resized_image.jpg", resized)

    print("Image resized successfully!")

    # 3. Convert to grayscale
    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    cv2.imwrite("outputs/grayscale_image.jpg", gray)

    print("Grayscale conversion completed!")

    # 4. Apply Gaussian Blur
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    cv2.imwrite("outputs/blurred_image.jpg", blurred)

    print("Gaussian Blur completed!")

    # 5. Canny Edge Detection
    edges = cv2.Canny(
        blurred,
        50,
        150
    )

    cv2.imwrite("outputs/edge_image.jpg", edges)

    print("Edge detection completed!")

    # 6. Contour Detection
    contours, hierarchy = cv2.findContours(
        edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_image = resized.copy()

    cv2.drawContours(
        contour_image,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    cv2.imwrite(
        "outputs/contour_image.jpg",
        contour_image
    )

    print("Contour detection completed!")

    # Final results
    print("\nProcessing Summary")
    print("-------------------")
    print("Image dimensions:", resized.shape)
    print("Total contours:", len(contours))
    print("All outputs saved successfully!")


# Run pipeline
if __name__ == "__main__":

    process_image("sample_images/test_car.jpg")
