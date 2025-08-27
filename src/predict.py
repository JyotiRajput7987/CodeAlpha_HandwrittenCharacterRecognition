import argparse
import tensorflow as tf
from PIL import Image
import numpy as np

def load_and_preprocess(image_path, dataset_hint):
    img = Image.open(image_path).convert("L").resize((28, 28))
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=-1)

    # For EMNIST inputs captured in MNIST orientation, no need to rotate/flip; we trained fixed images already.
    # If your raw EMNIST-style image appears rotated/mirrored, uncomment below:
    # arr = np.rot90(arr, k=3)  # rotate 90° clockwise
    # arr = np.fliplr(arr)      # mirror horizontally

    return np.expand_dims(arr, axis=0)

def main():
    parser = argparse.ArgumentParser(description="Predict a single glyph image")
    parser.add_argument("--model", required=True, help="Path to .keras model")
    parser.add_argument("--image", required=True, help="Path to input image (28x28 recommended)")
    parser.add_argument("--dataset", default="mnist", choices=["mnist", "emnist_letters", "emnist_balanced"])
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    x = load_and_preprocess(args.image, args.dataset)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))

    if args.dataset == "emnist_letters":
        # map 0..25 -> A..Z
        label = chr(ord('A') + pred)
    else:
        label = str(pred)

    print(f"Predicted: {label} (class index {pred})")
    print("Top-5 probs:", np.round(np.sort(probs)[-5:][::-1], 4))

if __name__ == "__main__":
    main()
