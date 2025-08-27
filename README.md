# Handwritten Character Recognition (MNIST & EMNIST) — TensorFlow

Train a Convolutional Neural Network (CNN) to recognize handwritten digits (MNIST) and characters (EMNIST).
Includes easy training and a simple CLI for inference.

## Datasets (direct download links)
- **MNIST (official)**: http://yann.lecun.com/exdb/mnist/  
  Files of interest: `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`
- **EMNIST (official page)**: https://www.nist.gov/itl/products-and-services/emnist-dataset  
  (Contains links to the EMNIST splits like `ByClass`, `ByMerge`, `Balanced`, `Letters`, etc.)
- **TensorFlow Datasets docs**
  - EMNIST: https://www.tensorflow.org/datasets/catalog/emnist
  - MNIST:  https://www.tensorflow.org/datasets/catalog/mnist

> Tip: This project **auto-downloads** datasets via `tensorflow_datasets` the first time you run it. No manual download needed.
  The direct links above are provided in case you prefer manual downloads or mirrors (e.g., Kaggle).

## Project structure
```text
handwritten_character_recognition_tf/
├── requirements.txt
├── README.md
└── src/
    ├── models.py
    ├── data.py
    ├── train.py
    └── predict.py
```

## Quickstart

1) (Optional) Create & activate a virtual env, then install requirements:
```bash
pip install -r requirements.txt
```

2) Train on **MNIST** (digits 0–9):
```bash
python -m src.train --dataset mnist --epochs 5 --batch-size 128 --model-out ./mnist_cnn.keras
```

3) Train on **EMNIST Letters** (26 letters merged case):
```bash
python -m src.train --dataset emnist_letters --epochs 10 --batch-size 256 --model-out ./emnist_letters_cnn.keras
```

4) Train on **EMNIST Balanced** (47 classes: digits+letters):
```bash
python -m src.train --dataset emnist_balanced --epochs 10 --batch-size 256 --model-out ./emnist_balanced_cnn.keras
```

5) Run inference on a single image (PNG/JPG of a centered 28x28 grayscale glyph). For letters, the predicted class is A–Z:
```bash
python -m src.predict --model ./emnist_letters_cnn.keras --image ./sample.png --dataset emnist_letters
```

## Notes on EMNIST orientation
EMNIST images (via TFDS) are **rotated 90° anti-clockwise and mirrored horizontally** compared to MNIST.
The training script corrects this by rotating 90° clockwise and flipping left-right during preprocessing.

## Extending to words/sentences (sequence modeling, optional)
For full word or line recognition, use a CNN feature extractor + Bidirectional LSTM + CTC loss (CRNN).
You can freeze the CNN from this project and add an RNN head trained on line-word datasets (e.g., IAM).

## License
MIT for project code. Datasets are subject to their respective licenses.
