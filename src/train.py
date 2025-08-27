import argparse, os
import tensorflow as tf
from .models import simple_cnn
from .data import load_dataset

def main():
    parser = argparse.ArgumentParser(description="Train CNN on MNIST/EMNIST")
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "emnist_letters", "emnist_balanced"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-out", type=str, default="./model.keras")
    args = parser.parse_args()

    train_ds, test_ds, num_classes = load_dataset(args.dataset, batch_size=args.batch_size)

    model = simple_cnn(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.model_out, save_best_only=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy")
    ]

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy on {args.dataset}: {test_acc:.4f}")
    model.save(args.model_out)
    print(f"Saved model to: {args.model_out}")

if __name__ == "__main__":
    main()
