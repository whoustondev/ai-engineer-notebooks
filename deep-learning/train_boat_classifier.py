#!/usr/bin/env python3
"""Boat type classification with TensorFlow/Keras.

Converted from deep-learning/whouston_dl_project.ipynb, a course project from the
Simplilearn/IBM Postgraduate Certificate in AI Engineering. The notebook ran in
Google Colab and read its images from Google Drive. This script keeps the
notebook's logic and takes the data location on the command line instead.

Two models are trained, as in the notebook:

1. A small convolutional network built from scratch (180x180 images, 80/20 split).
2. Transfer learning on a frozen MobileNetV2 base (224x224 images, 70/30 split).

Example:
    python deep-learning/train_boat_classifier.py \
        --data-dir /path/to/boat_type_classification_dataset \
        --model both --output-dir outputs/deep-learning
"""

import argparse
import pathlib
import sys

def parse_args(argv=None):
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Train the boat type classifiers from the deep learning notebook."
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        help=(
            "Folder with one subfolder per boat class. In the notebook this was "
            "'/content/drive/MyDrive/AI Engineer Simplilearn Course/Deep Learning/"
            "boat_type_classification_dataset'."
        ),
    )
    parser.add_argument(
        "--model",
        choices=["scratch", "mobilenet", "both"],
        default="both",
        help="Which model(s) to train (default: both).",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("outputs") / "deep-learning",
        help="Where plots, history tables, reports, and saved models are written.",
    )
    parser.add_argument(
        "--scratch-epochs",
        type=int,
        default=20,
        help="Epochs for the from-scratch CNN (notebook: 20).",
    )
    parser.add_argument(
        "--mobilenet-epochs",
        type=int,
        default=50,
        help="Maximum epochs for MobileNetV2 transfer learning (notebook: 50, with early stopping).",
    )
    parser.add_argument(
        "--predict-image",
        type=pathlib.Path,
        action="append",
        default=[],
        help=(
            "Optional image to classify with the from-scratch model, as the notebook did "
            "with sailboat-test-case.jpg and cruise-ship-test-case-2.jpg. Repeat for more images."
        ),
    )
    parser.add_argument(
        "--sample-dir",
        type=pathlib.Path,
        default=here / "sample_photos",
        help="Folder of sample photos used only for the warning about dataset size.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also display plots on screen (the notebook used plt.show()).",
    )
    return parser.parse_args(argv)


def count_images(data_dir):
    # The notebook counted *.jpg files. PNG files are counted too so the sample folder is counted.
    return sum(len(list(data_dir.glob(f"*/*{ext}"))) for ext in (".jpg", ".jpeg", ".png"))


def check_data_dir(data_dir, sample_dir):
    if not data_dir.is_dir():
        sys.exit(
            f"Data folder not found: {data_dir}\n"
            "Point --data-dir at the boat_type_classification_dataset folder, which has one "
            "subfolder per class. The full dataset lives in Google Drive (see README.md)."
        )
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        sys.exit(
            f"{data_dir} does not contain class subfolders. Expected subfolders such as "
            "buoy/, cruise_ship/, sailboat/."
        )
    total = count_images(data_dir)
    print(f"Data folder: {data_dir}")
    print(f"Total images - {total}")
    try:
        same = sample_dir.resolve() == data_dir.resolve()
    except OSError:
        same = False
    if same or total < 100:
        print(
            "WARNING: this folder has far fewer images than the 1,162 in the notebook. "
            "NOTE: This is definitely not enough photos to train these models. "
            "Results from a run like this are not meaningful."
        )
    return total


def save_or_show(plt, path, show):
    plt.savefig(path, bbox_inches="tight")
    print(f"Saved {path}")
    if show:
        plt.show()
    plt.close()


def plot_history(plt, hist, output_dir, prefix, show):
    plt.figure()
    plt.plot(hist.index, hist["accuracy"])
    plt.plot(hist.index, hist["val_accuracy"])
    plt.legend(["accuracy", "val_accuracy"])
    save_or_show(plt, output_dir / f"{prefix}_accuracy.png", show)

    plt.figure()
    plt.plot(hist.index, hist["loss"])  # blue
    plt.plot(hist.index, hist["val_loss"])  # orange
    plt.legend(["loss", "val_loss"])
    save_or_show(plt, output_dir / f"{prefix}_loss.png", show)


def save_confusion_matrix(plt, sns, cm, class_names, path, show):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix Heatmap")
    save_or_show(plt, path, show)


def train_scratch(args, tf, keras, np, pd, plt, sns):
    from tensorflow.keras import layers
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.preprocessing import image
    from sklearn.metrics import confusion_matrix, classification_report

    out = args.output_dir
    batch_size = 32
    img_height = 180
    img_width = 180

    train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="training",
        seed=43,
        shuffle=True,
        image_size=(img_height, img_width),
        batch_size=32,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.2,
        subset="validation",
        seed=43,
        shuffle=True,
        image_size=(img_height, img_width),
        batch_size=32,
    )

    for images, labels in train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Labels:", labels.numpy())

    for images, labels in val_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Labels:", labels.numpy())

    class_names = train_ds.class_names
    print(f"Class names {class_names}")

    # Sample grid of training photos (the notebook displayed this inline).
    plt.figure(figsize=(10, 10))
    for images, labels in train_ds.take(1):
        for i in range(min(9, images.shape[0])):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(class_names[labels[i]])
            plt.axis("off")
    save_or_show(plt, out / "scratch_sample_grid.png", args.show)

    # Configure the dataset for performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds_nm = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds_nm = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    normalization_layer = keras.layers.Rescaling(1.0 / 255)
    normalized_train_ds_nm = train_ds_nm.map(lambda x, y: (normalization_layer(x), y))
    normalized_val_ds_nm = val_ds_nm.map(lambda x, y: (normalization_layer(x), y))
    image_batch, labels_batch = next(iter(normalized_train_ds_nm))
    first_image = image_batch[0]
    print(np.min(first_image), np.max(first_image))
    print(labels_batch)

    # Data Augmentation
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal", input_shape=(img_height, img_width, 3)),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ]
    )

    model = Sequential([
        data_augmentation,
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Flatten(),  # Add this line to flatten the output
        layers.Dense(128, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(class_names), activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    epochs = args.scratch_epochs
    history = model.fit(normalized_train_ds_nm, validation_data=normalized_val_ds_nm, epochs=epochs)

    hist = pd.DataFrame(history.history)
    print(hist)
    hist.to_csv(out / "scratch_history.csv", index_label="epoch")
    plot_history(plt, hist, out, "scratch", args.show)

    # Single-image predictions with the from-scratch model, as in the notebook.
    for img_path in args.predict_image:
        img = image.load_img(img_path, target_size=(180, 180))
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)
        print(f"{img_path}: Predicted class: {class_names[predicted_class[0]]}")

    # Predictions on the validation set
    predictions = model.predict(normalized_val_ds_nm)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.concatenate([y for x, y in normalized_val_ds_nm], axis=0)

    cm = confusion_matrix(true_classes, predicted_classes)
    save_confusion_matrix(plt, sns, cm, class_names, out / "scratch_confusion_matrix.png", args.show)
    report = classification_report(
        true_classes, predicted_classes, target_names=class_names,
        labels=list(range(len(class_names))),
    )
    print("Classification Report (from-scratch CNN):")
    print(report)
    (out / "scratch_classification_report.txt").write_text(report)

    model.save(out / "scratch_model.keras")
    print(f"Saved {out / 'scratch_model.keras'}")
    return class_names


def train_mobilenet(args, tf, keras, np, pd, plt, sns):
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.metrics import confusion_matrix, classification_report
    from sklearn.utils.class_weight import compute_class_weight

    out = args.output_dir
    batch_size = 32

    mobile_net_train_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.3,
        subset="training",
        seed=1,
        image_size=(224, 224),
        batch_size=batch_size,
    )

    mobile_net_val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data_dir,
        validation_split=0.3,
        subset="validation",
        seed=1,
        image_size=(224, 224),
        batch_size=batch_size,
    )

    for images, labels in mobile_net_train_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Labels:", labels.numpy())

    for images, labels in mobile_net_val_ds.take(1):
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)
        print("Labels:", labels.numpy())

    class_names = mobile_net_train_ds.class_names
    print(f"Class names {class_names}")

    mobile_net_normalization_layer = keras.layers.Rescaling(1.0 / 255)
    mobile_net_normalized_train_ds_nm = mobile_net_train_ds.map(
        lambda x, y: (mobile_net_normalization_layer(x), y)
    )
    mobile_net_normalized_val_ds_nm = mobile_net_val_ds.map(
        lambda x, y: (mobile_net_normalization_layer(x), y)
    )
    mobile_net_image_batch, mobile_net_labels_batch = next(iter(mobile_net_normalized_train_ds_nm))
    mobile_net_first_image = mobile_net_image_batch[0]
    print(np.min(mobile_net_first_image), np.max(mobile_net_first_image))
    print(mobile_net_labels_batch)

    # 1. Load MobileNetV2 pre-trained model without top layers (no final classification layers)
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")

    # 2. Freeze the base model
    base_model.trainable = False

    # 3. Create a custom head for the classification task
    model = models.Sequential([
        base_model,  # Add MobileNetV2 as the feature extractor
        layers.GlobalAveragePooling2D(),  # Pool the feature maps into a single vector
        layers.Dropout(0.2),
        layers.Dense(256, activation="relu"),  # Fully connected layer
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),  # Fully connected layer
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        layers.Dense(len(class_names), activation="softmax"),  # Output layer (9 classes in the notebook dataset)
    ])

    # 4. Compile the model
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # Use sparse_categorical_crossentropy for integer labels
        metrics=["accuracy"],
    )

    model.summary()

    # Define EarlyStopping callback
    early_stopping = EarlyStopping(
        monitor="val_loss",  # Monitor validation loss
        patience=3,  # Stop after 3 epochs with no improvement
        verbose=1,  # Print messages when early stopping occurs
        restore_best_weights=True,  # Restore weights from the epoch with the best performance
    )

    # Compute class weights based on the class distribution
    # NOTE: kept exactly as in the notebook. The notebook passed the list of class
    # names as y, not the training labels, so every class appears once and every
    # weight comes out as 1.0.
    class_weights = compute_class_weight(
        "balanced", classes=np.unique(mobile_net_train_ds.class_names), y=mobile_net_train_ds.class_names
    )

    # Convert the array to a dictionary
    class_weight_dict = dict(enumerate(class_weights))
    print(f"Class weights: {class_weight_dict}")

    # Train the model with class weights
    history = model.fit(
        mobile_net_normalized_train_ds_nm,
        validation_data=mobile_net_normalized_val_ds_nm,
        epochs=args.mobilenet_epochs,
        class_weight=class_weight_dict,
        callbacks=[early_stopping],  # Add the early stopping callback
    )

    mobile_net_hist = pd.DataFrame(history.history)
    print(mobile_net_hist)
    mobile_net_hist.to_csv(out / "mobilenet_history.csv", index_label="epoch")
    plot_history(plt, mobile_net_hist, out, "mobilenet", args.show)

    # Step 1: Make predictions on the validation set (or any dataset)
    mobile_net_predictions = model.predict(mobile_net_normalized_val_ds_nm)
    mobile_net_predicted_classes = np.argmax(mobile_net_predictions, axis=1)
    mobile_net_true_classes = np.concatenate([y for x, y in mobile_net_normalized_val_ds_nm], axis=0)

    # Step 2: Calculate the confusion matrix
    mobile_net_cm = confusion_matrix(mobile_net_true_classes, mobile_net_predicted_classes)

    # Step 3: Plot the confusion matrix as a heatmap
    save_confusion_matrix(
        plt, sns, mobile_net_cm, class_names, out / "mobilenet_confusion_matrix.png", args.show
    )

    # Optional: Print Classification Report
    report = classification_report(
        mobile_net_true_classes,
        mobile_net_predicted_classes,
        target_names=class_names,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    print("Classification Report:")
    print(report)
    (out / "mobilenet_classification_report.txt").write_text(report)

    model.save(out / "mobilenet_model.keras")
    print(f"Saved {out / 'mobilenet_model.keras'}")


def main(argv=None):
    args = parse_args(argv)
    check_data_dir(args.data_dir, args.sample_dir)
    for p in args.predict_image:
        if not p.is_file():
            sys.exit(f"Prediction image not found: {p}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import tensorflow as tf
    import keras

    print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}")

    if args.model in ("scratch", "both"):
        print("\n=== From-scratch CNN ===")
        train_scratch(args, tf, keras, np, pd, plt, sns)
    elif args.predict_image:
        print("--predict-image is only used with the from-scratch model; skipping it.")

    if args.model in ("mobilenet", "both"):
        print("\n=== MobileNetV2 transfer learning ===")
        train_mobilenet(args, tf, keras, np, pd, plt, sns)


if __name__ == "__main__":
    main()
