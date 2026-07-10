from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "TV_datasets_cleaned"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sony_tv_model_cnn_augmented.keras"


def import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is required for the CNN image model.\n"
            "Install it with: venv\\Scripts\\python.exe -m pip install tensorflow"
        ) from exc
    return tf


def inspect_dataset(data_dir: Path) -> None:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a folder: {data_dir}")

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if train_dir.is_dir() and val_dir.is_dir():
        print(f"Dataset: {data_dir}")
        print("Detected existing train/val split.")
        train_classes = inspect_class_folder(train_dir, "train")
        val_classes = inspect_class_folder(val_dir, "val")
        missing_in_val = sorted(set(train_classes).difference(val_classes))
        extra_in_val = sorted(set(val_classes).difference(train_classes))
        if missing_in_val:
            print(f"\nWarning: classes missing in val: {missing_in_val}")
        if extra_in_val:
            print(f"Warning: extra classes in val: {extra_in_val}")
        return

    class_dirs = [path for path in sorted(data_dir.iterdir()) if path.is_dir()]
    if not class_dirs:
        print("No class folders found.")
        print("Expected structure:")
        print("  Sony_TV_images/")
        print("    bravia_x75k/")
        print("    bravia_x80l/")
        print("    bravia_x90l/")
        return

    total_images = 0
    print(f"Dataset: {data_dir}")
    print("\nClasses found:")
    for class_dir in class_dirs:
        image_count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        total_images += image_count
        print(f"  {class_dir.name}: {image_count} images")

    print(f"\nTotal classes: {len(class_dirs)}")
    print(f"Total images: {total_images}")
    if len(class_dirs) < 2:
        print("\nWarning: CNN classification needs at least two Sony model folders.")
    if any(
        not any(path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS for path in class_dir.rglob("*"))
        for class_dir in class_dirs
    ):
        print("Warning: one or more class folders have no images.")


def inspect_class_folder(split_dir: Path, split_name: str) -> list[str]:
    class_dirs = [path for path in sorted(split_dir.iterdir()) if path.is_dir()]
    total_images = 0
    print(f"\n{split_name} classes:")
    for class_dir in class_dirs:
        image_count = sum(
            1
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        total_images += image_count
        print(f"  {class_dir.name}: {image_count} images")

    print(f"{split_name} total classes: {len(class_dirs)}")
    print(f"{split_name} total images: {total_images}")
    return [class_dir.name for class_dir in class_dirs]


def train_image_model(
    data_dir: Path,
    model_output: Path,
    image_size: int,
    batch_size: int,
    epochs: int,
    fine_tune_epochs: int,
    fine_tune_layers: int,
) -> None:
    tf = import_tensorflow()

    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    has_existing_split = train_dir.is_dir() and val_dir.is_dir()

    if has_existing_split:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            seed=42,
            image_size=(image_size, image_size),
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir,
            seed=42,
            image_size=(image_size, image_size),
            batch_size=batch_size,
            class_names=train_ds.class_names,
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="training",
            seed=42,
            image_size=(image_size, image_size),
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="validation",
            seed=42,
            image_size=(image_size, image_size),
            batch_size=batch_size,
        )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    if num_classes < 2:
        raise ValueError("CNN training needs at least two class folders.")

    class_weight = make_class_weight(train_ds, num_classes)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weight,
    )

    if fine_tune_epochs > 0:
        base_model.trainable = True
        trainable_from = max(0, len(base_model.layers) - fine_tune_layers)
        for layer in base_model.layers[:trainable_from]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs + fine_tune_epochs,
            initial_epoch=epochs,
            class_weight=class_weight,
        )
        for key, values in fine_tune_history.history.items():
            history.history.setdefault(key, []).extend(values)

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)

    labels_path = model_output.with_suffix(".labels.txt")
    labels_path.write_text("\n".join(class_names), encoding="utf-8")

    print(f"Validation accuracy: {val_accuracy:.2%}")
    print(f"Saved CNN model to: {model_output}")
    print(f"Saved labels to: {labels_path}")
    print(f"Training epochs completed: {len(history.history['loss'])}")


def make_class_weight(train_ds, num_classes: int) -> dict[int, float]:
    counts = [0] * num_classes
    for _, labels in train_ds:
        for label in labels.numpy():
            counts[int(label)] += 1

    total = sum(counts)
    return {
        class_index: total / (num_classes * count)
        for class_index, count in enumerate(counts)
        if count
    }


def load_labels(model_path: Path) -> list[str]:
    labels_path = model_path.with_suffix(".labels.txt")
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    return labels_path.read_text(encoding="utf-8").splitlines()


def evaluate_model(model_path: Path, data_dir: Path, image_size: int, batch_size: int) -> None:
    tf = import_tensorflow()

    val_dir = data_dir / "val"
    eval_dir = val_dir if val_dir.is_dir() else data_dir
    class_names = load_labels(model_path)

    eval_ds = tf.keras.utils.image_dataset_from_directory(
        eval_dir,
        seed=42,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        class_names=class_names,
        shuffle=False,
    )

    model = tf.keras.models.load_model(model_path)
    loss, accuracy = model.evaluate(eval_ds, verbose=0)
    probabilities = model.predict(eval_ds, verbose=0)
    true_labels = []
    for _, labels in eval_ds:
        true_labels.extend(int(label) for label in labels.numpy())

    predicted_labels = probabilities.argmax(axis=1)
    top3_labels = probabilities.argsort(axis=1)[:, -3:]
    top3_correct = [
        true_label in top3
        for true_label, top3 in zip(true_labels, top3_labels)
    ]

    print(f"Evaluation folder: {eval_dir}")
    print(f"Images evaluated: {len(true_labels)}")
    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Top-3 accuracy: {sum(top3_correct) / len(top3_correct):.2%}")

    print("\nPer-class accuracy:")
    class_summaries = []
    for class_index, class_name in enumerate(class_names):
        indices = [index for index, label in enumerate(true_labels) if label == class_index]
        if not indices:
            continue
        correct = sum(1 for index in indices if predicted_labels[index] == class_index)
        class_accuracy = correct / len(indices)
        class_summaries.append((class_accuracy, class_name, correct, len(indices)))
        print(f"  {class_name}: {class_accuracy:.2%} ({correct}/{len(indices)})")

    print("\nWorst classes:")
    for class_accuracy, class_name, correct, total in sorted(class_summaries)[:5]:
        print(f"  {class_name}: {class_accuracy:.2%} ({correct}/{total})")


def predict_image_result(
    model_path: Path,
    image_path: Path,
    image_size: int,
    unknown_threshold: float,
) -> dict:
    tf = import_tensorflow()

    model = tf.keras.models.load_model(model_path)
    class_names = load_labels(model_path)

    image = tf.keras.utils.load_img(image_path, target_size=(image_size, image_size))
    image_array = tf.keras.utils.img_to_array(image)
    image_array = tf.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    best_index = int(probabilities.argmax())
    best_confidence = float(probabilities[best_index])
    ranked = sorted(
        (
            {"className": class_name, "confidence": float(probability)}
            for class_name, probability in zip(class_names, probabilities)
        ),
        key=lambda item: item["confidence"],
        reverse=True,
    )

    return {
        "predictedClass": class_names[best_index],
        "confidence": best_confidence,
        "unknownThreshold": unknown_threshold,
        "isConfident": best_confidence >= unknown_threshold,
        "topPredictions": ranked,
    }


def predict_image(model_path: Path, image_path: Path, image_size: int, unknown_threshold: float) -> None:
    result = predict_image_result(model_path, image_path, image_size, unknown_threshold)

    if not result["isConfident"]:
        print("Prediction: Unknown / not confident Sony model")
        print(f"Best Sony model guess: {result['predictedClass']}")
    else:
        print(f"Predicted Sony model: {result['predictedClass']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Unknown threshold: {unknown_threshold:.2%}")
    print("Class probabilities:")
    for prediction in result["topPredictions"]:
        print(f"  {prediction['className']}: {prediction['confidence']:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or use a CNN image classifier for Sony TV models.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    train_parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--fine-tune-epochs", type=int, default=8)
    train_parser.add_argument("--fine-tune-layers", type=int, default=35)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    evaluate_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    evaluate_parser.add_argument("--image-size", type=int, default=224)
    evaluate_parser.add_argument("--batch-size", type=int, default=16)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument("--image", required=True, type=Path)
    predict_parser.add_argument("--image-size", type=int, default=224)
    predict_parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=0.60,
        help="If confidence is below this value, report the image as unknown/not confident.",
    )

    args = parser.parse_args()
    if args.command == "inspect":
        inspect_dataset(args.data_dir)
    elif args.command == "train":
        train_image_model(
            args.data_dir,
            args.model_output,
            args.image_size,
            args.batch_size,
            args.epochs,
            args.fine_tune_epochs,
            args.fine_tune_layers,
        )
    elif args.command == "evaluate":
        evaluate_model(args.model, args.data_dir, args.image_size, args.batch_size)
    elif args.command == "predict":
        predict_image(args.model, args.image, args.image_size, args.unknown_threshold)


if __name__ == "__main__":
    main()
