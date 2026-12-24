"""
Train MobileNetV2 from a folder-per-class image dataset.

Expected:
data/images/
    Rice___Rice_Blast/
        image001.jpg
    Rice___Healthy/
        image002.jpg
    Tomato___Early_Blight/
        image003.jpg

The class folder names become the model output labels. Do not mix crops or
disease classes accidentally. Use independently collected, correctly labelled
images and keep near-duplicate photos in the same split.
"""
import argparse, json, random
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (224, 224)
BATCH = 32
SEED = 42

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/images")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--output_dir", default="models")
    args = parser.parse_args()

    root = Path(args.data_dir)
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    if len(classes) < 2:
        raise SystemExit("Need at least two class folders inside data/images.")
    paths, labels = [], []
    for idx, name in enumerate(classes):
        for p in (root / name).rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(p))
                labels.append(idx)
    if len(paths) < 20:
        raise SystemExit("Too few images. Add a larger, correctly labelled dataset first.")

    x_train, x_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=0.20, random_state=SEED, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    def load(path, label, training=False):
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(image, tf.float32)
        if training:
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, max_delta=20.0)
            image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        return image, tf.one_hot(label, len(classes))

    def dataset(paths_, labels_, training=False):
        ds = tf.data.Dataset.from_tensor_slices((paths_, labels_))
        if training:
            ds = ds.shuffle(len(paths_), seed=SEED)
        ds = ds.map(lambda p, y: load(p, y, training), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

    train_ds = dataset(x_train, y_train, True)
    val_ds = dataset(x_val, y_val)
    test_ds = dataset(x_test, y_test)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(len(classes), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy", metrics=["accuracy"]
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True, monitor="val_loss")
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    loss, accuracy = model.evaluate(test_ds, verbose=0)
    print(f"Holdout test loss: {loss:.4f}; accuracy: {accuracy:.4f}")

    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    print(classification_report(y_test, y_pred, labels=list(range(len(classes))),
                                target_names=classes, zero_division=0))
    print("Confusion matrix (test):")
    print(confusion_matrix(y_test, y_pred, labels=list(range(len(classes)))))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "mobilenetv2_crop_model.keras")
    (out / "class_names.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    print(f"Saved model and labels to {out.resolve()}")

if __name__ == "__main__":
    main()
