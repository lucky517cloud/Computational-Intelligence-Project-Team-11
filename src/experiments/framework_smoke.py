"""Run a tiny framework smoke check on the real TRAIN and VAL arrays.

Example from the repository root::

    python -m src.experiments.framework_smoke \
      --dataset data/processed/subset_64.npz \
      --train-indices data/splits/train_indices.csv \
      --val-indices data/splits/val_indices.csv

This intentionally never loads or evaluates TEST data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
import uuid
import zipfile


def _load_indices(path: Path, key: str | None) -> Any:
    import numpy as np

    suffix = path.suffix.lower()
    if suffix == ".csv":
        indices: list[int] = []
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                first = line.strip().split(",")[0].strip()
                if first.isdigit():
                    indices.append(int(first))
        if not indices:
            raise SystemExit(f"No integer indices found in CSV file: {path}")
        return np.asarray(indices, dtype=np.int64)
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            selected_key = key
            if selected_key is None:
                if len(archive.files) != 1:
                    raise SystemExit(
                        f"{path} has multiple arrays {archive.files}; provide the matching --*-key."
                    )
                selected_key = archive.files[0]
            if selected_key not in archive.files:
                raise SystemExit(f"Array {selected_key!r} not found in {path}; keys: {archive.files}.")
            return archive[selected_key]
    raise SystemExit(f"Expected a .csv, .npy, or .npz index file, got: {path}")


def _select_examples(indices: Any, maximum: int, seed: int) -> Any:
    import numpy as np

    indices = np.asarray(indices).reshape(-1)
    if indices.dtype.kind not in "iu":
        raise SystemExit("Split indices must be integers.")
    if maximum <= 0:
        raise SystemExit("Maximum sample counts must be positive.")
    if len(indices) > maximum:
        rng = np.random.default_rng(seed)
        positions = rng.choice(len(indices), size=maximum, replace=False)
        indices = indices[np.sort(positions)]
    return indices.astype(np.int64, copy=False)


def _build_smoke_model(tf: Any) -> Any:
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(64, 64, 3)),
            tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10),
        ],
        name="framework_smoke_classifier",
    )


def _make_datasets(
    tf: Any,
    train_images: Any,
    train_labels: Any,
    val_images: Any,
    val_labels: Any,
    *,
    batch_size: int,
    seed: int,
) -> tuple[Any, Any]:
    train_dataset = (
        tf.data.Dataset.from_tensor_slices((train_images, train_labels))
        .shuffle(len(train_labels), seed=seed, reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=False)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )
    val_dataset = (
        tf.data.Dataset.from_tensor_slices((val_images, val_labels))
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_dataset, val_dataset


def _to_minus1_1(images: Any) -> Any:
    import numpy as np

    if images.dtype == np.uint8:
        return images.astype(np.float32) / 127.5 - 1.0
    if not np.issubdtype(images.dtype, np.number):
        raise SystemExit(f"Images must be numeric; got {images.dtype}.")
    casted = images.astype(np.float32, copy=False)
    if not np.isfinite(casted).all():
        raise SystemExit("Images contain NaN or infinite values.")
    minimum, maximum = float(casted.min()), float(casted.max())
    if minimum >= -1.001 and maximum <= 1.001:
        return casted
    if minimum >= 0.0 and maximum <= 255.0:
        return casted / 127.5 - 1.0
    raise SystemExit(
        f"Expected preprocessed images in [-1, 1] or uint8/0..255 pixels; found [{minimum:.4g}, {maximum:.4g}]."
    )


def _read_npy_header(stream: Any, np: Any) -> tuple[tuple[int, ...], bool, Any]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise SystemExit(f"Unsupported NPY format version {version} in the dataset.")
    return tuple(shape), bool(fortran_order), np.dtype(dtype)


def _load_npz_headers(path: Path) -> dict[str, tuple[tuple[int, ...], bool, Any]]:
    """Read NPZ array metadata without materializing any image or label arrays."""
    import numpy as np

    if not path.exists():
        raise SystemExit(f"Dataset file not found: {path}")
    headers: dict[str, tuple[tuple[int, ...], bool, Any]] = {}
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                name for name in archive.namelist()
                if name.endswith(".npy") and "/" not in name and "\\" not in name
            ]
            for member in members:
                key = member[:-4]
                with archive.open(member) as stream:
                    headers[key] = _read_npy_header(stream, np)
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Could not read NPZ metadata from {path}: {exc}") from exc
    if not headers:
        raise SystemExit(f"No NumPy arrays found in dataset archive: {path}")
    return headers


def _resolve_images_key(
    headers: dict[str, tuple[tuple[int, ...], bool, Any]],
    configured: str | None,
) -> str:
    if configured is not None:
        if configured not in headers:
            raise SystemExit(f"Images key {configured!r} not in {sorted(headers)}.")
        return configured
    if "images" in headers:
        return "images"
    candidates = [
        key for key, (shape, _, _) in headers.items()
        if len(shape) == 4 and tuple(shape[1:]) == (64, 64, 3)
    ]
    if len(candidates) == 1:
        return candidates[0]
    shapes = {key: (shape, str(dtype)) for key, (shape, _, dtype) in headers.items()}
    raise SystemExit(f"Could not determine images key automatically; pass --images-key. Arrays: {shapes}")


def _resolve_labels_key(
    headers: dict[str, tuple[tuple[int, ...], bool, Any]],
    configured: str | None,
    num_images: int,
) -> str:
    import numpy as np

    if configured is not None:
        if configured not in headers:
            raise SystemExit(f"Labels key {configured!r} not in {sorted(headers)}.")
        return configured
    if "labels" in headers:
        return "labels"
    candidates = []
    for key, (shape, _, dtype) in headers.items():
        if shape == (num_images,) and np.issubdtype(dtype, np.integer):
            candidates.append(key)
    if len(candidates) == 1:
        return candidates[0]
    shapes = {key: (shape, str(dtype)) for key, (shape, _, dtype) in headers.items()}
    raise SystemExit(f"Could not determine labels key automatically; pass --labels-key. Arrays: {shapes}")


def _discard_exact(stream: Any, byte_count: int, *, path: Path, key: str) -> None:
    remaining = int(byte_count)
    while remaining:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise SystemExit(f"Dataset array {key!r} ended unexpectedly in {path}.")
        remaining -= len(chunk)


def _read_exact(stream: Any, byte_count: int, *, path: Path, key: str, row: int) -> bytes:
    payload = bytearray()
    while len(payload) < byte_count:
        chunk = stream.read(min(byte_count - len(payload), 1024 * 1024))
        if not chunk:
            raise SystemExit(f"Dataset array {key!r} ended unexpectedly at row {row} in {path}.")
        payload.extend(chunk)
    return bytes(payload)


def _read_npz_rows(
    path: Path,
    key: str,
    indices: Any,
    header: tuple[tuple[int, ...], bool, Any],
) -> Any:
    """Materialize only requested rows from a C-order NPZ array."""
    import numpy as np

    requested = np.asarray(indices).reshape(-1)
    shape, fortran_order, dtype = header
    if fortran_order:
        raise SystemExit(f"Dataset array {key!r} must use C order for selective sample loading.")
    if dtype.hasobject:
        raise SystemExit(f"Dataset array {key!r} must not use object dtype.")
    if requested.dtype.kind not in "iu" or len(requested) == 0:
        raise SystemExit(f"Requested rows for {key!r} must be a non-empty integer array.")
    if np.any(requested < 0) or np.any(requested >= shape[0]):
        raise SystemExit(f"Requested row for {key!r} is outside the dataset array bounds.")

    row_shape = shape[1:]
    row_bytes = math.prod(row_shape) * dtype.itemsize
    if row_bytes <= 0:
        raise SystemExit(f"Dataset array {key!r} has an invalid row shape {row_shape}.")
    unique_indices = np.unique(requested)
    rows: dict[int, Any] = {}
    try:
        with zipfile.ZipFile(path) as archive, archive.open(f"{key}.npy") as stream:
            observed_header = _read_npy_header(stream, np)
            if observed_header != header:
                raise SystemExit(f"Dataset array {key!r} metadata changed while reading {path}.")
            next_row = 0
            for index_value in unique_indices:
                index = int(index_value)
                _discard_exact(stream, (index - next_row) * row_bytes, path=path, key=key)
                payload = _read_exact(stream, row_bytes, path=path, key=key, row=index)
                rows[index] = np.frombuffer(payload, dtype=dtype).reshape(row_shape).copy()
                next_row = index + 1
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"Could not read selected rows from array {key!r} in {path}: {exc}") from exc
    return np.stack([rows[int(index)] for index in requested], axis=0)


def _validate_split_indices(dataset_size: int, train_indices: Any, val_indices: Any) -> None:
    import numpy as np

    train_indices = np.asarray(train_indices).reshape(-1)
    val_indices = np.asarray(val_indices).reshape(-1)
    if train_indices.dtype.kind not in "iu" or val_indices.dtype.kind not in "iu":
        raise SystemExit("TRAIN and VAL split indices must be integers.")
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise SystemExit("TRAIN and VAL must both contain at least one image.")
    if np.any(train_indices < 0) or np.any(train_indices >= dataset_size):
        raise SystemExit("TRAIN indices contain an out-of-range index.")
    if np.any(val_indices < 0) or np.any(val_indices >= dataset_size):
        raise SystemExit("VAL indices contain an out-of-range index.")
    if set(train_indices.tolist()).intersection(val_indices.tolist()):
        raise SystemExit("TRAIN and VAL indices overlap; refusing to smoke-test a leaking split.")
    if len(np.unique(train_indices)) != len(train_indices) or len(np.unique(val_indices)) != len(val_indices):
        raise SystemExit("TRAIN or VAL split contains duplicate indices.")


def _validate_sample_arrays(images: Any, labels: Any) -> None:
    import numpy as np

    if images.ndim != 4 or tuple(images.shape[1:]) != (64, 64, 3):
        raise SystemExit(f"Expected images with shape (N,64,64,3); got {images.shape}.")
    if labels.ndim != 1 or len(labels) != len(images):
        raise SystemExit(f"Expected one label per image; got images={len(images)}, labels={labels.shape}.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise SystemExit(f"Expected integer labels; got {labels.dtype}.")
    if np.any(labels < 0) or np.any(labels > 9):
        raise SystemExit("Labels must use the assignment-card integers 0 through 9.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Processed dataset NPZ.")
    parser.add_argument("--train-indices", type=Path, required=True, help="TRAIN split indices (.csv/.npy/.npz).")
    parser.add_argument("--val-indices", type=Path, required=True, help="VAL split indices (.csv/.npy/.npz).")
    parser.add_argument("--images-key", default=None, help="NPZ array key for images (default: auto-detect).")
    parser.add_argument("--labels-key", default=None, help="NPZ array key for labels (default: auto-detect).")
    parser.add_argument("--train-index-key", default=None)
    parser.add_argument("--val-index-key", default=None)
    parser.add_argument("--max-train-samples", type=int, default=64)
    parser.add_argument("--max-val-samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--verify-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify checkpoint save and resume mid-run (requires --steps >= 2).",
    )
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path.home() / ".cache" / "cse473" / "checkpoints",
        help="Checkpoint location outside the Git repository; use Drive for long runs.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "Smoke run requires NumPy and TensorFlow. Run it in the project's TensorFlow/Colab runtime."
        ) from exc

    if args.steps <= 0 or args.batch_size <= 0:
        raise SystemExit("--steps and --batch-size must be positive.")

    all_train_indices = _load_indices(args.train_indices, args.train_index_key)
    all_val_indices = _load_indices(args.val_indices, args.val_index_key)

    headers = _load_npz_headers(args.dataset)
    images_key = _resolve_images_key(headers, args.images_key)
    image_header = headers[images_key]
    image_shape, _, image_dtype = image_header
    if len(image_shape) != 4 or tuple(image_shape[1:]) != (64, 64, 3):
        raise SystemExit(f"Expected images with shape (N,64,64,3); got {image_shape}.")
    if not np.issubdtype(image_dtype, np.number):
        raise SystemExit(f"Images must be numeric; got {image_dtype}.")

    labels_key = _resolve_labels_key(headers, args.labels_key, image_shape[0])
    label_header = headers[labels_key]
    label_shape, _, label_dtype = label_header
    if label_shape != (image_shape[0],):
        raise SystemExit(f"Expected one label per image; got images={image_shape[0]}, labels={label_shape}.")
    if not np.issubdtype(label_dtype, np.integer):
        raise SystemExit(f"Expected integer labels; got {label_dtype}.")

    _validate_split_indices(image_shape[0], all_train_indices, all_val_indices)

    train_indices = _select_examples(all_train_indices, args.max_train_samples, args.seed)
    val_indices = _select_examples(all_val_indices, args.max_val_samples, args.seed + 1)

    selected_indices = np.concatenate((train_indices, val_indices))
    selected_images = _read_npz_rows(args.dataset, images_key, selected_indices, image_header)
    selected_labels = _read_npz_rows(args.dataset, labels_key, selected_indices, label_header)
    train_count = len(train_indices)
    train_images = _to_minus1_1(selected_images[:train_count])
    train_labels = selected_labels[:train_count].astype(np.int32, copy=False)
    val_images = _to_minus1_1(selected_images[train_count:])
    val_labels = selected_labels[train_count:].astype(np.int32, copy=False)
    del headers, selected_images, selected_labels
    _validate_sample_arrays(train_images, train_labels)
    _validate_sample_arrays(val_images, val_labels)

    print(
        f"Loaded dataset keys=({images_key!r}, {labels_key!r}), "
        f"train_sample={len(train_images)} (of {len(all_train_indices)}), "
        f"val_sample={len(val_images)} (of {len(all_val_indices)}), "
        f"classes_in_sample={sorted(set(train_labels.tolist()))}, "
        f"train_range=[{float(train_images.min()):.3f}, {float(train_images.max()):.3f}]"
    )

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def train_step(current_model: Any, optimizer: Any, batch: Any) -> dict[str, Any]:
        batch_images, batch_labels = batch
        with tf.GradientTape() as tape:
            logits = current_model(batch_images, training=True)
            loss = loss_fn(batch_labels, logits)
        gradients = tape.gradient(loss, current_model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, current_model.trainable_variables))
        accuracy = tf.reduce_mean(
            tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == batch_labels, tf.float32)
        )
        return {"loss": loss, "accuracy": accuracy}

    def eval_step(current_model: Any, batch: Any) -> dict[str, Any]:
        batch_images, batch_labels = batch
        logits = current_model(batch_images, training=False)
        loss = loss_fn(batch_labels, logits)
        accuracy = tf.reduce_mean(
            tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == batch_labels, tf.float32)
        )
        return {"loss": loss, "accuracy": accuracy}

    from src.training.optimizers import build_optimizer
    from src.training.run_record import load_run_record, validate_run_record
    from src.training.scheduler import build_learning_rate_schedule
    from src.training.trainer import Trainer, TrainerConfig

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"framework-smoke-{timestamp}-{uuid.uuid4().hex[:8]}"
    output_root = args.output_root
    repo_root = Path(__file__).resolve().parents[2]
    record_path = output_root / "results" / "runs" / f"{run_id}.json"
    history_path = output_root / "results" / "runs" / f"{run_id}.jsonl"
    checkpoint_dir = args.checkpoint_root / "framework-smoke" / run_id
    val_steps = max(1, math.ceil(len(val_labels) / args.batch_size))
    steps_per_epoch = max(1, math.ceil(len(train_labels) / args.batch_size))

    verify_resume = bool(args.verify_resume and args.steps >= 2)
    interrupt_after = max(1, args.steps // 2) if verify_resume else None
    val_interval = interrupt_after if interrupt_after else max(1, min(5, args.steps))
    ckpt_interval = interrupt_after if interrupt_after else max(1, min(5, args.steps))

    def make_optimizer() -> Any:
        schedule = build_learning_rate_schedule(
            "cosine",
            initial_learning_rate=1e-3,
            total_steps=args.steps,
            alpha=0.1,
        )
        return build_optimizer("adam", learning_rate=schedule)

    base_config = TrainerConfig(
        run_id=run_id,
        max_steps=args.steps,
        validation_interval_steps=val_interval,
        checkpoint_interval_steps=ckpt_interval,
        early_stopping_patience=0,
        monitor="val_loss",
        monitor_mode="min",
        seed=args.seed,
        study="framework_smoke",
        task="framework_smoke_real_data",
        model_name="framework_smoke_classifier",
        steps_per_epoch=steps_per_epoch,
        checkpoint_dir=str(checkpoint_dir),
        run_record_path=str(record_path),
        history_path=str(history_path),
        validation_steps=val_steps,
        resume=False,
    )

    if verify_resume:
        assert interrupt_after is not None
        seen_steps = 0

        def interrupting_train_step(current_model: Any, optimizer: Any, batch: Any) -> dict[str, Any]:
            nonlocal seen_steps
            seen_steps += 1
            if seen_steps > interrupt_after:
                raise RuntimeError("Simulated interruption to verify checkpoint resume.")
            return train_step(current_model, optimizer, batch)

        train_ds_1, val_ds_1 = _make_datasets(
            tf, train_images, train_labels, val_images, val_labels,
            batch_size=args.batch_size, seed=args.seed,
        )
        trainer_1 = Trainer(
            model=_build_smoke_model(tf),
            optimizer=make_optimizer(),
            train_dataset=train_ds_1,
            validation_dataset=val_ds_1,
            train_step_fn=interrupting_train_step,
            eval_step_fn=eval_step,
            config=base_config,
            repo_root=repo_root,
        )
        try:
            trainer_1.fit()
        except RuntimeError as exc:
            if "Simulated interruption" not in str(exc):
                raise

        resume_config = TrainerConfig(
            run_id=base_config.run_id,
            max_steps=base_config.max_steps,
            validation_interval_steps=base_config.validation_interval_steps,
            checkpoint_interval_steps=base_config.checkpoint_interval_steps,
            early_stopping_patience=base_config.early_stopping_patience,
            monitor=base_config.monitor,
            monitor_mode=base_config.monitor_mode,
            seed=base_config.seed,
            study=base_config.study,
            task=base_config.task,
            model_name=base_config.model_name,
            steps_per_epoch=base_config.steps_per_epoch,
            checkpoint_dir=base_config.checkpoint_dir,
            run_record_path=base_config.run_record_path,
            history_path=base_config.history_path,
            validation_steps=base_config.validation_steps,
            resume=True,
        )
        train_ds_2, val_ds_2 = _make_datasets(
            tf, train_images, train_labels, val_images, val_labels,
            batch_size=args.batch_size, seed=args.seed,
        )
        trainer = Trainer(
            model=_build_smoke_model(tf),
            optimizer=make_optimizer(),
            train_dataset=train_ds_2,
            validation_dataset=val_ds_2,
            train_step_fn=train_step,
            eval_step_fn=eval_step,
            config=resume_config,
            repo_root=repo_root,
        )
        restored_step = int(trainer.state.global_step.numpy())
        if restored_step != interrupt_after:
            raise RuntimeError(f"Expected resumed global_step={interrupt_after}, got {restored_step}.")
        record = trainer.fit()
        if not record.get("resumed"):
            raise RuntimeError("Run record did not mark resumed=True after checkpoint resume.")
    else:
        train_ds, val_ds = _make_datasets(
            tf, train_images, train_labels, val_images, val_labels,
            batch_size=args.batch_size, seed=args.seed,
        )
        trainer = Trainer(
            model=_build_smoke_model(tf),
            optimizer=make_optimizer(),
            train_dataset=train_ds,
            validation_dataset=val_ds,
            train_step_fn=train_step,
            eval_step_fn=eval_step,
            config=base_config,
            repo_root=repo_root,
        )
        record = trainer.fit()

    validate_run_record(record, require_finished=True)
    disk_record = load_run_record(record_path, validate=True, require_finished=True)

    # Verify best checkpoint reloads cleanly into a fresh model instance.
    reloaded_model = _build_smoke_model(tf)
    best_ckpt = tf.train.Checkpoint(model=reloaded_model)
    best_path = trainer.checkpoints.best_path
    if not best_path:
        raise RuntimeError("No best checkpoint was saved during smoke run.")
    best_ckpt.restore(best_path).expect_partial()
    sample_logits = reloaded_model(val_images[: min(4, len(val_images))], training=False)
    if not bool(tf.reduce_all(tf.math.is_finite(sample_logits)).numpy()):
        raise RuntimeError("Reloaded model produced non-finite logits.")

    print(f"Smoke run status: {disk_record['status']}")
    print(f"Resumed: {disk_record.get('resumed')} (count={disk_record.get('resume_count')})")
    print(f"Steps completed: {disk_record.get('training', {}).get('steps_completed')}")
    print(f"Best validation metrics: {disk_record.get('metrics', {}).get('best_validation')}")
    print(f"Run record: {record_path}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Best checkpoint reloaded: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
