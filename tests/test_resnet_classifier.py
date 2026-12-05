"""Tests for Member 5's ResNet-type classifier and Trainer integration."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

try:
    import tensorflow as tf
except ImportError:
    tf = None

from src.models.classifiers.resnet import build_resnet_classifier


def test_resnet_rejects_non_rgb_or_invalid_stage_options():
    with pytest.raises(ValueError, match="RGB"):
        build_resnet_classifier(input_shape=(64, 64, 1))
    with pytest.raises(ValueError, match="four positive integers"):
        build_resnet_classifier(blocks_per_stage=(1, 1, 1))


@pytest.mark.skipif(tf is None, reason="TensorFlow is required")
def test_resnet_logits_and_shared_trainer_table_record(tmp_path: Path):
    from src.tools.make_tables import generate_tables
    from src.training.optimizers import build_optimizer
    from src.training.trainer import Trainer, TrainerConfig

    model = build_resnet_classifier(base_filters=4, blocks_per_stage=(1, 1, 1, 1))
    images = tf.random.stateless_uniform(
        (4, 64, 64, 3), seed=(5, 7), minval=-1.0, maxval=1.0
    )
    labels = tf.constant([0, 1, 2, 3], dtype=tf.int32)
    train_dataset = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2)
    validation_dataset = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def train_step(current_model, optimizer, batch):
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

    def eval_step(current_model, batch):
        batch_images, batch_labels = batch
        logits = current_model(batch_images, training=False)
        loss = loss_fn(batch_labels, logits)
        accuracy = tf.reduce_mean(
            tf.cast(tf.argmax(logits, axis=1, output_type=tf.int32) == batch_labels, tf.float32)
        )
        return {"loss": loss, "accuracy": accuracy}

    record_path = tmp_path / "runs" / "resnet-smoke.json"
    trainer = Trainer(
        model=model,
        optimizer=build_optimizer("adam", learning_rate=1e-3),
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_step_fn=train_step,
        eval_step_fn=eval_step,
        config=TrainerConfig(
            run_id="resnet-smoke",
            max_steps=2,
            validation_interval_steps=1,
            checkpoint_interval_steps=1,
            early_stopping_patience=0,
            study="advanced_classifiers",
            task="smoke_test",
            table_id="2.1",
            model_name="resnet18_type_classifier",
            checkpoint_dir=str(tmp_path / "checkpoints"),
            run_record_path=str(record_path),
            history_path=str(tmp_path / "runs" / "resnet-smoke.jsonl"),
        ),
    )

    output = model(images[:2], training=False)
    assert tuple(output.shape) == (2, 10)
    record = trainer.fit()
    assert record["status"] == "completed"
    assert record["table_id"] == "2.1"
    assert record["training"]["steps_completed"] == 2

    generated = generate_tables(tmp_path / "runs", tmp_path / "tables")
    assert (tmp_path / "tables" / "table_2_1.csv") in generated
    with (tmp_path / "tables" / "table_2_1.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["model"] == "resnet18_type_classifier"
    assert rows[0]["status"] == "completed"
