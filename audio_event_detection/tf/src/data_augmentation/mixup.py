"""Batch mixup for the TensorFlow AED training flow.

Mixing is performed in train_step, never in the inference graph. The original
algorithm samples one Beta coefficient per batch and permutes without filtering
class labels (same-class pairs and fixed points are intentional).
"""

import math
from numbers import Integral, Real

import tensorflow as tf


def validate_mixup_config(config, multi_label=False):
    """Validate an optional YAML section and return explicit defaults."""
    if config is None:
        return dict(enable=False, alpha=0.2, lambda_value=None, warmup_epochs=5)
    if not hasattr(config, "keys"):
        raise ValueError("data_augmentation.Mixup must be a mapping")
    unknown = set(config.keys()) - {"enable", "alpha", "lambda", "warmup_epochs"}
    if unknown:
        raise ValueError(f"Unknown data_augmentation.Mixup keys: {sorted(unknown)}")
    enabled = config.get("enable", False)
    alpha = config.get("alpha", 0.2)
    coefficient = config.get("lambda")
    warmup = config.get("warmup_epochs", 5)
    if not isinstance(enabled, bool):
        raise ValueError("data_augmentation.Mixup.enable must be a Boolean")
    if coefficient is not None and (
        isinstance(coefficient, bool) or not isinstance(coefficient, Real)
        or not math.isfinite(coefficient) or not 0 <= coefficient <= 1
    ):
        raise ValueError("data_augmentation.Mixup.lambda must be null or a finite number in [0, 1]")
    if coefficient is None and (
        isinstance(alpha, bool) or not isinstance(alpha, Real)
        or not math.isfinite(alpha) or alpha <= 0
    ):
        raise ValueError("data_augmentation.Mixup.alpha must be finite and positive for Beta sampling")
    if isinstance(warmup, bool) or not isinstance(warmup, Integral) or warmup < 0:
        raise ValueError("data_augmentation.Mixup.warmup_epochs must be a nonnegative integer")
    if enabled and multi_label:
        raise ValueError("Mixup currently supports single-label categorical training only")
    return dict(enable=enabled, alpha=alpha, lambda_value=coefficient, warmup_epochs=int(warmup))


def mixup_batch(features, labels, alpha=0.2, lambda_value=None):
    """Mix floating-point features and categorical targets with one scalar lambda.

    Gamma sampling in float64 avoids frequent underflow for small alpha. If both
    draws underflow, retry rather than changing the Beta distribution with a floor.
    TensorFlow's global seed controls both the draws and the random permutation.
    """
    features = tf.convert_to_tensor(features)
    labels = tf.cast(labels, tf.float32)
    if not features.dtype.is_floating:
        features = tf.cast(features, tf.float32)
    if lambda_value is None:
        def draw():
            return tf.random.gamma([2], alpha=tf.convert_to_tensor(alpha, dtype=tf.float64), dtype=tf.float64)

        draws = draw()
        draws = tf.while_loop(
            lambda value: tf.equal(tf.reduce_sum(value), 0.0),
            lambda value: [draw()],
            [draws],
        )[0]
        coefficient = draws[0] / tf.reduce_sum(draws)
    else:
        coefficient = tf.convert_to_tensor(lambda_value, dtype=tf.float64)
    partners = tf.random.shuffle(tf.range(tf.shape(features)[0]))
    feature_weight = tf.cast(coefficient, features.dtype)
    label_weight = tf.cast(coefficient, labels.dtype)
    return (
        feature_weight * features + (1 - feature_weight) * tf.gather(features, partners),
        label_weight * labels + (1 - label_weight) * tf.gather(labels, partners),
    )


@tf.keras.utils.register_keras_serializable(package="AED")
class MixupAccuracy(tf.keras.metrics.Mean):
    """Expected top-1 correctness; equals categorical accuracy for hard labels."""

    def __init__(self, name="accuracy", **kwargs):
        super().__init__(name=name, **kwargs)

    def update_state(self, y_true, y_pred, sample_weight=None):
        chosen = tf.one_hot(tf.argmax(y_pred, axis=-1), tf.shape(y_pred)[-1], dtype=self.dtype)
        scores = tf.reduce_sum(tf.cast(y_true, self.dtype) * chosen, axis=-1)
        return super().update_state(scores, sample_weight=sample_weight)


@tf.keras.utils.register_keras_serializable(package="AED")
class MixupSequential(tf.keras.Sequential):
    """Standard Sequential forward pass with mixup exclusively in train_step."""

    def __init__(self, layers=None, alpha=0.2, lambda_value=None, warmup_epochs=5, **kwargs):
        super().__init__(layers=layers, **kwargs)
        # Keras may enable XLA automatically on GPUs. RandomGamma in train_step
        # has no XLA_GPU_JIT kernel, including when that branch is in warmup.
        # Advertise this limitation for automatic/explicit compile and reloads.
        self.supports_jit = False
        self.configure_mixup(alpha, lambda_value, warmup_epochs)
        # A tensor flag is read on every batch by a traced train_step. It is
        # runtime state, re-established by MixupWarmup for each fit invocation.
        self.mixup_active = tf.Variable(warmup_epochs == 0, trainable=False, dtype=tf.bool)

    def configure_mixup(self, alpha, lambda_value, warmup_epochs):
        values = validate_mixup_config({
            "enable": True, "alpha": alpha, "lambda": lambda_value,
            "warmup_epochs": warmup_epochs,
        })
        self.mixup_alpha = values["alpha"]
        self.mixup_lambda = values["lambda_value"]
        self.mixup_warmup_epochs = values["warmup_epochs"]

    def train_step(self, data):
        features, labels, sample_weight = tf.keras.utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise ValueError("Mixup does not support sample weights or class_weight; use unweighted batches")
        features, labels = tf.cond(
            self.mixup_active,
            lambda: mixup_batch(features, labels, self.mixup_alpha, self.mixup_lambda),
            lambda: (features, tf.cast(labels, tf.float32)),
        )
        return super().train_step((features, labels))

    def get_config(self):
        return {
            **super().get_config(), "alpha": self.mixup_alpha,
            "lambda_value": self.mixup_lambda, "warmup_epochs": self.mixup_warmup_epochs,
        }

    @classmethod
    def from_config(cls, config, custom_objects=None):
        config = dict(config)
        alpha = config.pop("alpha", 0.2)
        coefficient = config.pop("lambda_value", None)
        warmup = config.pop("warmup_epochs", 5)
        # Delegate nested layer/build deserialization to Keras Sequential.
        model = super().from_config(config, custom_objects=custom_objects)
        model.configure_mixup(alpha, coefficient, warmup)
        model.mixup_active.assign(warmup == 0)
        return model


class MixupWarmup(tf.keras.callbacks.Callback):
    """Use epoch indices from fit; a new staged run starts its own warmup."""

    def on_epoch_begin(self, epoch, logs=None):
        self.model.mixup_active.assign(epoch >= self.model.mixup_warmup_epochs)


def configure_mixup_model(model, config):
    """Apply current YAML settings to new/legacy augmented Sequential models.

    Reuse existing layers without nesting the wrapper, preserving layers[-1] as
    the inference classifier for both export and quantized-candidate selection.
    """
    if config["enable"]:
        kwargs = {key: config[key] for key in ("alpha", "lambda_value", "warmup_epochs")}
        if isinstance(model, MixupSequential):
            model.configure_mixup(**kwargs)
            model.mixup_active.assign(config["warmup_epochs"] == 0)
            return model
        if not isinstance(model, tf.keras.Sequential):
            raise ValueError("Mixup expects an augmented Sequential checkpoint when resume_training is true")
        return MixupSequential(layers=list(model.layers), name=model.name,
                               trainable=model.trainable, **kwargs)
    if isinstance(model, MixupSequential):
        return tf.keras.Sequential(layers=list(model.layers), name=model.name,
                                   trainable=model.trainable)
    return model
