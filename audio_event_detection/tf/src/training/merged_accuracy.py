"""Serializable training metric for a shared silence/unknown rejection label."""

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="AED")
class MergedRejectionAccuracy(tf.keras.metrics.Mean):
    def __init__(self, rejection_indices=(), name="merged_rejection_accuracy", **kwargs):
        super().__init__(name=name, **kwargs)
        self.rejection_indices = tuple(rejection_indices)

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, self.dtype)
        predicted = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
        chosen = tf.one_hot(predicted, tf.shape(y_pred)[-1], dtype=self.dtype)
        scores = tf.reduce_sum(y_true * chosen, axis=-1)
        if len(self.rejection_indices) == 2:
            # Choose the predicted class FIRST; never sum prediction probabilities.
            # Soft targets credit either rejection label when rejection is predicted.
            first, second = self.rejection_indices
            rejection_score = y_true[..., first] + y_true[..., second]
            scores = tf.where(
                tf.logical_or(predicted == first, predicted == second),
                rejection_score, scores,
            )
        return super().update_state(scores, sample_weight)

    def get_config(self):
        return {**super().get_config(), "rejection_indices": list(self.rejection_indices)}
