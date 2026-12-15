"""Focused tests for Google Speech Commands preprocessing."""

import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from omegaconf import OmegaConf


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from audio_event_detection.tf.src.preprocessing import LibrosaMelSpecPatchesPipeline  # noqa: E402
from audio_event_detection.tf.src.datasets.base import BaseAEDTFDataset  # noqa: E402
from audio_event_detection.tf.src.utils.parse_config import _parse_preprocessing_section  # noqa: E402
from audio_event_detection.tf.wrappers.datasets.utils import _get_time_pipeline  # noqa: E402


def write_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.round(samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


class GSCWaveformPipelineTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.noise_dir = self.root / "_background_noise_"
        self.noise_dir.mkdir()

        samples = np.linspace(-0.5, 0.5, 32000, dtype=np.float32)
        write_pcm16(self.noise_dir / "training_noise.wav", samples)
        write_pcm16(self.noise_dir / "second_training_noise.wav", samples[::-1])
        write_pcm16(self.noise_dir / "reserved_noise.wav", np.full(32000, 0.25))

        self.cfg = OmegaConf.create({
            "preprocessing": {
                "gsc_default": True,
                "target_rate": 16000,
                "sample_length": 1.0,
                "random_position": True,
                "time_shift_ms": 100,
                "background_noise_path": str(self.noise_dir),
                "background_frequency": 1.0,
                "background_volume": 0.1,
                "reserved_background_files": ["reserved_noise.wav"],
            },
            "dataset": {"seed": 120},
        })
        self.pipeline = self.configured_pipeline()

    def tearDown(self):
        self.tempdir.cleanup()

    def configured_pipeline(self):
        _parse_preprocessing_section(self.cfg.preprocessing)
        return _get_time_pipeline(self.cfg)

    def test_snr_config_bounds(self):
        del self.cfg.preprocessing["background_volume"]
        self.cfg.preprocessing.background_snr_db = [-10, -10]
        self.assertEqual(self.configured_pipeline().background_snr_db, (-10.0, -10.0))

        invalid_ranges = (5, [-5], [5, -5], [False, 5], ["-5", 5], [0, float("inf")], [float("nan"), 5])
        for invalid in invalid_ranges:
            with self.subTest(bounds=invalid):
                self.cfg.preprocessing.background_snr_db = invalid
                with self.assertRaisesRegex(ValueError, "background_snr_db"):
                    self.configured_pipeline()

        self.cfg.preprocessing.background_snr_db = None
        with self.assertRaisesRegex(ValueError, "background_volume"):
            self.configured_pipeline()

    def test_volume_config_preserves_seeded_waveforms(self):
        self.cfg.preprocessing.time_shift_ms = 0
        volume_only = self.configured_pipeline()
        self.cfg.preprocessing.background_snr_db = None
        null_range = self.configured_pipeline()
        wave_in = np.full(volume_only.num_samples, 0.99, dtype=np.float32)
        rng = np.random.default_rng(self.cfg.dataset.seed)

        for _ in range(3):
            rng.random()  # Background-frequency check in the legacy mixer.
            gain = float(rng.uniform(0.0, self.cfg.preprocessing.background_volume))
            source = volume_only.background_waves[rng.integers(len(volume_only.background_waves))]
            start = rng.integers(len(source) - volume_only.num_samples + 1)
            expected = np.clip(wave_in + gain * source[start : start + volume_only.num_samples], -1, 1)
            for pipeline in (volume_only, null_range):
                np.testing.assert_array_equal(pipeline(wave_in, label="yes", training=True), expected)

    def test_fixed_snr_uses_aligned_speech_samples_and_prevents_clipping(self):
        self.cfg.preprocessing.random_position = False
        self.cfg.preprocessing.background_volume = 0.0
        self.cfg.preprocessing.background_snr_db = [-6, -6]
        pipeline = self.configured_pipeline()

        rng = np.random.default_rng(self.cfg.dataset.seed)
        shift = rng.integers(-pipeline.max_shift_samples, pipeline.max_shift_samples + 1)
        wave_in = np.full(8000, 0.8, dtype=np.float32)
        active = slice(max(0, shift), wave_in.size + shift)
        noise = np.full(pipeline.num_samples, 0.4, dtype=np.float32)
        noise[active] = 0.2

        with patch.object(pipeline, "sample_background", return_value=noise):
            mixed = pipeline(wave_in, label="yes", training=True)

        self.assertEqual(mixed.dtype, np.float32)
        self.assertAlmostEqual(float(np.abs(mixed).max()), 0.999, places=6)
        # The trailing noise-only sample reveals the final gain of the noise.
        added_noise = noise[active] * (mixed[-1] / noise[-1])
        mixed_speech = mixed[active] - added_noise
        measured_snr = 10 * np.log10(np.mean(mixed_speech**2) / np.mean(added_noise**2))
        self.assertAlmostEqual(float(measured_snr), -6.0, places=5)

    def test_snr_draws_follow_the_seeded_uniform_distribution(self):
        self.cfg.preprocessing.background_snr_db = [-5, 20]
        pipeline = self.configured_pipeline()
        rng = np.random.default_rng(self.cfg.dataset.seed)
        speech = np.full(pipeline.num_samples, 0.2, dtype=np.float32)
        noise = np.full_like(speech, 0.1)

        with patch.object(pipeline, "sample_background", return_value=noise):
            for _ in range(5):
                rng.random()  # Background-frequency check.
                expected_snr = rng.uniform(-5, 20)
                mixed = pipeline.mix_background(speech, label="yes", training=True)
                measured_snr = 10 * np.log10(np.mean(speech**2) / np.mean((mixed - speech)**2))
                self.assertAlmostEqual(float(measured_snr), expected_snr, places=5)

    def test_snr_retries_unusable_noise_and_skips_empty_speech(self):
        self.cfg.preprocessing.background_snr_db = [0, 0]
        pipeline = self.configured_pipeline()
        speech = np.full(pipeline.num_samples, 0.25, dtype=np.float32)
        silence = np.zeros_like(speech)
        with patch.object(pipeline, "sample_background", side_effect=[silence, speech]) as sample:
            np.testing.assert_array_equal(pipeline.mix_background(silence, "yes", True), silence)
            np.testing.assert_array_equal(pipeline.mix_background(speech, "silence", True), speech)
            sample.assert_not_called()
            np.testing.assert_array_equal(pipeline.mix_background(speech, "yes", True), 2 * speech)
            self.assertEqual(sample.call_count, 2)

        with patch.object(pipeline, "sample_background", return_value=silence):
            np.testing.assert_array_equal(pipeline.mix_background(speech, "yes", True), speech)

    def test_fixed_length_uses_zero_padding(self):
        short = np.ones(8000, dtype=np.float32)
        output = self.pipeline.fix_length(short, training=False)
        self.assertEqual(output.shape, (16000,))
        np.testing.assert_array_equal(output[:8000], short)
        np.testing.assert_array_equal(output[8000:], np.zeros(8000))

    def test_evaluation_is_deterministic(self):
        wave_in = np.linspace(-0.25, 0.25, 12000, dtype=np.float32)
        first = self.pipeline(wave_in, label="yes", training=False)
        second = self.pipeline(wave_in, label="yes", training=False)
        np.testing.assert_array_equal(first, second)

    def test_training_noise_excludes_reserved_recording(self):
        self.assertEqual(
            set(self.pipeline.training_background_files),
            {"training_noise.wav", "second_training_noise.wav"},
        )
        self.assertNotIn("reserved_noise.wav", self.pipeline.training_background_files)

    def test_silence_does_not_receive_a_second_noise_mix(self):
        silence = np.zeros(16000, dtype=np.float32)
        output = self.pipeline(silence, label="silence", training=True)
        np.testing.assert_array_equal(output, silence)

    def test_strict_silence_provenance(self):
        training = pd.DataFrame(
            {
                "filename": [
                    "_st_generated/silence/training/"
                    "silence_00000_training_noise_00000000.wav"
                ],
                "category": ["silence"],
            }
        )
        validation = pd.DataFrame(
            {
                "filename": [
                    "_st_generated/silence/validation/"
                    "silence_00000_reserved_noise_00000000.wav"
                ],
                "category": ["silence"],
            }
        )
        self.pipeline.validate_silence_sources(training, "training")
        self.pipeline.validate_silence_sources(validation, "validation")

        with self.assertRaises(ValueError):
            self.pipeline.validate_silence_sources(validation, "training")
        with self.assertRaises(ValueError):
            self.pipeline.validate_silence_sources(training, "validation")

    def test_lazy_training_recomputes_augmentation(self):
        self.cfg.preprocessing.background_snr_db = [-5, 20]
        pipeline = self.configured_pipeline()
        write_pcm16(self.root / "yes.wav", np.full(16000, 0.2, dtype=np.float32))
        silence_path = (
            self.root
            / "silence_00000_training_noise_00000000.wav"
        )
        write_pcm16(silence_path, np.zeros(16000, dtype=np.float32))
        dataframe = pd.DataFrame(
            {
                "filename": ["yes.wav", silence_path.name],
                "category": ["yes", "silence"],
            }
        )
        freq_pipeline = LibrosaMelSpecPatchesPipeline(
            patch_length=96,
            overlap_frames=24,
            sr=16000,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window="hann",
            center=False,
            pad_mode="constant",
            power=1.0,
            n_mels=64,
            fmin=125,
            fmax=7500,
            norm=None,
            htk=True,
            db_scale=False,
            log_scale=True,
            peak_normalize=False,
        )
        dataset_builder = BaseAEDTFDataset(
            time_pipeline=pipeline,
            freq_pipeline=freq_pipeline,
            file_extension=".wav",
            expand_last_dim=True,
            seed=120,
        )
        dataset = dataset_builder.get_gsc_ds(
            df=dataframe,
            audio_path=str(self.root),
            used_classes=["yes", "silence"],
            batch_size=1,
            to_cache=True,
            shuffle=False,
            return_clip_labels=False,
            split_name="training",
        )

        first_epoch = next(iter(dataset))[0].numpy()
        second_epoch = next(iter(dataset))[0].numpy()
        self.assertEqual(first_epoch.shape, (1, 64, 96, 1))
        self.assertFalse(np.array_equal(first_epoch, second_epoch))

        reserved_path = self.root / "silence_00000_reserved_noise_00000000.wav"
        write_pcm16(reserved_path, np.zeros(16000, dtype=np.float32))
        with patch.object(pipeline, "sample_background", side_effect=AssertionError("Unexpected augmentation")):
            for split in ("validation", "test", "quantization"):
                with self.subTest(split=split):
                    split_rows = dataframe.copy()
                    if split in ("validation", "test"):
                        split_rows.loc[1, "filename"] = reserved_path.name
                    evaluation = dataset_builder.get_gsc_ds(
                        df=split_rows,
                        audio_path=str(self.root),
                        used_classes=["yes", "silence"],
                        batch_size=2,
                        to_cache=False,
                        shuffle=False,
                        return_clip_labels=False,
                        split_name=split,
                    )
                    features, _ = next(iter(evaluation))
                    self.assertEqual(features.shape, (2, 64, 96, 1))


if __name__ == "__main__":
    unittest.main()
