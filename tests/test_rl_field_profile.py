"""Field-centred training keeps seeded jitter and hides the sampled angle."""
from dataclasses import replace
import json
from math import degrees, radians
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from sim.rl import stress_run, train_stress
from sim.rl.adaptive import Calibrated, NOMINAL
from sim.rl.surface import Surface


PROFILE = dict(pitch_deg=27.16, floor_rgb=[48.5, 51.5, 42.5], paint_rgb=[199.5, 193.5, 204.5])


class FieldProfileTest(unittest.TestCase):
    def test_validate_profile_and_ignore_private_metadata(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'profile.json'
            path.write_text(json.dumps(dict(PROFILE, filename='private')))
            self.assertEqual(train_stress.read_field_profile(path), PROFILE)
            with self.assertRaisesRegex(ValueError, '--surface'):
                train_stress.train(1, 1, 1, Path(folder), field_profile=path)
            for invalid in (None, {}, dict(PROFILE, pitch_deg=float('nan')),
                            dict(PROFILE, pitch_deg=True), dict(PROFILE, paint_rgb=[0, 1]),
                            dict(PROFILE, floor_rgb=[256, 3, 0]), dict(PROFILE, floor_rgb=[1, 2, '3'])):
                path.write_text(json.dumps(invalid))
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    train_stress.read_field_profile(path)

    def test_centres_shift_without_changing_seeded_jitter(self):
        for seed in (100001, 170009):
            baseline = Surface.sample(seed)
            sampled = Surface.sample(seed, PROFILE)
            self.assertEqual(sampled, Surface.sample(seed, PROFILE))
            self.assertEqual(baseline, Surface.sample(seed))
            self.assertAlmostEqual(sampled.pitch_deg + degrees(NOMINAL),
                                   PROFILE['pitch_deg'] + baseline.pitch_deg)
            np.testing.assert_array_equal(np.subtract(sampled.floor_rgb, baseline.floor_rgb), [10, 13, 4])
            np.testing.assert_array_equal(np.subtract(sampled.paint_rgb, baseline.paint_rgb), [-13, -19, -8])
            self.assertEqual(replace(sampled, pitch_deg=baseline.pitch_deg, floor_rgb=baseline.floor_rgb,
                                     paint_rgb=baseline.paint_rgb), baseline)

    def test_training_and_validation_use_only_measured_pitch_as_prior(self):
        weights = [1., 2., 3., 4., 5.]
        with patch.object(train_stress, 'rollout') as regular, patch.object(train_stress, 'run_domain') as field:
            train_stress.train_trial((weights, 100001))
            regular.assert_called_once_with(weights, 100001, short=True)
            field.assert_not_called()
            for seed in (100001, 170009):
                train_stress.train_trial((weights, seed), profile=PROFILE)
                field.assert_called_with(weights, Surface.sample(seed, PROFILE), short=True,
                                         pitch_prior=radians(PROFILE['pitch_deg']))
        self.assertEqual(Calibrated().pitch, NOMINAL)
        self.assertEqual(Calibrated(radians(27)).pitch, radians(27))

    def test_evaluation_reuses_training_domain_and_measured_prior(self):
        job = ([1., 2., 3., 4., 5.], 180001, None, 2)
        with patch.object(stress_run, 'run_domain') as run:
            stress_run.episode(job, profile=PROFILE)
            run.assert_called_once_with(job[0], Surface.sample(job[1], PROFILE), record=None,
                                        laps=2, pitch_prior=radians(PROFILE['pitch_deg']))
            with patch.object(stress_run, 'scenario', Surface, create=True):
                stress_run.episode(job)
            run.assert_called_with(job[0], Surface.sample(job[1]), record=None, laps=2, pitch_prior=NOMINAL)
        with self.assertRaisesRegex(ValueError, '--surface'):
            stress_run.evaluate(None, None, 1, 1, 1, 320, False, field_profile=Path('profile.json'))
