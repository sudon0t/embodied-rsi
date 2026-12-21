import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze import paired_rows
from grid import LIMIT, PICK, Scene
from holdout import measure, replay, score


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        self.scenes = [Scene((0, 0), goal, frozenset()) for goal in [(0, 1), (1, 0), (0, 2)]]

    def sample(self):
        def simple(model, observations):
            return [PICK if obs[-1] else 0 if obs[-3] else 3 for obs in observations]

        with patch('holdout.predict', simple), patch('grid.expert', side_effect=AssertionError):
            return measure(self.scenes, None)

    def test_replay_preserves_layout_order_and_terminal_actions(self):
        record = self.sample()
        self.assertEqual(record['actions'], ['34', '0' * LIMIT, '334'])
        with patch('holdout.predict', side_effect=AssertionError):
            metrics = replay(self.scenes, record)
        self.assertEqual(metrics['wins'], 2)
        self.assertEqual(metrics['traces'][0]['index'], 1)
        self.assertEqual(metrics['failures'], {'collision': 1})

    def test_rejects_inconsistent_results(self):
        for actions in (['3', '0' * LIMIT, '334'], ['340', '0' * LIMIT, '334'], ['34']):
            with self.assertRaises(ValueError):
                replay(self.scenes, dict(self.sample(), actions=actions))
        record = self.sample()
        record['metrics']['wins'] = 3
        with self.assertRaises(ValueError):
            replay(self.scenes, record)

    def test_no_overwrite_or_partial_cohort(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            with patch('holdout.measure', side_effect=AssertionError):
                with self.assertRaises(FileExistsError):
                    score(directory, directory)
                with self.assertRaises(FileNotFoundError):
                    score(directory, directory / 'new')
                self.assertFalse((directory / 'new').exists())

    def test_paired_difference_uses_seeds_not_episodes(self):
        seeds = [11, 23, 47, 71, 97]
        metrics = {(group, seed, split): {'success': .5}
                   for group in 'ABCDEF' for seed in seeds for split in ('dev', 'iid', 'ood')}
        metrics['D', 11, 'iid']['success'] = .25
        metrics['D', 97, 'iid']['success'] = .75
        row = next(row for row in paired_rows(metrics, seeds)
                   if row['split'] == 'iid' and row['contrast'] == 'D-C')
        self.assertEqual((row['positive'], row['ties'], row['negative']), (1, 3, 1))
        self.assertEqual(row['mean'], 0)
        self.assertAlmostEqual(row['sd'], (.125 / 4) ** .5)
        self.assertEqual(row['excluding_11'], .0625)
