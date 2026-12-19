import tempfile
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch

from grid import LIMIT, PICK, Scene, evaluate, expert, suite
from harness import propose, select, signals
from run import run
from study import partitions, specification, verify


class LoopTests(unittest.TestCase):
    def test_frozen_partitions(self):
        splits = partitions()
        layouts = [scene.layout for scenes in splits.values() for scene in scenes]
        self.assertEqual(len(set(layouts)), 128 + 96 + 512 + 512)
        self.assertTrue(all(len(scene.walls) == 18 for scene in splits['ood']))
        plan = specification(splits)
        verify(plan, splits)
        plan['layouts']['iid'].pop()
        with self.assertRaises(ValueError):
            verify(plan, splits)
        with self.assertRaises(ValueError):
            run(Path('unused'), 'A', 11, 'cpu', reserved={splits['dev'][0].layout})

    def test_planner_and_splits(self):
        dev = suite(7, 128)
        self.assertEqual(dev, suite(7, 128))
        self.assertFalse(set(dev).intersection(suite(8, 96, dev)))
        for scene in dev:
            point = scene.start
            for _ in range(LIMIT):
                point, event = scene.step(point, expert(scene, point))
                if event == 'success':
                    break
            self.assertEqual(event, 'success')

    def test_feedback_without_expert(self):
        scene = Scene((0, 0), (0, 1), frozenset())
        with patch('grid.expert', side_effect=AssertionError):
            for action, reason in [(0, 'collision'), (PICK, 'miss')]:
                metrics, replay = evaluate([scene], lambda batch: [action])
                self.assertEqual(metrics['failures'], {reason: 1})
                self.assertEqual(replay, [(scene, scene.start)])
            metrics, _ = evaluate([scene], lambda batch: [PICK if batch[0][-1] else 3])
            self.assertEqual(metrics['mean_success_steps'], 2)

    def test_rollback_and_acceptance(self):
        for wins in (0, 1, 2):
            model, harness, metrics, accepted = select('old', 'new', 0, 1, {'wins': 1}, {'wins': wins})
            self.assertEqual((model, harness, metrics['wins'], accepted),
                             ('new', 1, 2, True) if wins == 2 else ('old', 0, 1, False))

    def test_memory_changes_proposal(self):
        parent = dict(hard=.5, replay=.125)
        feedback = dict(wins=1, failures={'loop': 3}, levels={'4': .5, '13': .4})
        history = [dict(action='replay+', gain=.3, paired_gain=-.2)]
        self.assertEqual(propose('D', parent, feedback, [], Random(1))[0], 'replay+')
        self.assertEqual(propose('D', parent, feedback, history, Random(1))[0], 'hard+')
        self.assertEqual(propose('F', parent, feedback, history, Random(1))[0], 'replay+')

    def test_feedback_tracks_absolute_stuck_rate(self):
        for count in (62, 29, 0):
            feedback = dict(wins=96-count, failures={'loop': count}, levels={'4': .5, '13': .4})
            self.assertAlmostEqual(signals(feedback)['replay'], count / 96 - .5)

    def test_fixed_pair_has_no_marginal_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            state = run(Path(directory) / 'fixed', 'B', 101, 'cpu', rounds=1)
            record = state['history'][0]
            self.assertEqual(record['paired_gain'], 0)
            self.assertEqual(record['reference_training'], record['training'])
            self.assertEqual(record['trial'], record['reference'])
            self.assertEqual(state['config']['query_cap'], 4096)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            full, split = Path(directory) / 'full', Path(directory) / 'split'
            original = run(full, 'D', 11, 'cpu', rounds=2)
            run(split, 'D', 11, 'cpu', rounds=2, stop_at=1)
            resumed = run(split, 'D', 11, 'cpu', resume=True, rounds=2)
            for state in (original, resumed):
                first, second = state['history']
                self.assertEqual(first['retained'], second['parent'])
                for record in state['history']:
                    record.pop('seconds')
                    self.assertEqual(record['paired_gain'],
                                     record['trial']['success'] - record['reference']['success'])
            self.assertEqual(original['history'], resumed['history'])
            weights = [torch.load(folder / 'latest.pt', weights_only=True)['weights'] for folder in (full, split)]
            self.assertTrue(all(torch.equal(value, weights[1][key]) for key, value in weights[0].items()))
