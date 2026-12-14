import tempfile
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch

from grid import LIMIT, PICK, Scene, evaluate, expert, suite
from harness import propose, select
from run import run


class LoopTests(unittest.TestCase):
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
        feedback = dict(failures={'loop': 3}, levels={'4': .5, '13': .4})
        history = [dict(action='replay+', gain=-.2)]
        self.assertEqual(propose('D', parent, feedback, [], Random(1))[0], 'replay+')
        self.assertEqual(propose('D', parent, feedback, history, Random(1))[0], 'hard+')
        self.assertEqual(propose('F', parent, feedback, history, Random(1))[0], 'replay+')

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
            self.assertEqual(original['history'], resumed['history'])
            weights = [torch.load(folder / 'latest.pt', weights_only=True)['weights'] for folder in (full, split)]
            self.assertTrue(all(torch.equal(value, weights[1][key]) for key, value in weights[0].items()))
