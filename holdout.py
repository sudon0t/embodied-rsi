import argparse
import json
import platform
import time
from pathlib import Path

import torch

from compare import audit_runs, load_checkpoint, require
from grid import LIMIT, PICK, evaluate
from policy import predict
from run import fingerprint, git_info
from study import PLAN, partitions, study_id, verify


TEST_SPLITS = ('iid', 'ood')


def cohort(source, checkpoints=False):
    plan = json.loads(PLAN.read_text(encoding='utf8'))
    splits = partitions()
    verify(plan, splits)
    layouts = [scene.layout for batch in splits.values() for scene in batch]
    require(len(layouts) == len(set(layouts)), 'overlapping layouts')
    groups = plan['stages']['controls'] + plan['stages']['ablations']
    states, rounds, runs = audit_runs(source, plan, groups)
    models = {}
    if checkpoints:
        torch.set_num_threads(1)
        for (group, seed), state in states.items():
            folder = source / f'{group}-{seed}'
            config = state['config']
            require(config['python'] == platform.python_version() and config['torch'] == str(torch.__version__)
                    and config['threads'] == torch.get_num_threads(), folder)
            models[group, seed] = load_checkpoint(folder, state)
    return plan, splits, states, rounds, runs, models


def trajectories(scenes, choose):
    actions = [''] * len(scenes)
    active = list(range(len(scenes)))

    def step(observations):
        choices = choose(active, observations)
        pending = []
        for index, observation, action in zip(active, observations, choices, strict=True):
            require(0 <= action <= PICK, 'invalid action')
            actions[index] += str(action)
            if not (action == PICK and observation[-1]):
                pending.append(index)
        active[:] = pending
        return choices

    metrics, _ = evaluate(scenes, step)
    return metrics, actions


def measure(scenes, model):
    start = time.perf_counter()
    metrics, actions = trajectories(scenes, lambda indices, observations: predict(model, observations))
    elapsed = time.perf_counter() - start
    metrics.pop('traces')
    return dict(metrics=metrics, actions=actions, seconds=elapsed)


def replay(scenes, record):
    actions = record['actions']
    require(len(actions) == len(scenes) and all(0 < len(row) <= LIMIT for row in actions),
            'episode count or length')
    steps = iter(range(LIMIT))

    def recorded(indices, observations):
        number = next(steps)
        require(all(number < len(actions[index]) for index in indices), 'truncated trajectory')
        return [int(actions[index][number]) for index in indices]

    metrics, actual = trajectories(scenes, recorded)
    require(actual == actions and {key: value for key, value in metrics.items() if key != 'traces'}
            == record['metrics'], 'episode replay')
    return metrics


def binding(plan, group, seed, state):
    return dict(study=study_id(plan), group=group, seed=seed, weights=state['weights_sha256'],
                version=state['version'], harness=state['harness'])


def score(source, output):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite evaluation directory: {output}')
    plan, splits, states, _, _, models = cohort(source, checkpoints=True)
    metadata = dict(study=study_id(plan), evaluator=fingerprint(('holdout.py', 'compare.py')),
                    git_base=git_info()['revision'], python=platform.python_version(),
                    torch=str(torch.__version__), hardware=platform.processor(), threads=torch.get_num_threads())
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'manifest.json').open('x', encoding='utf8') as stream:
        json.dump(metadata, stream, indent=2)
    print(f'All {len(models)} checkpoints verified before evaluation.')
    with torch.inference_mode():
        for (group, seed), model in models.items():
            record = binding(plan, group, seed, states[group, seed])
            for name in TEST_SPLITS:
                record[name] = measure(splits[name], model)
            with (output / f'{group}-{seed}.json').open('x', encoding='utf8') as stream:
                json.dump(record, stream, allow_nan=False, indent=2)
    print(f'Wrote {len(models)} paired evaluations to {output}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out is None:
        plan, _, _, rounds, runs, models = cohort(args.source, checkpoints=True)
        print(study_id(plan), len(models), 'models,', len(rounds), 'rounds verified; no inference.')
    else:
        score(args.source, args.out)
