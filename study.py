import argparse
import hashlib
import json
from pathlib import Path

from grid import CELLS, suite
from run import fingerprint, run, training_suites


PLAN = Path(__file__).with_name('configs') / 'study.json'
STAGES = {'controls': 'ABCD', 'ablations': 'EF'}


def partitions():
    dev, diagnostic = training_suites()
    iid = suite(1701, 512, dev + diagnostic)
    ood = suite(1702, 512, dev + diagnostic + iid, densities=(18,))
    return dict(dev=dev, diagnostic=diagnostic, iid=iid, ood=ood)


def encode(scene):
    walls = sum(1 << CELLS.index(point) for point in scene.walls)
    return f'{CELLS.index(scene.start)}:{CELLS.index(scene.goal)}:{walls:013x}'


def specification(splits):
    return dict(
        version=2, source_sha256=fingerprint(), driver_sha256=fingerprint(('study.py',)),
        stages=STAGES, seeds=[11, 23, 47, 71, 97], device='cpu', rounds=5, patience=0,
        lr=.003, average=False, warmup=[2048, 180], branch=[1024, 80], branches=2,
        batch_size=64, accept_min_wins=1, primary='paired D-C on iid after all selections',
        layout_seeds=dict(dev=7, diagnostic=8, iid=1701, ood=1702),
        layouts={name: [encode(scene) for scene in scenes] for name, scenes in splits.items()})


def study_id(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def verify(plan, splits):
    if plan != specification(splits):
        raise ValueError('Source, settings or layouts differ from the frozen study')


def execute(stage, output, resume=False):
    splits = partitions()
    plan = json.loads(PLAN.read_text(encoding='utf8'))
    verify(plan, splits)
    reserved = {scene.layout for name in ('iid', 'ood') for scene in splits[name]}
    for seed in plan['seeds']:
        for group in plan['stages'][stage]:
            folder = output / f'{group}-{seed}'
            state = run(folder, group, seed, plan['device'], rounds=plan['rounds'],
                        patience=plan['patience'], lr=plan['lr'], average=plan['average'],
                        resume=resume and folder.is_dir(), reserved=reserved, experiment=study_id(plan))
            if len(state['history']) != plan['rounds']:
                raise ValueError(f'Incomplete run: {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', *STAGES])
    parser.add_argument('--out', type=Path, default=Path('runs/study'))
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage == 'freeze':
        plan = specification(partitions())
        PLAN.parent.mkdir(exist_ok=True)
        with PLAN.open('x', encoding='utf8') as stream:
            json.dump(plan, stream, indent=2)
            stream.write('\n')
        print(study_id(plan))
    else:
        execute(args.stage, args.out, args.resume)
