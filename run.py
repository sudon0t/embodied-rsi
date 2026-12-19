import argparse
import hashlib
import json
import platform
import subprocess
import time
from copy import deepcopy
from functools import partial
from pathlib import Path
from random import Random

import torch

from grid import evaluate, suite
from harness import propose, select, signals
from policy import policy, predict, train


MODULES = ('grid.py', 'policy.py', 'harness.py', 'run.py')


def fingerprint(files=MODULES):
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode())
        digest.update(Path(__file__).with_name(name).read_text(encoding='utf8').encode())
    return digest.hexdigest()


def weights_hash(model):
    digest = hashlib.sha256()
    for value in model.state_dict().values():
        digest.update(bytes(value.detach().cpu().flatten().view(torch.uint8).tolist()))
    return digest.hexdigest()


def git_info():
    def git(*args):
        return subprocess.run(['git', '--no-optional-locks', *args], cwd=Path(__file__).parent,
                              capture_output=True, text=True).stdout.strip()

    revision = git('rev-parse', '--verify', '--quiet', 'HEAD')
    changed = git('status', '--porcelain', '--', *MODULES, 'study.py')
    return dict(revision=revision or None, source_changes=changed.splitlines())


def training_suites():
    dev = suite(7, 128)
    return dev, suite(8, 96, dev)


def save(folder, model, state):
    temporary = folder / 'next.pt'
    torch.save({'weights': model.state_dict(), 'state': state}, temporary)
    temporary.replace(folder / 'latest.pt')
    temporary = folder / 'next.json'
    temporary.write_text(json.dumps(state, allow_nan=False), encoding='utf8')
    temporary.replace(folder / 'log.json')


def run(folder, group, seed, device, resume=False, rounds=5, patience=0, stop_at=None,
        lr=.003, average=False, reserved=(), experiment=None):
    if group not in tuple('ABCDEF') or not 0 < lr < 1:
        raise ValueError('Invalid group or learning rate')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = policy(device)
    dev, diagnostic = training_suites()
    excluded = {scene.layout for scene in dev + diagnostic}
    if excluded.intersection(reserved):
        raise ValueError('Held-out layout in training or development suite')
    excluded.update(reserved)
    config = dict(group=group, seed=seed, device=device, rounds=rounds, patience=patience,
                  dev_seed=7, diagnostics_seed=8, dev_count=len(dev), diagnostic_count=len(diagnostic),
                  source_sha256=fingerprint(), torch=str(torch.__version__), python=platform.python_version(),
                  hardware=torch.cuda.get_device_name() if device == 'cuda' else platform.processor(),
                  system=platform.system(), threads=1, lr=lr, average=average, experiment=experiment,
                  reserved_count=len(reserved), checkpoint='latest.pt', batch_size=64,
                  query_cap=2048 + rounds * 2048, update_cap=180 + rounds * 160)
    start = time.perf_counter()
    if resume:
        checkpoint = torch.load(folder / 'latest.pt', map_location=device, weights_only=True)
        state = checkpoint['state']
        if state['config'] != config:
            raise ValueError('Incompatible checkpoint configuration or code')
        model.load_state_dict(checkpoint['weights'])
        if weights_hash(model) != state['weights_sha256']:
            raise ValueError('Checkpoint weights do not match recorded state')
        save(folder, model, state)
    else:
        folder.mkdir(parents=True, exist_ok=False)
        harness = dict(hard=.5, replay=0 if group == 'A' else .125)
        warmup = train(model, seed, harness, [], excluded, 2048, 180, .003)
        warmup['weights_sha256'] = weights_hash(model)
        initial = evaluate(dev, partial(predict, model))[0]
        rng = Random(seed)
        random_dev = evaluate(dev, lambda batch: [rng.randrange(5) for obs in batch])[0]
        state = dict(config=config, **git_info(), harness=harness, version=0,
                     weights_sha256=warmup['weights_sha256'],
                     warmup=warmup, random_wins=random_dev['wins'], initial=initial, dev=initial,
                     history=[], rejected=0, seconds=time.perf_counter() - start)
        save(folder, model, state)
    history = state['history']
    while len(history) < rounds and (not patience or state['rejected'] < patience):
        if stop_at is not None and len(history) >= stop_at:
            break
        start = time.perf_counter()
        number = len(history) + 1
        feedback, replay = evaluate(diagnostic, partial(predict, model))
        parent = state['harness']
        action, candidate, scores = propose(group, parent, feedback, history, Random(seed * 100 + number))

        def fit_branch(settings):
            branch = deepcopy(model)
            stats = train(branch, seed * 1000 + number, settings, replay, excluded, 1024, 80, lr, average)
            stats['weights_sha256'] = weights_hash(branch)
            return branch, stats, evaluate(dev, partial(predict, branch))[0]

        child, training, trial = fit_branch(candidate)
        _, reference_training, reference = fit_branch(parent)
        before = state['dev']
        model, retained, dev_result, accepted = select(model, child, parent, candidate, before, trial)
        elapsed = time.perf_counter() - start
        state.update(harness=retained, dev=dev_result, weights_sha256=weights_hash(model),
                     version=state['version'] + int(accepted),
                     rejected=0 if accepted else state['rejected'] + 1, seconds=state['seconds'] + elapsed)
        history.append(dict(round=number, feedback=feedback, parent=parent, action=action,
                            signals=signals(feedback), scores=scores, candidate=candidate,
                            training=training, trial=trial, reference_training=reference_training,
                            reference=reference, paired_gain=trial['success'] - reference['success'],
                            gain=trial['success'] - before['success'], accepted=accepted,
                            retained=retained, wins=dev_result['wins'], version=state['version'], seconds=elapsed))
        save(folder, model, state)
    print(group, seed, 'random / warmup / retained wins out of 128:', state['random_wins'],
          state['initial']['wins'], [record['wins'] for record in history], round(state['seconds'], 2))
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=list('ABCDEF') + ['all'], default='D')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path, default=Path('runs'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--patience', type=int, default=0, choices=range(6))
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--average', action='store_true')
    args = parser.parse_args()
    for group in ('ABCDEF' if args.group == 'all' else args.group):
        run(args.out / f'{group}-{args.seed}', group, args.seed, args.device, args.resume,
            patience=args.patience, lr=args.lr, average=args.average)
