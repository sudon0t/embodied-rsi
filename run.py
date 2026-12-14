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
from harness import propose, select
from policy import policy, predict, train


def fingerprint():
    source = b''.join(Path(__file__).with_name(name + '.py').read_bytes()
                      for name in ('grid', 'policy', 'harness', 'run'))
    return hashlib.sha256(source).hexdigest()


def save(folder, model, state):
    temporary = folder / 'next.pt'
    torch.save({'weights': model.state_dict(), 'state': state}, temporary)
    temporary.replace(folder / 'latest.pt')
    temporary = folder / 'next.json'
    temporary.write_text(json.dumps(state, allow_nan=False), encoding='utf8')
    temporary.replace(folder / 'log.json')


def run(folder, group, seed, device, resume=False, rounds=5, patience=0, stop_at=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = policy(device)
    dev = suite(7, 128)
    diagnostic = suite(8, 96, dev)
    excluded = set(dev + diagnostic)
    config = dict(group=group, seed=seed, device=device, rounds=rounds, patience=patience,
                  dev_seed=7, diagnostics_seed=8, dev_count=len(dev), diagnostic_count=len(diagnostic),
                  source_sha256=fingerprint(), torch=str(torch.__version__), python=platform.python_version(),
                  hardware=torch.cuda.get_device_name() if device == 'cuda' else platform.processor(),
                  query_cap=2048 + rounds * 1024, update_cap=180 + rounds * 80)
    start = time.perf_counter()
    if resume:
        checkpoint = torch.load(folder / 'latest.pt', map_location=device, weights_only=True)
        state = checkpoint['state']
        if state['config'] != config:
            raise ValueError('Incompatible checkpoint configuration or code')
        model.load_state_dict(checkpoint['weights'])
        state['dev'] = evaluate(dev, partial(predict, model))[0]
        save(folder, model, state)
    else:
        folder.mkdir(parents=True, exist_ok=False)
        harness = dict(hard=.5, replay=0 if group == 'A' else .125)
        warmup = train(model, seed, harness, [], excluded, 2048, 180)
        initial = evaluate(dev, partial(predict, model))[0]
        rng = Random(seed)
        random_dev = evaluate(dev, lambda batch: [rng.randrange(5) for obs in batch])[0]
        revision = subprocess.run(['git', 'rev-parse', '--verify', '--quiet', 'HEAD'],
                                  capture_output=True, text=True).stdout.strip()
        state = dict(config=config, revision=revision or None, harness=harness, version=0,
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
        child = deepcopy(model)
        training = train(child, seed * 1000 + number, candidate, replay, excluded, 1024, 80)
        trial = evaluate(dev, partial(predict, child))[0]
        before = state['dev']
        model, retained, dev_result, accepted = select(model, child, parent, candidate, before, trial)
        elapsed = time.perf_counter() - start
        state.update(harness=retained, dev=dev_result, version=state['version'] + int(accepted),
                     rejected=0 if accepted else state['rejected'] + 1, seconds=state['seconds'] + elapsed)
        history.append(dict(round=number, feedback=feedback, parent=parent, action=action,
                            scores=scores, candidate=candidate, training=training, trial=trial,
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
    args = parser.parse_args()
    for group in ('ABCDEF' if args.group == 'all' else args.group):
        run(args.out / f'{group}-{args.seed}', group, args.seed, args.device, args.resume,
            patience=args.patience)
