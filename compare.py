import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

import torch

from harness import propose, signals
from policy import policy
from run import weights_hash
from study import PLAN, partitions, study_id, verify


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def require(condition, where):
    if not condition:
        raise ValueError(f'Inconsistent experiment record: {where}')


def calibration_rows(source):
    rows = []
    for folder in ('low', 'mid', 'high', 'average', 'cuda'):
        for seed in ([101] if folder == 'cuda' else [11, 101]):
            path = source / folder / f'D-{seed}' / 'log.json'
            state = json.loads(path.read_text(encoding='utf8'))
            config = state['config']
            history = state['history']
            require(config['group'] == 'D' and seed == config['seed'] and
                    len(history) == config['rounds'] == 5, path)
            rows.append(dict(setting=folder, seed=seed, device=config['device'], lr=config['lr'],
                             average=config.get('average', False), accepts=state['version'],
                             mean=mean(entry['wins'] for entry in history) / config['dev_count'],
                             final=state['dev']['success'], seconds=state['seconds']))
    return rows


def audit(folder, state, plan, group, seed, checkpoints):
    config = state['config']
    history = state['history']
    count = len(plan['layouts']['dev'])
    require(config['group'] == group and config['seed'] == seed and config['checkpoint'] == 'latest.pt' and
            config['dev_seed'] == plan['layout_seeds']['dev'] and
            config['diagnostics_seed'] == plan['layout_seeds']['diagnostic'] and
            config['experiment'] == study_id(plan) and config['source_sha256'] == plan['source_sha256'] and
            config['reserved_count'] == len(plan['layouts']['iid']) + len(plan['layouts']['ood']) and
            config['dev_count'] == count and config['diagnostic_count'] == len(plan['layouts']['diagnostic'])
            and len(history) == plan['rounds'] and
            all(config[key] == plan[key] for key in ('rounds', 'lr', 'average', 'batch_size', 'patience', 'device')),
            folder)
    current = dict(hard=.5, replay=0 if group == 'A' else .125)
    best = state['initial']
    version = 0
    training = [state['warmup']]
    require(training[0]['seed'] == seed and training[0]['lr'] == .003, folder)
    weights = training[0]['weights_sha256']
    rows = []
    for number, entry in enumerate(history, 1):
        where = f'{folder} round {number}'
        feedback = entry['feedback']
        rng_seed = seed * 100 + number
        proposal = propose(group, current, feedback, history[:number-1], Random(rng_seed))
        require(proposal == (entry['action'], entry['candidate'], entry['scores']) and
                entry['signals'] == signals(feedback) and entry['parent'] == current and
                number == entry['round'] and feedback['wins'] + sum(feedback['failures'].values())
                == config['diagnostic_count'], where)
        trial, reference = entry['trial'], entry['reference']
        for metrics in (trial, reference):
            require(metrics['wins'] + len(metrics['traces']) == count and
                    metrics['success'] == metrics['wins'] / count, where)
        training.extend([entry['training'], entry['reference_training']])
        for stats, settings in zip(training[-2:], (entry['candidate'], current)):
            expected = int(stats['queries'] * settings['replay']) if feedback['failures'] else 0
            require(stats['seed'] == seed * 1000 + number and stats['lr'] == config['lr']
                    and stats['replay_count'] == expected, where)
        if group in 'AB':
            require(trial == reference and training[-1] == training[-2], where)
        accepted = trial['wins'] - best['wins'] >= plan['accept_min_wins']
        require(accepted == entry['accepted'] and entry['gain'] == trial['success'] - best['success']
                and entry['paired_gain'] == trial['success'] - reference['success'], where)
        if accepted:
            current, best = entry['candidate'], trial
            weights = entry['training']['weights_sha256']
            version += 1
        require(entry['retained'] == current and entry['wins'] == best['wins']
                and entry['version'] == version, where)
        alternative = propose('F', entry['parent'], feedback, [], Random(rng_seed))[0] if group == 'D' else ''
        rows.append(dict(group=group, seed=seed, round=number, action=entry['action'],
                         without_history=alternative, replay_signal=entry['signals']['replay'],
                         trial=trial['wins'], reference=reference['wins'], accepted=accepted,
                         retained=best['wins'], gain=entry['gain'], paired_gain=entry['paired_gain'],
                         hard=current['hard'], replay=current['replay'], seconds=entry['seconds']))
    require(current == state['harness'] and best == state['dev'] and version == state['version']
            and weights == state['weights_sha256'], folder)
    for index, stats in enumerate(training):
        require([stats['queries'], stats['updates']] == plan['branch' if index else 'warmup']
                and stats['examples'] == stats['updates'] * plan['batch_size']
                and len(stats['loss']) == stats['updates'], folder)
    queries = sum(item['queries'] for item in training)
    updates = sum(item['updates'] for item in training)
    require(queries == config['query_cap'] and updates == config['update_cap'], folder)
    if checkpoints:
        load_checkpoint(folder, state)
    return rows, dict(group=group, seed=seed, initial=state['initial']['wins'], wins=best['wins'],
                      success=best['success'], accepts=version, late=sum(row['accepted'] for row in rows[1:]),
                      declines=sum(row['gain'] < 0 for row in rows), queries=queries, updates=updates,
                      seconds=state['seconds'], mean_steps=best['mean_success_steps'],
                      collisions=best['collision'], invalid=best['invalid'], timeout=best['timeout'])


def load_checkpoint(folder, state):
    saved = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True)
    model = policy('cpu')
    model.load_state_dict(saved['weights'])
    require(weights_hash(model) == state['weights_sha256'] and
            json.loads(json.dumps(saved['state'])) == state, folder)
    return model.eval()


def audit_runs(source, plan, groups, checkpoints=False):
    rounds, runs, runtimes = [], [], set()
    states = {}
    for seed in plan['seeds']:
        baseline = None
        for group in groups:
            folder = source / f'{group}-{seed}'
            state = json.loads((folder / 'log.json').read_text(encoding='utf8'))
            states[group, seed] = state
            initial = (state['warmup'], state['initial'], state['random_wins'])
            if baseline is None:
                baseline = initial
            require(initial == baseline, folder)
            runtimes.add(tuple(state['config'][key] for key in ('python', 'torch', 'hardware', 'threads')))
            records, final = audit(folder, state, plan, group, seed, checkpoints)
            rounds.extend(records)
            runs.append(final)
    require(len(runtimes) == 1, 'mixed runtimes')
    return states, rounds, runs


def summarize(source, output, checkpoints=False):
    plan = json.loads(PLAN.read_text(encoding='utf8'))
    verify(plan, partitions())
    groups = plan['stages']['controls']
    seeds = plan['seeds']
    _, rounds, runs = audit_runs(source, plan, groups, checkpoints)
    scores = {(item['group'], item['seed']): item['success'] for item in runs}
    pairs = []
    for left, right in ['DC', 'DB', 'BA', 'DA']:
        diffs = {str(seed): scores[left, seed] - scores[right, seed] for seed in seeds}
        pairs.append(dict(contrast=f'{left}-{right}', **diffs, mean=mean(diffs.values()),
                          sd=stdev(diffs.values()), mean_excluding_11=mean(
                              value for seed, value in diffs.items() if seed != '11')))
    summary = []
    curves = []
    count = len(plan['layouts']['dev'])
    for group in groups:
        subset = [row for row in runs if row['group'] == group]
        summary.append(dict(group=group, mean=mean(row['success'] for row in subset),
                            sd=stdev(row['success'] for row in subset),
                            accepts=sum(row['accepts'] for row in subset),
                            late=sum(row['late'] for row in subset),
                            declines=sum(row['declines'] for row in subset),
                            total_seconds=sum(row['seconds'] for row in subset)))
        for number in range(plan['rounds'] + 1):
            selected = [row for row in rounds if row['group'] == group and row['round'] == number]
            values = [row['retained'] for row in selected] if number else [row['initial'] for row in subset]
            curves.append(dict(group=group, round=number, mean=mean(values)/count, sd=stdev(values)/count))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [('rounds', rounds), ('runs', runs), ('summary', summary), ('paired', pairs),
                       ('curves', curves)]:
        write_table(output / f'{name}.csv', rows)
    plot(output / 'development.svg', curves)
    print(f'{len(runs)} runs, {len(rounds)} rounds checked. History changed',
          sum(row['action'] != row['without_history'] for row in rounds if row['group'] == 'D'),
          'D proposals.')


def plot(path, curves):
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 468">',
             '<rect width="780" height="468" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#203449">',
             '<text x="44" y="30" font-size="19">Retained policy · development success</text>',
             '<text x="44" y="54">Mean ± sample SD over five seeds · 128 layouts · round 0 = warmup</text>']
    for tick in range(6):
        top = 398 - 62 * tick
        chart.append(f'<text x="20" y="{top+4}">{tick*20}%</text>')
        chart.append(f'<path d="M68 {top}H744" stroke="#dbe3eb"/>')
        chart.append(f'<text x="{100+118*tick}" y="420">{tick}</text>')
    for slot, (color, label) in enumerate([('#3a649d', 'A · fixed'), ('#157558', 'B · fixed replay'),
                                            ('#b66208', 'C · random'), ('#a02c61', 'D · feedback')]):
        chart.append(f'<text x="{88+171*slot}" y="451" fill="{color}">{label}</text>')
        points = []
        for row in curves:
            if row['group'] != label[0]:
                continue
            left = 90 + 118*row['round'] + 9*slot
            top = 398 - 310*row['mean']
            error = 310*row['sd']
            points.append(f'{left},{top:.2f}')
            chart.append(f'<path d="M{left} {top-error:.2f}v{2*error:.2f}" stroke="{color}"/>')
            chart.append(f'<circle cx="{left}" cy="{top:.2f}" r="4" fill="{color}"/>')
        coords = ' '.join(points)
        chart.append(f'<polyline points="{coords}" fill="none" stroke-width="2" stroke="{color}"/>')
    path.write_text('\n'.join(chart + ['</g></svg>']), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoints', action='store_true')
    parser.add_argument('--calibration', type=Path)
    args = parser.parse_args()
    summarize(args.source, args.output, args.checkpoints)
    if args.calibration:
        write_table(args.output / 'calibration.csv', calibration_rows(args.calibration))
