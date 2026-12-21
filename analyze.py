import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from compare import require, write_table
from figures import draw
from holdout import TEST_SPLITS, binding, cohort, replay
from run import fingerprint
from study import study_id


SPLITS = ('dev', *TEST_SPLITS)
CONTRASTS = ('DC', 'DE', 'DF', 'DB', 'BA', 'DA')
FAILURES = ('loop', 'collision', 'miss', 'timeout')


def read_trials(source, plan, splits, states):
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf8'))
    require(manifest['study'] == study_id(plan) and
            manifest['evaluator'] == fingerprint(('holdout.py', 'compare.py')), source)
    metrics, episodes = {}, {}
    for (group, seed), state in states.items():
        path = source / f'{group}-{seed}.json'
        data = json.loads(path.read_text(encoding='utf8'))
        expected = binding(plan, group, seed, state)
        require(all(data[key] == value for key, value in expected.items()), path)
        metrics[group, seed, 'dev'] = state['dev']
        for split in TEST_SPLITS:
            record = data[split]
            metrics[group, seed, split] = replay(splits[split], record)
            episodes[group, seed, split] = record
    return metrics, episodes


def paired_rows(metrics, seeds):
    rows = []
    for split in SPLITS:
        for left, right in CONTRASTS:
            deltas = {str(seed): metrics[left, seed, split]['success'] -
                      metrics[right, seed, split]['success'] for seed in seeds}
            values = list(deltas.values())
            rows.append(dict(split=split, contrast=f'{left}-{right}', **deltas,
                             mean=mean(values), sd=stdev(values),
                             excluding_11=mean(value for seed, value in deltas.items() if seed != '11'),
                             positive=sum(value > 0 for value in values), ties=values.count(0),
                             negative=sum(value < 0 for value in values)))
    return rows


def level_rows(metrics, splits, groups, seeds):
    rows = []
    for split in TEST_SPLITS:
        for density in sorted({len(scene.walls) for scene in splits[split]}):
            batch = [scene for scene in splits[split] if len(scene.walls) == density]
            distance = mean(sum(abs(start-goal) for start, goal in zip(scene.start, scene.goal))
                            for scene in batch)
            for group in groups:
                values = [metrics[group, seed, split]['levels'][str(density)] for seed in seeds]
                rows.append(dict(split=split, obstacles=density, layouts=len(batch),
                                 manhattan=distance, group=group, mean=mean(values), sd=stdev(values)))
    return rows


def round_rows(states, decisions):
    rows = []
    retained = {key: state['initial'] for key, state in states.items()}
    for decision in decisions:
        key = decision['group'], decision['seed']
        entry = states[key]['history'][decision['round'] - 1]
        if entry['accepted']:
            retained[key] = entry['trial']
        metrics = retained[key]
        rows.append(dict(**decision, success=metrics['success'], collision=metrics['collision'],
                         timeout=metrics['timeout'], loop=metrics['failures'].get('loop', 0),
                         loss=mean(entry['training']['loss']), hard_signal=entry['signals']['hard']))
    return rows


def score_rows(metrics, episodes, runs):
    rows = []
    for run in runs:
        group, seed = run['group'], run['seed']
        for split in SPLITS:
            item = metrics[group, seed, split]
            stats = {key: item[key] for key in ('wins', 'success', 'mean_success_steps', 'steps',
                                                'collision', 'invalid', 'timeout')}
            counts = {f'fail_{key}': item['failures'].get(key, 0) for key in FAILURES}
            rows.append(dict(group=group, seed=seed, split=split, **stats, **counts,
                             evaluation_seconds=episodes.get((group, seed, split), {}).get('seconds')))
    return rows


def summarize(scores, groups):
    rows = []
    for group in groups:
        for split in SPLITS:
            subset = [row for row in scores if row['group'] == group and row['split'] == split]
            summary = dict(group=group, split=split)
            for key in ('success', 'mean_success_steps', 'collision', 'invalid', 'timeout'):
                values = [row[key] for row in subset]
                summary[key] = mean(values)
                summary[key + '_sd'] = stdev(values)
            for key in ('wins', 'steps', *('fail_' + reason for reason in FAILURES)):
                summary[key] = sum(row[key] for row in subset)
            rows.append(summary)
    return rows


def discordance(metrics, states, seeds):
    rows = []
    for left, right in CONTRASTS:
        for seed in seeds:
            for split in TEST_SPLITS:
                failed = [{trace['index'] for trace in metrics[group, seed, split]['traces']}
                          for group in (left, right)]
                rows.append(dict(contrast=f'{left}-{right}', seed=seed, split=split,
                                 same_weights=states[left, seed]['weights_sha256'] ==
                                 states[right, seed]['weights_sha256'],
                                 left_only=len(failed[1] - failed[0]), right_only=len(failed[0] - failed[1]),
                                 both_failed=len(failed[0] & failed[1])))
    return rows


def analyze(source, raw, output):
    plan, splits, states, decisions, runs, _ = cohort(source)
    groups = plan['stages']['controls'] + plan['stages']['ablations']
    seeds = plan['seeds']
    metrics, episodes = read_trials(raw, plan, splits, states)
    scores = score_rows(metrics, episodes, runs)
    tables = dict(scores=scores, summary=summarize(scores, groups), paired=paired_rows(metrics, seeds),
                  levels=level_rows(metrics, splits, groups, seeds), rounds=round_rows(states, decisions),
                  training=runs, discordance=discordance(metrics, states, seeds))
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_table(output / f'{name}.csv', rows)
    draw(output, tables, groups, seeds, splits, episodes)
    sizes = Counter(split for _, _, split in episodes)
    print(f'{len(states)} runs, {len(decisions)} rounds verified; '
          f'{sum(count * len(splits[split]) for split, count in sizes.items())} episodes replayed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('raw', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    analyze(args.source, args.raw, args.output)
