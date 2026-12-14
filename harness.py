from collections import defaultdict
from statistics import mean


def propose(group, parent, feedback, history, rng):
    if group in 'AB':
        return 'fixed', parent.copy(), {}
    choices = {}
    for field, low, high, step in [('hard', .25, .75, .25), ('replay', 0, .375, .125)]:
        for sign in (-1, 1):
            value = parent[field] + sign * step
            if low <= value <= high:
                choices[field + ('+' if sign > 0 else '-')] = dict(parent, **{field: value})
    if group == 'C':
        return choose(choices, {key: 0 for key in choices}, rng)
    failures = feedback['failures']
    stuck = sum(failures.get(key, 0) for key in ('loop', 'collision', 'miss'))
    signals = {'hard': feedback['levels']['4'] - feedback['levels']['13'],
               'replay': stuck / max(1, sum(failures.values())) - .5}
    gains = defaultdict(list)
    for record in history:
        gains[record['action']].append(record['gain'])
    scores = {}
    for action in choices:
        prior = signals[action[:-1]] * (1 if action.endswith('+') else -1)
        scores[action] = ((0 if group == 'E' else .1 * prior) +
                          (0 if group == 'F' else mean(gains[action] or [0])))
    return choose(choices, scores, rng)


def choose(choices, scores, rng):
    action = rng.choice([key for key in choices if scores[key] == max(scores.values())])
    return action, choices[action], scores


def select(parent, child, current, proposed, before, after):
    if after['wins'] > before['wins']:
        return child, proposed, after, True
    return parent, current, before, False
