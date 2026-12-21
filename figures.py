from html import escape
from statistics import mean

from grid import SIZE


INK = '#183145'
MUTED = '#50687b'
GRID = '#d9e3e9'
TEAL = '#00756c'
ORANGE = '#b34c1e'
BLUE = '#315f9c'
NAMES = ['A   Fixed', 'B   Replay', 'C   Random', 'D   Feedback', 'E   No diagnosis', 'F   No history']


class Chart:
    def __init__(self, height, title, subtitle):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="{height}" viewBox="0 0 1140 {height}">',
                      f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>',
                      '<g font-family="Arial, sans-serif">']
        self.text(30, 39, title, 24, heavy=True)
        self.text(30, 67, subtitle, 15, MUTED)

    def text(self, left, top, content, size=14, color=INK, anchor='start', heavy=False):
        self.items.append(f'<text x="{left}" y="{top}" fill="{color}" font-size="{size}" '
                          f'text-anchor="{anchor}" font-weight="{700 if heavy else 400}">'
                          f'{escape(str(content))}</text>')

    def line(self, points, color=GRID, width=1):
        coords = ' '.join(f'{left:.2f},{top:.2f}' for left, top in points)
        self.items.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}" '
                          f'points="{coords}" stroke-linejoin="round" stroke-linecap="round"/>')

    def dot(self, left, top, color, radius=5):
        self.items.append(f'<circle cx="{left:.2f}" cy="{top:.2f}" r="{radius}" fill="{color}"/>')

    def box(self, left, top, width, height, color):
        self.items.append(f'<rect x="{left}" y="{top}" width="{width}" height="{height}" '
                          f'rx="2" fill="{color}"/>')

    def save(self, path):
        path.write_text('\n'.join(self.items + ['</g></svg>']), encoding='utf8')


def performance(output, tables, groups, seeds):
    chart = Chart(674, 'Task success  /  selected policies',
                  'Mean ± sample SD across five training seeds. Development was used for selection; IID and OOD were held out.')
    data = {(row['group'], row['split']): row for row in tables['summary']}
    chart.box(20, 240, 1090, 36, '#e7f5f2')
    for index, name in enumerate(NAMES):
        chart.text(30, 149 + 38*index, name, 15, heavy=index == 3)
    for slot, (split, title, color) in enumerate([('dev', 'Development', BLUE), ('iid', 'IID · 4 / 13 walls', TEAL),
                                                  ('ood', 'OOD · 18 walls', ORANGE)]):
        left = 200 + slot*310
        chart.text(left, 107, title, 16, color, heavy=True)
        for tick in (0, 25, 50, 75, 100):
            horizontal = left + tick * 2
            chart.line([(horizontal, 124), (horizontal, 357)])
            chart.text(horizontal, 377, f'{tick}%', 12, MUTED, 'middle')
        for index, group in enumerate(groups):
            row = data[group, split]
            top = 144 + 38*index
            mid = left + 200 * row['success']
            half = 200 * row['success_sd']
            chart.line([(mid-half, top), (mid+half, top)], color, 2.5)
            chart.dot(mid, top, color)
            chart.text(left+218, top+5, f"{row['success']:.2%}", 14, color, heavy=group == 'D')
    chart.text(30, 424, 'Paired IID differences  /  percentage points', 18, heavy=True)
    chart.text(30, 451, 'Same seed, same layouts. Positive values favor the first method.', 14, MUTED)
    names = ['D-C', 'D-E', 'D-F', 'D-B', 'B-A', 'D-A']
    ticks = [str(seed) for seed in seeds] + ['mean', 'sd']
    for slot, key in enumerate(ticks):
        chart.text(282+125*slot, 482, key.upper(), 13, MUTED, 'middle')
    for row in tables['paired']:
        if row['split'] != 'iid':
            continue
        top = 507 + names.index(row['contrast'])*26
        chart.text(30, top, row['contrast'], heavy=True)
        for slot, key in enumerate(ticks):
            value = 100 * row[key]
            color = MUTED if not value or key == 'sd' else TEAL if value > 0 else ORANGE
            label = f'{value:+.2f}' if value and key != 'sd' else f'{value:.2f}'
            chart.text(282+125*slot, top, label, 14, color, 'middle', key == 'mean')
    chart.save(output / 'performance.svg')


def learning(output, rows, groups, seeds):
    chart = Chart(736, 'Learning dynamics  /  rounds 1–5',
                  'Thin lines: individual seeds. Thick lines: mean. Loss: candidate batch average. Other metrics: retained state.')
    fields = [('success', 'Dev success', '0–100%', 1), ('loss', 'Cross-entropy', '0–0.5', .5),
              ('collision', 'Collision rate', '0–3%', .03), ('loop', 'Loop failures', '0–128', 128),
              ('hard', 'Hard share', '0–75%', .75), ('replay', 'Replay share', '0–37.5%', .375)]
    for slot, (_, title, scale, _) in enumerate(fields):
        chart.text(192+141*slot, 107, title, 14, anchor='middle', heavy=True)
        chart.text(192+141*slot, 127, scale, 12, MUTED, 'middle')
    chart.text(1050, 107, 'Decisions', 14, anchor='middle', heavy=True)
    chart.text(1050, 127, '1    2    3    4    5', 12, MUTED, 'middle')
    for index, group in enumerate(groups):
        top = 148+86*index
        chart.text(30, top+35, NAMES[index], 13, heavy=group == 'D')
        records = [[row for row in rows if row['group'] == group and row['seed'] == seed] for seed in seeds]
        for slot, (key, _, _, limit) in enumerate(fields):
            left = 142 + 141*slot
            curves = [[row[key] for row in batch] for batch in records]
            chart.box(left, top, 100, 60, '#f2f6f8')
            for values in curves:
                chart.line([(left+25*number, top+60-60*value/limit)
                            for number, value in enumerate(values)], '#adbfcc')
            chart.line([(left+25*number, top+60-60*mean(values)/limit)
                        for number, values in enumerate(zip(*curves))], TEAL if group == 'D' else BLUE, 2.6)
        for seed_slot, batch in enumerate(records):
            for round_slot, row in enumerate(batch):
                chart.box(1008+17*round_slot, top+12*seed_slot, 15, 10, TEAL if row['accepted'] else '#e7cbb9')
    chart.text(30, 685, 'Decision rows, top to bottom: seeds 11, 23, 47, 71, 97. Columns: rounds 1 to 5.', 14, MUTED)
    chart.box(30, 701, 16, 12, TEAL)
    chart.text(55, 712, 'Accepted')
    chart.box(161, 701, 16, 12, '#e7cbb9')
    chart.text(186, 712, 'Rejected')
    chart.save(output / 'learning.svg')


def costs(output, tables, groups):
    chart = Chart(588, 'Failure modes and compute',
                  'Failure counts pool 5 × 512 episodes per split. Collision rate is the mean fraction of actions, not episodes.')
    data = {(row['group'], row['split']): row for row in tables['summary']}
    for index, group in enumerate(groups):
        chart.text(30, 151 + 38*index, NAMES[index], heavy=group == 'D')
    for slot, (split, color) in enumerate([('iid', TEAL), ('ood', ORANGE)]):
        left = 193+456*slot
        chart.text(left, 110, split.upper() + '   Loop / collision failures', 15, color, heavy=True)
        chart.text(left+326, 110, 'Collision rate', 14, MUTED)
        for index, group in enumerate(groups):
            row = data[group, split]
            top = 146+38*index
            loops, hits = row['fail_loop'], row['fail_collision']
            chart.box(left, top-7, loops/6, 14, color)
            chart.box(left+loops/6, top-7, hits/6, 14, INK)
            chart.text(left+224, top+5, f'{loops} / {hits}')
            chart.text(left+350, top+5, f"{row['collision']:.2%}")
    chart.line([(30, 377), (1108, 377)])
    chart.text(30, 411, 'Equal budget: 12,288 expert queries and 980 updates per run', 17, heavy=True)
    chart.text(30, 440, 'Mean training + selection time (s) versus mean IID difference from A (percentage points).', 14, MUTED)
    for index, group in enumerate(groups):
        left = 30+181*index
        elapsed = mean(row['seconds'] for row in tables['training'] if row['group'] == group)
        gain = 100 * (data[group, 'iid']['success'] - data['A', 'iid']['success'])
        chart.box(left, 460, 165, 94, '#e7f5f2' if group == 'D' else '#f2f6f8')
        chart.text(left+12, 486, f'{group}    {elapsed:.2f} s', 15, heavy=True)
        chart.text(left+12, 531, f'{gain:+.2f} pp', 21, TEAL if group == 'D' else INK)
    chart.save(output / 'costs.svg')


def examples(output, splits, episodes):
    chart = Chart(470, 'Same layout, different outcome  /  seed 97',
                  'First IID disagreement in each direction. S = start, G = goal. Dots show visited cells. Orange marks a failed route.')
    actions = [episodes[group, 97, 'iid']['actions'] for group in 'DF']
    for pair, wins in enumerate((True, False)):
        index = next((number for number, (left, right) in enumerate(zip(*actions))
                      if left.endswith('4') == wins and right.endswith('4') != wins), None)
        if index is None:
            chart.text(30+556*pair, 110, 'No disagreement in this direction.')
            continue
        scene = splits['iid'][index]
        for slot, group in enumerate('DF'):
            left = 30+556*pair+265*slot
            record = actions[slot][index]
            success = record.endswith('4')
            color = TEAL if success else ORANGE
            chart.text(left, 112, f'{group}  ·  layout {index}', 18, heavy=True)
            for row in range(SIZE):
                for col in range(SIZE):
                    fill = INK if (row, col) in scene.walls else '#edf2f5'
                    chart.box(left+33*col, 134+33*row, 31, 31, fill)
            point = scene.start
            path = [point]
            for action in record:
                point, _ = scene.step(point, int(action))
                path.append(point)
            coords = [(left+15+33*col, 149+33*row) for row, col in path]
            chart.line(coords, color, 3)
            for horizontal, top in coords:
                chart.dot(horizontal, top, color, 4)
            for label, (row, col) in [('S', scene.start), ('G', scene.goal)]:
                chart.dot(left+15+33*col, 149+33*row, INK, 12)
                chart.text(left+15+33*col, 154+33*row, label, 13, 'white', 'middle', True)
            chart.text(left, 396, ('Success' if success else 'Timeout') + f' · {len(record)} steps',
                       15, color, heavy=True)
            chart.text(left, 423, record, 13, MUTED)
    chart.text(30, 453, 'Action codes: 0 up   1 down   2 left   3 right   4 pick', 13, MUTED)
    chart.save(output / 'examples.svg')


def draw(output, tables, groups, seeds, splits, episodes):
    performance(output, tables, groups, seeds)
    learning(output, tables['rounds'], groups, seeds)
    costs(output, tables, groups)
    examples(output, splits, episodes)
