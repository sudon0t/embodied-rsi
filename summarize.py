import csv
import json
import sys
from pathlib import Path

from html import escape

from grid import suite


def summarize(source, output):
    output.mkdir(parents=True, exist_ok=True)
    chart = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 420">',
             '<rect width="1040" height="420" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#26364d">']
    for left, title in [(60, 'Retained'), (570, 'Candidate')]:
        chart.append(f'<text x="{left}" y="26">{title} · development success by round</text>')
        for tick in range(6):
            height = 330 - 56 * tick
            chart.append(f'<path d="M{left} {height}h400" stroke="#dae2eb"/>')
            chart.append(f'<text x="{left-43}" y="{height+5}">{20*tick}%</text>')
    colors = iter(['#2863ac', '#00845a', '#bf6500', '#b22555', '#7642aa', '#137686'])
    rows = []
    for path in sorted(source.glob('*/log.json')):
        state = json.loads(path.read_text(encoding='utf8'))
        config = state['config']
        label = f"{config['group']}-{config['seed']}"
        history = state['history']
        retained = [state['initial']['success']]
        for entry in history:
            retained.append(entry['wins'] / config['dev_count'])
            rows.append([label, entry['round'], entry['action'], entry['trial']['wins'],
                         entry['accepted'], entry['wins'], entry['retained']['hard'],
                         entry['retained']['replay'], entry['training']['loss'][-1], entry['seconds']])
        color = next(colors)
        slot = 'ABCDEF'.index(config['group'])
        chart.append(f'<text x="{80+150*slot}" y="396" fill="{color}">{escape(label)}</text>')
        for left, values in [(60, retained), (570, [None] + [item['trial']['success'] for item in history])]:
            points = []
            for number, value in enumerate(values):
                horizontal = left + 400 * number / config['rounds']
                if slot == 0:
                    chart.append(f'<text x="{horizontal}" y="353">{number}</text>')
                if value is not None:
                    vertical = 330 - 280 * value
                    points.append(f'{horizontal},{vertical}')
                    chart.append(f'<circle cx="{horizontal}" cy="{vertical}" r="{8-slot}" fill="none" stroke="{color}"/>')
            coords = ' '.join(points)
            chart.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        if config['group'] == 'D' and state['dev']['traces']:
            trace = state['dev']['traces'][0]
            scene = suite(config['dev_seed'], config['dev_count'])[trace['index']]
            path_points = [tuple(point) for point in trace['path']]
            print(label, trace['index'], trace['reason'], trace['actions'], scene.render(path_points), sep='\n')
    if not rows:
        raise ValueError('No completed rounds')
    chart.append('</g></svg>')
    (output / 'development.svg').write_text('\n'.join(chart), encoding='utf8')
    with (output / 'rounds.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['run', 'round', 'action', 'candidate_wins', 'accepted', 'retained_wins',
                         'hard', 'replay', 'last_batch_loss', 'seconds'])
        writer.writerows(rows)


if __name__ == '__main__':
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
