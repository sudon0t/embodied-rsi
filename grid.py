from collections import Counter, deque
from dataclasses import dataclass
from random import Random

SIZE = 7
LIMIT = 24
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
PICK = 4
CELLS = [(row, col) for row in range(SIZE) for col in range(SIZE)]


@dataclass(frozen=True)
class Scene:
    start: tuple
    goal: tuple
    walls: frozenset

    @property
    def layout(self):
        return self.goal, self.walls

    def blocked(self, pos):
        return pos in self.walls or not all(0 <= coord < SIZE for coord in pos)

    def observe(self, pos):
        row, col = pos
        local = [int(self.blocked((row + dr, col + dc)))
                 for dr in range(-1, 2) for dc in range(-1, 2)]
        return local + [(self.goal[0] - row) / SIZE, (self.goal[1] - col) / SIZE,
                        int(pos == self.goal)]

    def step(self, pos, action):
        if action == PICK:
            return pos, 'success' if pos == self.goal else 'miss'
        dr, dc = MOVES[action]
        dest = pos[0] + dr, pos[1] + dc
        return (pos, 'collision') if self.blocked(dest) else (dest, 'move')

    def render(self, path):
        marks = {point: str(index % 10) for index, point in enumerate(path)}
        marks.update({self.start: 'S', self.goal: 'G'})
        return '\n'.join(' '.join('#' if (row, col) in self.walls else
                                  marks.get((row, col), '.') for col in range(SIZE))
                         for row in range(SIZE))


def expert(scene: Scene, pos: tuple) -> int:
    queue = deque([(pos, PICK)])
    seen = {pos}
    while queue:
        point, first = queue.popleft()
        if point == scene.goal:
            return first
        for action in range(4):
            dest, _ = scene.step(point, action)
            if dest not in seen:
                seen.add(dest)
                queue.append((dest, action if point == pos else first))
    raise ValueError('unreachable goal')


def generate(rng: Random, obstacles: int) -> Scene:
    while True:
        start, goal, *walls = rng.sample(CELLS, obstacles + 2)
        scene = Scene(start, goal, frozenset(walls))
        reached = {start}
        frontier = {start}
        for _ in range(LIMIT - 1):
            frontier = {scene.step(pos, action)[0] for pos in frontier
                        for action in range(4)} - reached
            if goal in frontier:
                return scene
            if not frontier:
                break
            reached.update(frontier)


def suite(seed, count, excluded=(), densities=(4, 13)):
    rng = Random(seed)
    seen = {scene.layout for scene in excluded}
    scenes = []
    while len(scenes) < count:
        scene = generate(rng, densities[len(scenes) % len(densities)])
        if scene.layout not in seen:
            scenes.append(scene)
            seen.add(scene.layout)
    return scenes


def evaluate(scenes, predict):
    paths = [[scene.start] for scene in scenes]
    actions = [[] for scene in scenes]
    events = [Counter() for scene in scenes]
    active = list(range(len(scenes)))
    for _ in range(LIMIT):
        if not active:
            break
        choices = predict([scenes[idx].observe(paths[idx][-1]) for idx in active])
        pending = []
        for idx, choice in zip(active, choices, strict=True):
            point, event = scenes[idx].step(paths[idx][-1], choice)
            events[idx][event] += 1
            actions[idx].append(choice)
            paths[idx].append(point)
            if event != 'success':
                pending.append(idx)
        active = pending
    failures = Counter()
    replay = []
    successful = []
    by_level = Counter()
    totals = Counter()
    traces = []
    for idx, scene in enumerate(scenes):
        log = events[idx]
        totals.update(log)
        if log['success']:
            successful.append(len(actions[idx]))
            by_level[len(scene.walls)] += 1
            continue
        reason = ('miss' if log['miss'] or scene.goal in paths[idx][:-1] else
                  'collision' if log['collision'] else
                  'loop' if len(set(paths[idx])) < len(paths[idx]) else 'timeout')
        failures[reason] += 1
        replay.append((scene, paths[idx][-2]))
        traces.append(dict(index=idx, reason=reason, actions=actions[idx], path=paths[idx]))
    steps = sum(totals.values())
    levels = Counter(len(scene.walls) for scene in scenes)
    return dict(wins=len(successful), success=len(successful) / len(scenes),
                steps=steps, mean_success_steps=sum(successful) / len(successful) if successful else None,
                collision=totals['collision'] / steps, miss=totals['miss'] / steps,
                invalid=(totals['collision'] + totals['miss']) / steps,
                timeout=len(active) / len(scenes), failures=dict(failures),
                levels={str(level): by_level[level] / count for level, count in levels.items()},
                traces=traces), replay
