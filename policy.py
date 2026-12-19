import hashlib
from random import Random

import torch
from torch import nn

from grid import expert, generate


def policy(device):
    return nn.Sequential(nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Linear(64, 5)).to(device)


@torch.no_grad()
def predict(model, observations):
    batch = torch.tensor(observations, device=next(model.parameters()).device)
    return model(batch).argmax(1).tolist()


def train(model, seed, harness, replay, excluded, queries, updates, lr, average=False):
    rng = Random(seed)
    replay_rng = Random(seed + 1000000)
    digest = hashlib.sha256()
    hard_count = 0
    samples, labels = [], []
    replay_count = int(queries * harness['replay']) if replay else 0
    for index in range(queries):
        if index >= queries - replay_count:
            scene, pos = replay_rng.choice(replay)
        else:
            density = 13 if rng.random() < harness['hard'] else 4
            scene = generate(rng, density)
            while scene.layout in excluded:
                scene = generate(rng, density)
            pos = scene.goal if rng.random() < 0.15 else scene.start
            hard_count += density == 13
        samples.append(scene.observe(pos))
        labels.append(expert(scene, pos))
        digest.update(repr((scene.start, scene.goal, sorted(scene.walls), pos, labels[-1])).encode())
    device = next(model.parameters()).device
    inputs = torch.tensor(samples, device=device)
    targets = torch.tensor(labels, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    generator = torch.Generator().manual_seed(seed)
    totals = [torch.zeros_like(param) for param in model.parameters()] if average else []
    for step in range(updates):
        batch = torch.randint(queries, (64,), generator=generator).to(device)
        loss = nn.functional.cross_entropy(model(inputs[batch]), targets[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if average and step >= updates // 2:
            for total, param in zip(totals, model.parameters(), strict=True):
                total.add_(param.detach())
        losses.append(loss.detach())
    if average:
        with torch.no_grad():
            for total, param in zip(totals, model.parameters(), strict=True):
                param.copy_(total / (updates - updates // 2))
    return dict(loss=torch.stack(losses).tolist(), queries=len(labels), replay_count=replay_count,
                hard_fresh=hard_count, seed=seed, lr=lr, data_sha256=digest.hexdigest(),
                updates=updates, examples=64 * updates)
