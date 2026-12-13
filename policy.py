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


def train(model, seed, harness, replay, excluded, queries, updates):
    rng = Random(seed)
    samples, labels = [], []
    replay_count = int(queries * harness['replay']) if replay else 0
    for index in range(queries):
        if index < replay_count:
            scene, pos = rng.choice(replay)
        else:
            density = 13 if rng.random() < harness['hard'] else 4
            scene = generate(rng, density)
            while scene in excluded:
                scene = generate(rng, density)
            pos = scene.goal if rng.random() < 0.15 else scene.start
        samples.append(scene.observe(pos))
        labels.append(expert(scene, pos))
    device = next(model.parameters()).device
    inputs = torch.tensor(samples, device=device)
    targets = torch.tensor(labels, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    losses = []
    generator = torch.Generator().manual_seed(seed)
    for _ in range(updates):
        batch = torch.randint(queries, (64,), generator=generator).to(device)
        loss = nn.functional.cross_entropy(model(inputs[batch]), targets[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return dict(loss=torch.stack(losses).tolist(), queries=queries, replay_count=replay_count,
                updates=updates, examples=64 * updates)
