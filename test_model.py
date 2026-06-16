import os
import glob
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from configs.build_config import build_config
from dataset.nas import SpikingDS, WORDS_COMM, WORDS_ALL
from dataset.collate_fn import collate_fn
from models.networks.s4d_recognition import NeuromorphicAudioS4D

def move_to_device(batch, dev):
    return {
        k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items() if isinstance(v, torch.Tensor)
    }

files = glob.glob(f"{Path.home()}/Datasets/NAS_GSC/dataset_aedat/stop/*")
random.shuffle(files)

cfg = build_config()
ds = SpikingDS(files, cfg)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

num_classes = 11 if cfg.dataset.version == 'commands' else 35
words_list = WORDS_COMM if cfg.dataset.version == 'commands' else WORDS_ALL

model = NeuromorphicAudioS4D(
    num_channels=cfg.dataset.num_channels,
    d_model=128,
    num_classes=num_classes,
    n_layers=4,
    d_state=64,
    dropout=0.0
).to(device)

# ckpt_path = 'results/recognition/TWÓJ_FOLDER/best_model.pth'
# model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

for data in ds:
    if data is None:
        continue

    batch = collate_fn([data])
    if not batch:
        continue
        
    batch = move_to_device(batch, device)

    with torch.no_grad():
        logits = model(
            channels=batch["channels"],
            polarities=batch["polarities"],
            dt=batch["dt"],
            mask=batch["mask"]
        )

    probs = torch.softmax(logits, dim=1)
    pred_idx = probs.argmax(dim=1).item()
    pred_word = words_list[pred_idx]
    true_word = words_list[data['y']]

    timestamps = data['timestamps'].numpy()
    channels = data['channels'].numpy()
    polarities = data['polarities'].numpy()

    plt.figure(figsize=(10, 4))
    plt.scatter(timestamps, channels, c=polarities, cmap='coolwarm', s=2, alpha=0.8)
    plt.title(f"True: {true_word} | Pred: {pred_word} (Conf: {probs[0, pred_idx]:.2f})")
    plt.xlabel("Time (us)")
    plt.ylabel("Channel")
    plt.show()