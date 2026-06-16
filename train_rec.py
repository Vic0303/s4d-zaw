import glob, os
import random
import torch
import datetime
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

from dataset.nas import SpikingDS
from configs.build_config import build_config
from dataset.collate_fn import collate_fn
from models.networks.s4d_recognition import NeuromorphicAudioS4D

OPTIMIZER_TYPE = "adam"
LR = 1e-3
WEIGHT_DECAY = 1e-4
USE_COSINE_SCHEDULER = True
EPOCHS = 5
SGD_MOMENTUM = 0.9
BATCH_SIZE = 4
DATA_FRACTION = 0.25

SEED = 42

def file_key(path_str: str) -> str:
    p = Path(path_str)
    return f"{p.parent.name}/{p.stem}"

def move_to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(dataloader, desc="Training"):
        if not batch: 
            continue
        batch = move_to_device(batch, device)

        optimizer.zero_grad()
        logits = model(
            channels=batch["channels"],
            polarities=batch["polarities"],
            dt=batch["dt"],
            mask=batch["mask"]
        )
        loss = criterion(logits, batch["y"])
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch["y"].size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == batch["y"]).sum().item()
        total += batch["y"].size(0)

    return total_loss / total, correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            if not batch: 
                continue
            batch = move_to_device(batch, device)
            logits = model(
                channels=batch["channels"],
                polarities=batch["polarities"],
                dt=batch["dt"],
                mask=batch["mask"]
            )
            loss = criterion(logits, batch["y"])

            total_loss += loss.item() * batch["y"].size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == batch["y"]).sum().item()
            total += batch["y"].size(0)

    return total_loss / total, correct / total

if __name__ == '__main__':
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    all_paths = glob.glob(f"{Path.home()}/Datasets/NAS_GSC/dataset_aedat/*/*")
    files = [f for f in all_paths if os.path.isfile(f)]

    test_list_path = f"{Path.home()}/Datasets/NAS_GSC/dataset_aedat/testing_list.txt"
    val_list_path = f"{Path.home()}/Datasets/NAS_GSC/dataset_aedat/validation_list.txt"

    if os.path.exists(test_list_path) and os.path.exists(val_list_path):
        testing_list = np.loadtxt(test_list_path, dtype=str)
        validation_list = np.loadtxt(val_list_path, dtype=str)
        
        testing_set = set(np.atleast_1d(testing_list))
        validation_set = set(np.atleast_1d(validation_list))
        
        train_files = [f for f in files if file_key(f) not in testing_set and file_key(f) not in validation_set]
        test_files = [f for f in files if file_key(f) in testing_set]
        val_files = [f for f in files if file_key(f) in validation_set]
    else:
        random.shuffle(files)
        num_files = len(files)
        train_end = int(num_files * 0.8)
        val_end = int(num_files * 0.9)
        
        train_files = files[:train_end]
        val_files = files[train_end:val_end]
        test_files = files[val_end:]

    random.shuffle(train_files)
    random.shuffle(val_files)
    random.shuffle(test_files)

    train_files = train_files[:int(len(train_files) * DATA_FRACTION)]
    val_files = val_files[:int(len(val_files) * DATA_FRACTION)]
    test_files = test_files[:int(len(test_files) * DATA_FRACTION)]

    print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")
    
    cfg = build_config()

    train_ds = SpikingDS(train_files, cfg)
    test_ds  = SpikingDS(test_files, cfg)
    val_ds   = SpikingDS(val_files, cfg)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate_fn)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NeuromorphicAudioS4D(
        num_channels=cfg.dataset.num_channels,
        d_model=128,
        num_classes=11 if cfg.dataset.version == 'commands' else 35,
        n_layers=4,
        d_state=64,
        dropout=0.1
    ).to(device)

    criterion = torch.nn.CrossEntropyLoss()

    if OPTIMIZER_TYPE.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    elif OPTIMIZER_TYPE.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=SGD_MOMENTUM, weight_decay=WEIGHT_DECAY)
    else:
        raise ValueError(f"Unknown optimizer: {OPTIMIZER_TYPE}")

    scheduler = None
    if USE_COSINE_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    folder_path = f"results/recognition/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(folder_path, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_dl, criterion, optimizer, device)
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")

        val_loss, val_acc = evaluate(model, val_dl, criterion, device)
        print(f"Epoch {epoch+1}/{EPOCHS} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(folder_path, "best_model.pth"))
            print(f"New best model saved with Val Acc: {best_val_acc*100:.2f}%")

        if scheduler is not None:
            scheduler.step()

    print("Testing best model on test set...")
    model.load_state_dict(torch.load(os.path.join(folder_path, "best_model.pth")))
    test_loss, test_acc = evaluate(model, test_dl, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")