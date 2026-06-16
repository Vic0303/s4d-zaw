import os
import numpy as np
import torch
from torch.utils.data import Dataset
from dataset.utils.nas_loader import nas_loader

WORDS_COMM = [
    "yes", "no", "up", "down", "left",
    "right", "on", "off", "stop", "go", "unknown"
]

WORDS_ALL = [
    "backward", "bed", "bird", "cat", "dog",
    "down", "eight", "five", "follow", "forward",
    "four", "go", "happy", "house", "learn",
    "left", "marvin", "nine", "no", "off",
    "on", "one",  "right", "seven", "sheila",
    "six", "stop", "three",  "tree", "two",
    "up", "visual", "wow", "yes", "zero"
]

WORD_COMM_TO_CLASS = {w: i for i, w in enumerate(WORDS_COMM)}
WORD_ALL_TO_CLASS = {w: i for i, w in enumerate(WORDS_ALL)}

class SpikingDS(Dataset):
    def __init__(self, files, cfg, train: bool = False):
        self.files = files
        self.cfg = cfg
        self.train = train

    def __len__(self) -> int:
        return len(self.files)
    
    def apply_lif_filter(self, timestamps, channels, polarities):
        if not getattr(self.cfg.dataset, 'use_filtration', False):
            return timestamps, channels, polarities

        ts = timestamps.numpy()
        ch = channels.numpy()
        pol = polarities.numpy()
        
        lif_indices = ch * 2 + pol
        
        num_events = len(ts)
        keep_mask = np.zeros(num_events, dtype=bool)
        
        num_states = int(lif_indices.max() + 1) if num_events > 0 else 0
        last_times = np.zeros(num_states, dtype=np.float32)
        potentials = np.zeros(num_states, dtype=np.float32)
        
        thresholds = np.array(self.cfg.dataset.thresholds)
        div_factor = self.cfg.dataset.div_factor
        weight = self.cfg.dataset.weight
        shift_val = 1 << div_factor
        
        for i in range(num_events):
            t = ts[i]
            idx = lif_indices[i]
            
            th = thresholds[idx] if idx < len(thresholds) else thresholds[-1]
            
            delta_t = t - last_times[idx]
            decay = np.floor(delta_t / shift_val)
            
            pot = max(0.0, potentials[idx] - decay) + weight
            last_times[idx] = t
            
            if pot >= th:
                keep_mask[i] = True
                potentials[idx] = 0.0
            else:
                potentials[idx] = pot
                
        return timestamps[keep_mask], channels[keep_mask], polarities[keep_mask]

    def __getitem__(self, index):
        data_file = self.files[index]
        y = self.filename_to_class(data_file)

        addr, ts = nas_loader(data_file, self.cfg.nas)

        pos = torch.from_numpy(np.column_stack((ts, addr))).float()
        pos[:, 0] = torch.round(pos[:, 0])
        pos = pos[pos[:, 0] < 2 * self.cfg.dataset.time_window]

        if self.cfg.dataset.cochlea == 'left':
            pos = pos[pos[:, 1] < self.cfg.dataset.num_channels * 2]
        elif self.cfg.dataset.cochlea == 'right':
            pos = pos[pos[:, 1] >= self.cfg.dataset.num_channels * 2]

        if len(pos) < 2:
            return self.__getitem__((index + 1) % len(self))

        timestamps = pos[:, 0]
        addrs = pos[:, 1].long()

        coch = (addrs >= self.cfg.dataset.num_channels * 2).long()  
        local = addrs % (self.cfg.dataset.num_channels * 2)                          
        
        polarities = torch.where(local % 2 == 0, 0, 1).long()
        channels = (local // 2).long()

        if self.cfg.dataset.stereo and self.cfg.dataset.cochlea == "both":
            channels = channels + coch * self.cfg.dataset.num_channels
        
        timestamps, channels, polarities = self.apply_lif_filter(timestamps, channels, polarities)

        if len(timestamps) < 2:
            return self.__getitem__((index + 1) % len(self))

        # Wersja odchudzona - przekazujemy tylko to, czego realnie potrzebuje klasyfikator
        return {
            'timestamps': timestamps,
            'channels': channels,
            'polarities': polarities,
            'y': y,
            'file': data_file
        }

    def filename_to_class(self, fname):
        from pathlib import Path
        word = Path(fname).parent.name
        
        if self.cfg.dataset.version == 'commands':
            if word not in WORD_COMM_TO_CLASS:
                word = 'unknown'
            return WORD_COMM_TO_CLASS.get(word)
        else:
            return WORD_ALL_TO_CLASS.get(word)