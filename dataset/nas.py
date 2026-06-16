import os
import numpy as np
import torch
from torch.utils.data import Dataset
from dataset.utils.detective_active_range import detect_active_range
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

        norm_time = timestamps / self.cfg.dataset.time_window
        bins = np.arange(0, norm_time.max().item() + self.cfg.dataset.bin_width, self.cfg.dataset.bin_width)
        hist, bin_edges = np.histogram(norm_time.numpy(), bins=bins)
        start_time, end_time, hist_smoothed = detect_active_range(hist.astype(np.float32), bin_edges, self.cfg)

        pos_fake = torch.stack([norm_time, torch.zeros_like(norm_time)], dim=1)
        cls_vec, conf_vec = self.generate_kws_vectors(pos_fake, end_time, y)

        return {
            'timestamps': timestamps,
            'channels': channels,
            'polarities': polarities,
            'y': y,
            'cls_vec': cls_vec,
            'conf_vec': conf_vec,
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
        
    def generate_kws_vectors(self, pos, end_time, cls):
        T = int(round(pos[:, 0].max().item() / self.cfg.dataset.bin_width)) + 1
        cls_vec = torch.ones(T, dtype=torch.float32) * (35 if self.cfg.dataset.version == 'all' else 10)  
        conf_vec = torch.zeros(T, dtype=torch.float32)

        if end_time is not None:
            bin_idx = int(end_time // self.cfg.dataset.bin_width)
            if 0 <= bin_idx < T:
                conf_vec[bin_idx] = 1.0
                cls_vec[bin_idx] = cls
                if bin_idx + 1 < T:
                    conf_vec[bin_idx+1] = 0.5
                    cls_vec[bin_idx+1] = cls
                if bin_idx - 1 >= 0:
                    conf_vec[bin_idx-1] = 0.5
                    cls_vec[bin_idx-1] = cls

        return cls_vec, conf_vec

if __name__ == '__main__':
    import glob
    import matplotlib.pyplot as plt
    from pathlib import Path
    import sys
    
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from configs.build_config import build_config

    
    try:
        cfg = build_config()
    except Exception as e:
        print(f"Błąd wczytywania konfiguracji: {e}")
        sys.exit(1)

    dataset_path = f"{Path.home()}/Datasets/NAS_GSC/dataset_aedat/*/*"
    all_paths = glob.glob(dataset_path)
    files = [f for f in all_paths if os.path.isfile(f)][:3]
    
    if len(files) == 0:
        print(f"UWAGA: Nie znalazłem żadnych plików w {dataset_path}!")
        sys.exit(1)

    ds = SpikingDS(files, cfg)
    print(f"Stworzono dataset z {len(ds)} plikami.\n")

    for i in range(len(ds)):
        data = ds[i]
        if data is None:
            continue
            
        print(f"Plik: {data['file']}")
        print(f"klasa: {data['y']}")
        print(f"Timestamps: {data['timestamps'].shape} | Max czas: {data['timestamps'].max():.0f} us")
        print(f"Channels: {data['channels'].shape} | Zakres: {data['channels'].min()} do {data['channels'].max()}")
        print(f"Polarities: {data['polarities'].shape} | Unikalne wartości: {torch.unique(data['polarities']).tolist()}")
        print("-" * 40)
        
        plt.figure(figsize=(10, 4))
        plt.scatter(data['timestamps'].numpy(), data['channels'].numpy(), 
                    c=data['polarities'].numpy(), cmap='coolwarm', s=1, alpha=0.8)
        plt.title(f"Wizualizacja neuromorficzna S4D - Klasa: {data['y']}")
        plt.xlabel("Czas (mikrosekundy)")
        plt.ylabel("Kanał częstotliwości")
        plt.show()
        
        break