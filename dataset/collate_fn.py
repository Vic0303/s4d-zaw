import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(data_list):
    MAX_EVENTS = 1500
    
    data_list = [d for d in data_list if d is not None]
    if len(data_list) == 0:
        return {}

    channels_list = []
    polarities_list = []
    dt_list = []

    for data in data_list:
        timestamps = data['timestamps'][:MAX_EVENTS]
        channels = data['channels'][:MAX_EVENTS]
        polarities = data['polarities'][:MAX_EVENTS]

        dt_micro = torch.diff(timestamps, prepend=timestamps[0:1])
        dt_sec = dt_micro.float() / 1_000_000.0

        channels_list.append(channels)
        polarities_list.append(polarities)
        dt_list.append(dt_sec.unsqueeze(-1))

    channels_padded = pad_sequence(channels_list, batch_first=True, padding_value=0)
    polarities_padded = pad_sequence(polarities_list, batch_first=True, padding_value=0)
    dt_padded = pad_sequence(dt_list, batch_first=True, padding_value=0.0)

    lengths = torch.tensor([len(c) for c in channels_list])
    max_len = channels_padded.size(1)
    
    mask = torch.arange(max_len)[None, :] < lengths[:, None]
    mask = mask.float()

    y = torch.tensor([data['y'] for data in data_list], dtype=torch.long)

    cls_list = [d["cls_vec"] for d in data_list]
    conf_list = [d["conf_vec"] for d in data_list]

    cls_all = torch.cat(cls_list)
    cls_mode = torch.mode(cls_all).values

    conf_vec = pad_sequence(conf_list, batch_first=True, padding_value=0.0)
    cls_vec = pad_sequence(cls_list, batch_first=True, padding_value=int(cls_mode))

    return {
        "channels": channels_padded,
        "polarities": polarities_padded,
        "dt": dt_padded,
        "mask": mask,
        "y": y,
        "cls_vec": cls_vec,
        "conf_vec": conf_vec
    }