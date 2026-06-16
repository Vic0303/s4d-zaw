import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(data_list):
    # Bezpiecznik na anomalie. Obejmie całe słowa, a utnie tylko glitche sprzętowe.
    MAX_EVENTS = 4000 
    
    data_list = [d for d in data_list if d is not None]
    if len(data_list) == 0:
        return {}

    channels_list = []
    polarities_list = []
    dt_list = []
    y_list = []

    for data in data_list:
        timestamps = data['timestamps'][:MAX_EVENTS]
        channels = data['channels'][:MAX_EVENTS]
        polarities = data['polarities'][:MAX_EVENTS]

        dt_micro = torch.diff(timestamps, prepend=timestamps[0:1])
        dt_sec = dt_micro.float() / 1_000_000.0

        channels_list.append(channels)
        polarities_list.append(polarities)
        dt_list.append(dt_sec.unsqueeze(-1))
        y_list.append(data['y'])

    channels_padded = pad_sequence(channels_list, batch_first=True, padding_value=0)
    polarities_padded = pad_sequence(polarities_list, batch_first=True, padding_value=0)
    dt_padded = pad_sequence(dt_list, batch_first=True, padding_value=0.0)

    lengths = torch.tensor([len(c) for c in channels_list])
    max_len = channels_padded.size(1)
    
    mask = torch.arange(max_len)[None, :] < lengths[:, None]
    mask = mask.float()

    y = torch.tensor(y_list, dtype=torch.long)

    return {
        "channels": channels_padded,
        "polarities": polarities_padded,
        "dt": dt_padded,
        "mask": mask,
        "y": y
    }