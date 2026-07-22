import torch
from torch.utils.data import Dataset
import numpy as np

class GenericDataset(Dataset):
    def __init__(self, data: np.ndarray, labels: np.ndarray = None, names: np.ndarray = None):
        self.data = data
        self.labels = labels
        self.names = names

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.data[idx], dtype=torch.float32)
        if self.labels is None:
            return x
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.names is None:
            return x, y
        return x, y, self.names[idx]