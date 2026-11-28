from pathlib import Path
import random
import numpy as np
import torch
import warnings
import yaml

def resolve_device(requested):
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; using CPU.")
        return torch.device("cpu")
    return device


def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)

def load_points(path):
    loaded = np.load(Path(path), allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded as data:
            return data["points"].astype(np.float32)
    return np.asarray(loaded, dtype=np.float32)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
