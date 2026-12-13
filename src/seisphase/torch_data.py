"""Dataset PyTorch: pembungkus tipis di atas examples.make_example."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import AugConfig, TrainConfig
from .examples import NoisePool, make_example

NO_AUG = dict(p_shift_pad=0.0, p_add_noise=0.0, p_channel_drop=0.0, p_gap=0.0, p_flip=0.0)


class PhaseDataset(Dataset):
    """train=True  : jendela acak + augmentasi (berubah tiap epoch)
    train=False : jendela deterministik per trace (sama setiap evaluasi), tanpa augmentasi
    """

    def __init__(self, waves, meta, indices, cfg: TrainConfig, train: bool,
                 noise_pool: NoisePool | None = None, base_seed: int = 0):
        self.waves = waves
        self.p = meta["p_arrival_sample"].to_numpy(dtype=float)
        self.s = meta["s_arrival_sample"].to_numpy(dtype=float)
        self.indices = np.asarray(indices)
        self.cfg = cfg
        self.train = train
        self.noise_pool = noise_pool
        self.base_seed = base_seed
        self.epoch = 0
        if train and not cfg.augment:
            self.aug = AugConfig(**{**cfg.aug.__dict__, **NO_AUG})
        else:
            self.aug = cfg.aug

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        if self.train:
            rng = np.random.default_rng([torch.initial_seed() % (2**32), k, self.epoch])
        else:
            rng = np.random.default_rng([self.base_seed, i])
        x, y, pw, sw = make_example(
            self.waves[i], self.p[i], self.s[i], rng, window=self.cfg.window, sigma=self.cfg.sigma,
            train=self.train, aug=self.aug,
            noise_pool=self.noise_pool if (self.train and self.cfg.augment) else None,
            norm=self.cfg.norm)
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor([pw, sw], dtype=torch.float32)
