
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2  # allowed strictly for image reading/basic processing fileciteturn1file1L42-L48

from mydl.tensor import Tensor


def _list_class_folders(root_dir: str) -> List[str]:
    names = []
    for entry in os.listdir(root_dir):
        p = os.path.join(root_dir, entry)
        if os.path.isdir(p):
            names.append(entry)
    names.sort()
    return names


def _list_images_in_folder(folder: str) -> List[str]:
    files = []
    for entry in os.listdir(folder):
        if entry.lower().endswith(".png"):
            files.append(os.path.join(folder, entry))
    files.sort()
    return files


def _read_and_preprocess(
    path: str,
    img_size: int = 32,
    augment: bool = False,
    rng: Optional[random.Random] = None,
) -> Tensor:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")

    # resize to 32x32 as required
    if img.shape[0] != img_size or img.shape[1] != img_size:
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # optional simple augmentation (basic image processing allowed)
    if augment and rng is not None:
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)  # horizontal
        if rng.random() < 0.2:
            alpha = 0.8 + 0.4 * rng.random()
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)

    # convert BGR -> RGB using cv2 (C-optimized)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    H, W, C = img.shape
    if C != 3:
        raise RuntimeError("Expected 3-channel image")

    # CHW conversion using cv2.split (C-optimized) instead of pixel-by-pixel Python
    channels = cv2.split(img)  # list of 3 (H,W) arrays
    data: List[float] = []
    inv = 1.0 / 255.0
    for ch in channels:
        # ch is a numpy-like array from OpenCV; flatten and normalize
        flat = ch.reshape(-1)
        data.extend(float(v) * inv for v in flat)

    return Tensor(data, shape=(3, H, W), requires_grad=False)


@dataclass
class ImageFolderDataset:
    root_dir: str
    class_to_idx: Dict[str, int]
    samples: List[Tuple[str, int]]
    load_time_seconds: float
    cache_in_memory: bool = True
    cached_tensors: Optional[List[Tensor]] = None

    @staticmethod
    def build(
        root_dir: str,
        img_size: int = 32,
        augment: bool = False,
        seed: int = 42,
        num_workers: int = 4,
        cache_in_memory: bool = True,
    ) -> "ImageFolderDataset":
        """
        Reads the dataset from disk and (optionally) caches all images as Tensors.
        Also measures dataset loading time as required fileciteturn1file1L8-L9.
        """
        t0 = time.time()

        classes = _list_class_folders(root_dir)
        class_to_idx = {name: i for i, name in enumerate(classes)}

        samples: List[Tuple[str, int]] = []
        for cls in classes:
            folder = os.path.join(root_dir, cls)
            for fp in _list_images_in_folder(folder):
                samples.append((fp, class_to_idx[cls]))

        rng = random.Random(seed)
        rng.shuffle(samples)

        cached: Optional[List[Tensor]] = None
        if cache_in_memory:
            cached = [None] * len(samples)  # type: ignore
            # parallel image load (threads work well with OpenCV I/O)
            def task(i: int, fp: str, aug: bool) -> Tuple[int, Tensor]:
                return i, _read_and_preprocess(fp, img_size=img_size, augment=aug, rng=rng if aug else None)

            with ThreadPoolExecutor(max_workers=max(1, num_workers)) as ex:
                futs = []
                for i, (fp, _) in enumerate(samples):
                    futs.append(ex.submit(task, i, fp, augment))
                for fut in as_completed(futs):
                    i, tensor = fut.result()
                    cached[i] = tensor  # type: ignore

        t1 = time.time()
        return ImageFolderDataset(
            root_dir=root_dir,
            class_to_idx=class_to_idx,
            samples=samples,
            load_time_seconds=t1 - t0,
            cache_in_memory=cache_in_memory,
            cached_tensors=cached,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def get(self, idx: int, img_size: int = 32, augment: bool = False, rng: Optional[random.Random] = None) -> Tuple[Tensor, int]:
        fp, y = self.samples[idx]
        if self.cache_in_memory and self.cached_tensors is not None and not augment:
            return self.cached_tensors[idx], y
        x = _read_and_preprocess(fp, img_size=img_size, augment=augment, rng=rng)
        return x, y

    def idx_to_class(self) -> Dict[int, str]:
        return {v: k for k, v in self.class_to_idx.items()}


class DataLoader:
    def __init__(
        self,
        dataset: ImageFolderDataset,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int = 42,
        augment: bool = False,
        img_size: int = 32,
    ):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.img_size = int(img_size)
        self.rng = random.Random(self.seed)

    def __iter__(self):
        idxs = list(range(len(self.dataset)))
        if self.shuffle:
            self.rng.shuffle(idxs)

        batch_x: List[Tensor] = []
        batch_y: List[int] = []
        for idx in idxs:
            x, y = self.dataset.get(idx, img_size=self.img_size, augment=self.augment, rng=self.rng)
            batch_x.append(x)
            batch_y.append(y)
            if len(batch_x) == self.batch_size:
                yield batch_x, batch_y
                batch_x, batch_y = [], []
        if batch_x:
            yield batch_x, batch_y


def train_val_split(ds: ImageFolderDataset, val_ratio: float = 0.1, seed: int = 42) -> Tuple[ImageFolderDataset, ImageFolderDataset]:
    n = len(ds)
    n_val = int(n * val_ratio)
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    val_idxs = set(idxs[:n_val])

    train_samples = []
    val_samples = []
    train_cached = [] if ds.cached_tensors is not None else None
    val_cached = [] if ds.cached_tensors is not None else None

    for i, (fp, y) in enumerate(ds.samples):
        if i in val_idxs:
            val_samples.append((fp, y))
            if val_cached is not None:
                val_cached.append(ds.cached_tensors[i])  # type: ignore
        else:
            train_samples.append((fp, y))
            if train_cached is not None:
                train_cached.append(ds.cached_tensors[i])  # type: ignore

    train_ds = ImageFolderDataset(
        root_dir=ds.root_dir,
        class_to_idx=ds.class_to_idx,
        samples=train_samples,
        load_time_seconds=ds.load_time_seconds,
        cache_in_memory=ds.cache_in_memory,
        cached_tensors=train_cached,
    )
    val_ds = ImageFolderDataset(
        root_dir=ds.root_dir,
        class_to_idx=ds.class_to_idx,
        samples=val_samples,
        load_time_seconds=ds.load_time_seconds,
        cache_in_memory=ds.cache_in_memory,
        cached_tensors=val_cached,
    )
    return train_ds, val_ds
