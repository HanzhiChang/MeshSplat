from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torchvision.transforms as tf
from jaxtyping import Float
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler


@dataclass
class DatasetCustomCfg(DatasetCfgCommon):
    name: Literal["custom"]
    root: Path
    camera_file: str
    image_dir: str
    image_extensions: list[str]
    intrinsics_are_normalized: bool
    make_baseline_1: bool
    baseline_epsilon: float
    baseline_scale_bounds: bool
    augment: bool
    near: float
    far: float
    test_len: int


class SkipSceneError(ValueError):
    pass


class DatasetCustom(Dataset):
    cfg: DatasetCustomCfg
    stage: Stage
    view_sampler: ViewSampler

    def __init__(
        self,
        cfg: DatasetCustomCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()
        self.scene_dirs = self.collect_scene_dirs()
        if len(self.scene_dirs) == 0:
            raise FileNotFoundError(
                f"No custom scenes found for stage '{stage}' under {cfg.root}."
            )

    def collect_scene_dirs(self) -> list[Path]:
        if self.cfg.overfit_to_scene is not None:
            scene_dirs = [
                path
                for split in ("train", "val", "test")
                for path in (self.cfg.root / split).glob("*")
                if path.is_dir() and path.name == self.cfg.overfit_to_scene
            ]
            if len(scene_dirs) == 0:
                raise FileNotFoundError(
                    f"Could not find overfit scene '{self.cfg.overfit_to_scene}'."
                )
            return scene_dirs

        split = self.stage
        if split == "val" and not (self.cfg.root / split).exists():
            split = "test"

        split_root = self.cfg.root / split
        if not split_root.exists():
            raise FileNotFoundError(f"Custom dataset split does not exist: {split_root}")
        return sorted([path for path in split_root.iterdir() if path.is_dir()])

    def __len__(self) -> int:
        length = len(self.scene_dirs)
        if self.stage == "test" and self.cfg.test_len > 0:
            length = min(length, self.cfg.test_len)
        return length

    def __getitem__(self, index: int):
        for offset in range(len(self.scene_dirs)):
            scene_dir = self.scene_dirs[(index + offset) % len(self.scene_dirs)]
            try:
                return self.load_example(scene_dir)
            except SkipSceneError:
                continue
        raise ValueError("No custom scene has enough valid views for this sampler.")

    def load_example(self, scene_dir: Path):
        extrinsics, intrinsics, images = self.load_scene(scene_dir)
        try:
            context_indices, target_indices = self.view_sampler.sample(
                scene_dir.name,
                extrinsics,
                intrinsics,
            )
        except ValueError as error:
            raise SkipSceneError(str(error)) from error

        context_extrinsics = extrinsics[context_indices]
        scale = torch.tensor(1.0, dtype=torch.float32)
        if context_extrinsics.shape[0] == 2 and self.cfg.make_baseline_1:
            a, b = context_extrinsics[:, :3, 3]
            scale = (a - b).norm()
            if scale < self.cfg.baseline_epsilon:
                raise SkipSceneError(
                    f"Skipped {scene_dir.name} because of insufficient baseline "
                    f"{scale:.6f}."
                )
            extrinsics = extrinsics.clone()
            extrinsics[:, :3, 3] /= scale

        nf_scale = scale if self.cfg.baseline_scale_bounds else 1.0
        context_images = images[context_indices]
        target_images = images[target_indices]
        example = {
            "context": {
                "extrinsics": extrinsics[context_indices],
                "intrinsics": intrinsics[context_indices],
                "image": context_images,
                "near": self.get_bound("near", len(context_indices)) / nf_scale,
                "far": self.get_bound("far", len(context_indices)) / nf_scale,
                "index": context_indices,
                "mask": torch.ones_like(context_images[:, :1]),
                "depth": torch.ones_like(context_images[:, :1]),
            },
            "target": {
                "extrinsics": extrinsics[target_indices],
                "intrinsics": intrinsics[target_indices],
                "image": target_images,
                "near": self.get_bound("near", len(target_indices)) / nf_scale,
                "far": self.get_bound("far", len(target_indices)) / nf_scale,
                "index": target_indices,
                "mask": torch.ones_like(target_images[:, :1]),
                "depth": torch.ones_like(target_images[:, :1]),
            },
            "scene": scene_dir.name,
        }
        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example)
        return apply_crop_shim(example, tuple(self.cfg.image_shape))

    def load_scene(
        self,
        scene_dir: Path,
    ) -> tuple[
        Float[Tensor, "view 4 4"],
        Float[Tensor, "view 3 3"],
        Float[Tensor, "view 3 height width"],
    ]:
        metadata_path = scene_dir / self.cfg.camera_file
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing camera file: {metadata_path}")

        metadata = np.load(metadata_path, allow_pickle=True)
        extrinsics = torch.tensor(metadata["extrinsics"], dtype=torch.float32)
        intrinsics = torch.tensor(metadata["intrinsics"], dtype=torch.float32)
        image_paths = self.get_image_paths(scene_dir, metadata)
        if (
            len(image_paths) != extrinsics.shape[0]
            or len(image_paths) != intrinsics.shape[0]
        ):
            raise ValueError(
                f"{scene_dir.name}: image, extrinsics, and intrinsics counts differ."
            )

        images, image_sizes = self.load_images(image_paths)
        if not self.cfg.intrinsics_are_normalized:
            intrinsics = self.normalize_intrinsics(intrinsics, image_sizes)
        return extrinsics, intrinsics, images

    def get_image_paths(self, scene_dir: Path, metadata) -> list[Path]:
        image_root = scene_dir / self.cfg.image_dir
        if "image_names" in metadata:
            image_names = [str(name) for name in metadata["image_names"].tolist()]
            return [
                path if (path := Path(name)).is_absolute() else image_root / path
                for name in image_names
            ]

        extensions = {suffix.lower() for suffix in self.cfg.image_extensions}
        return sorted(
            [
                path
                for path in image_root.iterdir()
                if path.is_file() and path.suffix.lower() in extensions
            ]
        )

    def load_images(
        self,
        image_paths: list[Path],
    ) -> tuple[Float[Tensor, "view 3 height width"], list[tuple[int, int]]]:
        images = []
        image_sizes = []
        for image_path in image_paths:
            if not image_path.exists():
                raise FileNotFoundError(f"Missing image: {image_path}")
            image = Image.open(image_path).convert("RGB")
            image_sizes.append(image.size)
            images.append(self.to_tensor(image))
        if len(set(image_sizes)) != 1:
            raise ValueError("All images in one custom scene must have the same size.")
        return torch.stack(images), image_sizes

    def normalize_intrinsics(
        self,
        intrinsics: Float[Tensor, "view 3 3"],
        image_sizes: list[tuple[int, int]],
    ) -> Float[Tensor, "view 3 3"]:
        intrinsics = intrinsics.clone()
        for index, (width, height) in enumerate(image_sizes):
            intrinsics[index, 0] /= width
            intrinsics[index, 1] /= height
        return intrinsics

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, "view"]:
        value = torch.tensor(getattr(self.cfg, bound), dtype=torch.float32)
        return value.repeat(num_views)
