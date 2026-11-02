import numpy as np
import torch

from stages.data import TrajectoryDataset
from wan_utils.camera_trajectory import normalize_viewmats_tensor


class ShortCausalDataset(TrajectoryDataset):
    def __init__(self, config):
        if config.clip_frames != 20 or list(config.image_or_video_shape[:2]) != [config.batch_size, 20]:
            raise ValueError("short Stage2 supervises five four-latent chunks (20 latents)")
        if (config.origin_probability != 1 or config.source_sampling != "natural"
                or config.auxiliary_fraction != 0 or list(config.horizon_frames) != [20]):
            raise ValueError("short Stage2 requires origin-only windows and natural source sampling")
        super().__init__(config, minimum=config.clip_frames)
        # Both source types share one pool; the distributed shuffle is not reweighted.
        self.eligible_indices = {20: np.flatnonzero(self.sequence_lengths >= 20)}
        self.auxiliary_indices = {20: np.empty(0, dtype=np.int64)}

    def __getitem__(self, key):
        row = key[0] if isinstance(key, tuple) else key
        latent, prompt, cameras, intrinsics = self.read_trajectory(row)
        count = self.config.clip_frames
        selected = slice(0, count)
        return {
            "prompts": prompt,
            "clean_latent": torch.from_numpy(latent[selected].copy()).float(),
            "viewmats": normalize_viewmats_tensor(torch.from_numpy(cameras[selected])[None])[0],
            "Ks": torch.from_numpy(intrinsics[selected].copy()),
            "crop_start": torch.tensor(0),
        }
