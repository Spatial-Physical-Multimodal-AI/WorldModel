"""Read-only access to the existing trajectory LMDB and honest timed/auxiliary pools."""

import numpy as np

from wan_utils.dataset import CameraMemoryLMDBDataset, build_viewmats_and_Ks


class TrajectoryDataset(CameraMemoryLMDBDataset):
    def __init__(self, config, minimum):
        # Only reuse the schema reader; stage subclasses define their own sampling.
        super().__init__(
            config.data_path, memory_frames=4, temporal_context_size=4, pred_latent_size=4,
            memory_strategy="recent", validate_on_init=not config.data_prevalidated)
        self.config = config
        shapes = self._spatial_shapes if self._sharded else [self.spatial_shape]
        if not shapes or any(tuple(shape) != tuple(config.image_or_video_shape[-3:]) for shape in shapes):
            raise ValueError("LMDB spatial dimensions disagree with the stage configuration")
        if any(timing is None or not np.isclose(timing["target_fps"], config.video_fps)
               for timing in self.temporal_metadata):
            raise ValueError("existing LMDB requires valid matching temporal metadata")
        timed = np.asarray([x["sampling"] == "fixed_fps" for x in self.temporal_metadata])
        self.eligible_indices, self.auxiliary_indices = {}, {}
        for horizon in config.horizon_frames:
            primary = (self.sequence_lengths >= max(minimum, horizon)) & timed
            self.eligible_indices[horizon] = np.flatnonzero(primary)
            self.auxiliary_indices[horizon] = np.flatnonzero((self.sequence_lengths >= minimum) & ~primary)
            if not primary.any():
                raise ValueError(f"no real timed-video sources for horizon {horizon}")

    def read_trajectory(self, row):
        latent, prompt, intrinsic, poses = self._read_sample(row)
        if not np.isfinite(latent).all():
            raise ValueError(f"non-finite source latent in row {row}")
        cameras, intrinsics = build_viewmats_and_Ks(intrinsic, poses, normalize=False)
        return latent, prompt, cameras, intrinsics
