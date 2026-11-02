from wan_utils.lmdb_ import get_array_shape_from_lmdb, retrieve_row_from_lmdb
from torch.utils.data import Dataset
import numpy as np
import torch
import lmdb
import json
import random
from pathlib import Path
from PIL import Image
import os
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation

from wan_utils.memory import select_memory_window, make_points_local
from wan_utils.complementary_memory import select_complementary_window, select_complementary_windows
from wan_utils.camera_trajectory import normalize_viewmats
from wan_utils.stage2_data import data_requirements, validate_temporal_metadata


class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch


class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }





class LatentLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents, dtype=torch.float32)[-1]
        }


class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        for fname in sorted(os.listdir(data_path)):
            path = os.path.join(data_path, fname)
            env = lmdb.open(path,
                            readonly=True,
                            lock=False,
                            readahead=False,
                            meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

            # print("shard_id ", shard_id, " local_i ", local_i)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "latents", np.float16, local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "prompts", str, local_idx
        )

        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }



class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }



class CameraODERegressionLMDBDataset(ODERegressionLMDBDataset):
    """ODERegressionLMDBDataset extended with per-frame camera data for PRoPE.

    LMDB keys:
      - ``latents``:  float16 (N, S, F, C, H, W) — ODE trajectory
      - ``prompts``:  string
      - ``viewmats``: float32 (N, F, 4, 4) — w2c view matrices
      - ``Ks``:       float32 (N, F, 3, 3) — intrinsic matrices
    """

    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        super().__init__(data_path, max_pair)
        self.viewmats_shape = get_array_shape_from_lmdb(self.env, 'viewmats')
        self.Ks_shape = get_array_shape_from_lmdb(self.env, 'Ks')

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: String
            - ode_latent: (S, F, C, H, W) float32 — ODE trajectory from noise to clean
            - viewmats: (F, 4, 4) float32 — w2c view matrices
            - Ks: (F, 3, 3) float32 — intrinsic matrices
        """
        latents = retrieve_row_from_lmdb(
            self.env, "latents", np.float16, idx, shape=self.latents_shape[1:]
        )
        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(self.env, "prompts", str, idx)

        viewmats = retrieve_row_from_lmdb(
            self.env, "viewmats", np.float32, idx, shape=self.viewmats_shape[1:]
        )
        Ks = retrieve_row_from_lmdb(
            self.env, "Ks", np.float32, idx, shape=self.Ks_shape[1:]
        )

        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32),
            "viewmats": torch.tensor(viewmats, dtype=torch.float32),
            "Ks": torch.tensor(Ks, dtype=torch.float32),
        }


class CameraLatentLMDBDataset(LatentLMDBDataset):
    """LatentLMDBDataset extended with per-frame camera data for PRoPE.

    Expects the LMDB to contain raw camera parameters:
      - ``intrinsics``: float32 array of shape ``(N, 4)`` — [fx, fy, cx, cy] normalized
      - ``poses``:      float32 array of shape ``(N, F, 7)`` — [tx,ty,tz, qx,qy,qz,qw] w2c

    viewmats (F, 4, 4) and Ks (F, 3, 3) are built on-the-fly via
    ``build_viewmats_and_Ks()``, which normalizes poses to the first frame.

    ``data_path`` can be either:
      - a single LMDB directory (has ``data.mdb`` inside), or
      - a parent directory containing multiple LMDB subdirectories (sharding).
    """

    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        # Detect sharding: if data_path contains data.mdb, it's a single LMDB;
        # otherwise treat each subdirectory as a shard.
        if os.path.isfile(os.path.join(data_path, "data.mdb")):
            self._sharded = False
            super().__init__(data_path, max_pair)
            self.intrinsics_shape = get_array_shape_from_lmdb(
                self.env, 'intrinsics')
            self.poses_shape = get_array_shape_from_lmdb(self.env, 'poses')
        else:
            self._sharded = True
            self.envs = []
            self.index = []  # list of (shard_id, local_idx)
            self._latents_shapes = []
            self._intrinsics_shapes = []
            self._poses_shapes = []
            for fname in sorted(os.listdir(data_path)):
                sub = os.path.join(data_path, fname)
                if not os.path.isdir(sub):
                    continue
                if not os.path.isfile(os.path.join(sub, "data.mdb")):
                    continue
                env = lmdb.open(sub, readonly=True, lock=False,
                                readahead=False, meminit=False)
                sid = len(self.envs)
                self.envs.append(env)
                ls = get_array_shape_from_lmdb(env, 'latents')
                self._latents_shapes.append(ls)
                self._intrinsics_shapes.append(
                    get_array_shape_from_lmdb(env, 'intrinsics'))
                self._poses_shapes.append(
                    get_array_shape_from_lmdb(env, 'poses'))
                for j in range(ls[0]):
                    self.index.append((sid, j))
            self.max_pair = max_pair

    def __len__(self):
        if self._sharded:
            return min(len(self.index), self.max_pair)
        return super().__len__()

    def __getitem__(self, idx):
        if self._sharded:
            sid, local_idx = self.index[idx]
            env = self.envs[sid]
            ls = self._latents_shapes[sid]
            latents = retrieve_row_from_lmdb(
                env, "latents", np.float16, local_idx, shape=ls[1:])
            if len(latents.shape) == 4:
                latents = latents[None, ...]
            prompts = retrieve_row_from_lmdb(env, "prompts", str, local_idx)
            intrinsics = retrieve_row_from_lmdb(
                env, "intrinsics", np.float32, local_idx,
                shape=self._intrinsics_shapes[sid][1:])
            poses = retrieve_row_from_lmdb(
                env, "poses", np.float32, local_idx,
                shape=self._poses_shapes[sid][1:])
        else:
            # Single LMDB path — original behavior
            latents = retrieve_row_from_lmdb(
                self.env, "latents", np.float16, idx,
                shape=self.latents_shape[1:])
            if len(latents.shape) == 4:
                latents = latents[None, ...]
            prompts = retrieve_row_from_lmdb(self.env, "prompts", str, idx)
            intrinsics = retrieve_row_from_lmdb(
                self.env, "intrinsics", np.float32, idx,
                shape=self.intrinsics_shape[1:])
            poses = retrieve_row_from_lmdb(
                self.env, "poses", np.float32, idx,
                shape=self.poses_shape[1:])

        viewmats, Ks = build_viewmats_and_Ks(intrinsics, poses)
        return {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents, dtype=torch.float32)[-1],
            "viewmats": torch.tensor(viewmats, dtype=torch.float32),
            "Ks": torch.tensor(Ks, dtype=torch.float32),
        }


def build_viewmats_and_Ks(intrinsics, poses, *, normalize=True):
    """Build 4x4 w2c view matrices and 3x3 intrinsics from raw poses.

    Called at dataset load time (in ``CameraLatentLMDBDataset.__getitem__``).

    Args:
        intrinsics: (4,) ndarray [fx, fy, cx, cy] (normalized)
        poses:      (T, 7) ndarray [tx, ty, tz, qx, qy, qz, qw] w2c OpenCV

    Returns:
        viewmats: (T, 4, 4) float32 — w2c SE3, normalized to first frame
        Ks:       (T, 3, 3) float32 — intrinsics
    """
    T = len(poses)
    fx, fy, cx, cy = intrinsics

    viewmats = np.zeros((T, 4, 4), dtype=np.float32)
    for i in range(T):
        tx, ty, tz, qx, qy, qz, qw = poses[i]
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        viewmats[i, :3, :3] = R
        viewmats[i, :3, 3] = [tx, ty, tz]
        viewmats[i, 3, 3] = 1.0

    if normalize:
        viewmats = normalize_viewmats(viewmats)

    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)
    Ks = np.tile(K, (T, 1, 1))

    return viewmats, Ks


class CameraMemoryLMDBDataset(Dataset):
    """Stage 2 trajectories with strictly historical, fixed-budget memory windows.

    Unlike ``CameraLatentLMDBDataset`` (which returns fixed short clips), this dataset
    stores variable-length continuous trajectory windows (Sekai up to 124 latent
    frames by default, shorter DL3DV scenes) and selects context at load time:

      1. pick a random ``current_frame_idx`` (multiple of ``pred_latent_size``);
      2. replay an online complementary bank over the historical prefix;
      3. return a **fixed-size** window ``[memory_frames + pred_latent_size]`` so the
         batch stacks regardless of the underlying sequence length.

    LMDB schema (built by ``scripts/data_preprocessing/build_long_lmdb.py``):

        latents    -- per-row (F_i, 16, 60, 104) float16   (F_i varies per sample)
        prompts    -- per-row str
        intrinsics -- per-row (4,) float32                  [fx, fy, cx, cy] normalized
        poses      -- per-row (F_i, 7) float32              [tx,ty,tz, qx,qy,qz,qw] w2c
        lengths    -- per-row (1,) int32                    = [F_i]

    Metadata keys store only the *fixed* dims: ``latents_shape`` = ``(N, C, H, W)``,
    ``poses_shape`` = ``(N, 7)``, ``lengths_shape`` = ``(N, 1)``.  The per-frame length
    ``F_i`` is read back from the ``lengths`` row so each sample reshapes correctly.

    The returned ``memory_mask`` (bool, shape ``[W]``) is ``True`` for memory/context
    frames and ``False`` for the current chunk (the last ``pred_latent_size`` frames).
    The trainer uses it for (a) forcing memory frames to a different noise level and
    (b) masking the loss to the current chunk only.

    ``data_path`` may be a single LMDB (contains ``data.mdb``) or a sharded parent
    directory of LMDB subdirectories (same convention as ``CameraLatentLMDBDataset``).
    ``validate_on_init=False`` trusts previously validated records and loads only
    shapes, lengths and timing for sampling, without reading record payloads.
    """

    def __init__(self, data_path: str, max_pair: int = int(1e8),
                 memory_frames: int = 20, temporal_context_size: int = 8,
                 pred_latent_size: int = 4, fov_h_deg: float = 60.0,
                 fov_v_deg: float = 35.0, n_fov_points: int = 20000,
                 fov_radius: float = 8.0, memory_seed: int = 0,
                 select_prob: float = 0.8, memory_strategy: str = "complementary",
                 bank_capacity: int = 16, memory_ridge: float = 0.05,
                 include_replay: bool = False, replay_chunks: int = 1,
                 include_bootstrap: bool = False, horizon_tail_probability: float = 0.0,
                 validate_on_init: bool = True, prediction_chunks: int = 1):
        if type(validate_on_init) is not bool:
            raise ValueError("validate_on_init must be a boolean")
        self.memory_frames = memory_frames
        self.temporal_context_size = temporal_context_size
        self.pred_latent_size = pred_latent_size
        if type(prediction_chunks) is not int or prediction_chunks < 1:
            raise ValueError("prediction_chunks must be a positive integer")
        self.prediction_chunks = prediction_chunks
        self.window_frames = memory_frames + pred_latent_size * prediction_chunks
        self.fov_h_deg = fov_h_deg
        self.fov_v_deg = fov_v_deg
        self.select_prob = select_prob
        if memory_strategy not in ("complementary", "fov", "recent"):
            raise ValueError(f"Unknown memory strategy: {memory_strategy}")
        self.memory_strategy = memory_strategy
        self.bank_capacity = bank_capacity
        self.memory_ridge = memory_ridge
        self.include_replay = include_replay
        if replay_chunks < 1:
            raise ValueError("replay_chunks must be positive")
        self.replay_chunks = replay_chunks
        self.include_bootstrap = include_bootstrap
        if not 0 <= horizon_tail_probability <= 1:
            raise ValueError("horizon_tail_probability must lie in [0,1]")
        self.horizon_tail_probability = horizon_tail_probability
        # Precompute the Monte-Carlo point cloud once (shared across samples/workers).
        self.points_local = (make_points_local(n_fov_points, fov_radius, memory_seed)
                             if memory_strategy == "fov" else None)

        if os.path.isfile(os.path.join(data_path, "data.mdb")):
            self._sharded = False
            self.env = lmdb.open(data_path, readonly=True, lock=False,
                                 readahead=True, meminit=False)
            with self.env.begin() as txn:
                has_lengths = txn.get(b"lengths_shape") is not None
            if not has_lengths:
                self.env.close()
                raise ValueError("Stage 2 requires a trajectory LMDB with lengths, not Stage 1 clips")
            self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
            self.prompts_shape = get_array_shape_from_lmdb(self.env, 'prompts')
            self.intrinsics_shape = get_array_shape_from_lmdb(self.env, 'intrinsics')
            self.poses_shape = get_array_shape_from_lmdb(self.env, 'poses')
            self.lengths_shape = get_array_shape_from_lmdb(self.env, 'lengths')
            self.spatial_shape = self.latents_shape[1:]  # (C, H, W)
            self.n_samples = self.lengths_shape[0]
        else:
            self._sharded = True
            self.envs = []
            self.index = []  # list of (shard_id, local_idx)
            self._spatial_shapes = []
            self._lengths_shapes = []
            self._intrinsics_shapes = []
            self._poses_shapes = []
            for fname in sorted(os.listdir(data_path)):
                sub = os.path.join(data_path, fname)
                if not os.path.isdir(sub):
                    continue
                if not os.path.isfile(os.path.join(sub, "data.mdb")):
                    continue
                env = lmdb.open(sub, readonly=True, lock=False,
                                readahead=True, meminit=False)
                with env.begin() as txn:
                    has_lengths = txn.get(b"lengths_shape") is not None
                if not has_lengths:
                    env.close()
                    raise ValueError(f"Stage 2 shard has no trajectory lengths: {sub}")
                sid = len(self.envs)
                self.envs.append(env)
                ls = get_array_shape_from_lmdb(env, 'latents')
                lns = get_array_shape_from_lmdb(env, 'lengths')
                self._spatial_shapes.append(ls[1:])      # (C, H, W)
                self._lengths_shapes.append(lns[1:])     # (1,)
                self._intrinsics_shapes.append(
                    get_array_shape_from_lmdb(env, 'intrinsics')[1:])
                self._poses_shapes.append(
                    get_array_shape_from_lmdb(env, 'poses')[1:])
                for j in range(lns[0]):
                    self.index.append((sid, j))
            self.n_samples = len(self.index)

        self.max_pair = max_pair
        self.sequence_lengths = []
        self.temporal_metadata = []
        try:
            self._scan_metadata(validate_records=validate_on_init)
        except (ValueError, UnicodeError, lmdb.Error):
            self.close()
            raise
        self.sequence_lengths = np.asarray(self.sequence_lengths, dtype=np.int64)

    def __getstate__(self):
        state = self.__dict__.copy()
        environments = state.pop("envs") if self._sharded else [state.pop("env")]
        state["_worker_lmdb_paths"] = [env.path() for env in environments]
        return state

    def __setstate__(self, state):
        state = state.copy()
        paths = state.pop("_worker_lmdb_paths")
        self.__dict__.update(state)
        environments = []
        try:
            for path in paths:
                environments.append(lmdb.open(path, readonly=True, lock=False,
                                               readahead=True, meminit=False))
        except (OSError, lmdb.Error):
            for environment in environments:
                environment.close()
            raise
        if self._sharded:
            self.envs = environments
        else:
            self.env = environments[0]

    def _scan_metadata(self, validate_records=True):
        environments = self.envs if self._sharded else [self.env]
        for env in environments:
            shapes = {name: get_array_shape_from_lmdb(env, name)
                      for name in ("latents", "prompts", "intrinsics", "poses", "lengths")}
            count = shapes["lengths"][0]
            if (len(shapes["latents"]) != 4 or shapes["latents"][1] != 16
                    or shapes["prompts"] != (count,) or shapes["intrinsics"] != (count, 4)
                    or shapes["poses"] != (count, 7) or shapes["lengths"] != (count, 1)
                    or shapes["latents"][0] != count):
                raise ValueError(f"invalid Stage 2 LMDB shapes in {env.path()}: {shapes}")
        for index in range(len(self)):
            if self._sharded:
                shard, local = self.index[index]
                env, spatial = self.envs[shard], self._spatial_shapes[shard]
            else:
                env, local, spatial = self.env, index, self.spatial_shape
            # Buffers avoid Python copies, but py-lmdb may still prefault every value page.
            with env.begin(buffers=True) as txn:
                raw_length = txn.get(f"lengths_{local}_data".encode())
                if raw_length is None or len(raw_length) != 4:
                    raise ValueError(f"{env.path()}/sample {local}: missing or invalid int32 length")
                length = int(np.frombuffer(raw_length, dtype=np.int32)[0])
                if length < self.window_frames:
                    raise ValueError(f"trajectory {index} is shorter than the memory window")
                if validate_records:
                    for name, size in (("latents", length * int(np.prod(spatial)) * 2),
                                       ("poses", length * 7 * 4), ("intrinsics", 4 * 4)):
                        value = txn.get(f"{name}_{local}_data".encode())
                        if value is None or len(value) != size:
                            raise ValueError(f"{env.path()}/sample {local}: missing or wrong-sized {name}")
                        if name != "latents":
                            array = np.frombuffer(value, np.float32)
                            if not np.isfinite(array).all():
                                raise ValueError(f"{env.path()}/sample {local}: non-finite {name}")
                            if name == "intrinsics" and np.any(array[:2] <= 0):
                                raise ValueError(f"{env.path()}/sample {local}: non-positive focal length")
                            if name == "poses" and not np.allclose(
                                    np.linalg.norm(array.reshape(length, 7)[:, 3:], axis=1), 1, atol=1e-3):
                                raise ValueError(f"{env.path()}/sample {local}: invalid camera quaternion")
                    prompt = txn.get(f"prompts_{local}_data".encode())
                    if prompt is None:
                        raise ValueError(f"{env.path()}/sample {local}: missing prompt")
                    bytes(prompt).decode("utf-8")
                raw_timing = txn.get(f"temporal_{local}_data".encode())
                self.sequence_lengths.append(length)
                self.temporal_metadata.append(
                    None if raw_timing is None else validate_temporal_metadata(bytes(raw_timing), length))

    def __len__(self):
        return min(self.n_samples, self.max_pair)

    def close(self):
        for env in self.envs if self._sharded else [self.env]:
            env.close()

    def validate_records(self):
        for index in range(len(self)):
            latents, _, intrinsics, poses = self._read_sample(index)
            if not np.isfinite(latents).all():
                raise ValueError(f"trajectory {index}: non-finite latents")
            if np.any(intrinsics[:2] <= 0):
                raise ValueError(f"trajectory {index}: non-positive focal length")
            if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-3):
                raise ValueError(f"trajectory {index}: invalid camera quaternion")
        print(f"Verified all latent/camera contents in {len(self)} Stage 2 records", flush=True)

    def validate_curriculum(self, config):
        fps, minimum, _ = data_requirements(config)
        spatial_shapes = self._spatial_shapes if self._sharded else [self.spatial_shape]
        expected = tuple(config.image_or_video_shape[-3:])
        if not spatial_shapes or any(tuple(shape) != expected for shape in spatial_shapes):
            raise ValueError(f"Stage 2 LMDB spatial dimensions must match training {expected}")
        if not len(self):
            raise ValueError("Stage 2 training dataset is empty")
        for index, timing in enumerate(self.temporal_metadata):
            if timing is None:
                raise ValueError(
                    f"trajectory {index} has no temporal metadata; rebuild Stage 2 LMDB "
                    "with run_stage2_preprocessing.sh before training")
            if not np.isclose(timing["target_fps"], fps, rtol=0, atol=1e-6):
                raise ValueError(f"trajectory {index} FPS {timing['target_fps']} != training FPS {fps}")
        timed = np.array([timing["sampling"] == "fixed_fps" for timing in self.temporal_metadata])
        eligible = {}
        self.auxiliary_indices = {}
        for horizon in config.horizon_frames:
            mask = self.sequence_lengths >= max(minimum, horizon)
            if horizon == max(config.horizon_frames) or getattr(config, "timed_video_primary", False):
                mask &= timed
            eligible[horizon] = np.flatnonzero(mask)
            self.auxiliary_indices[horizon] = np.flatnonzero((self.sequence_lengths >= minimum) & ~mask)
            if not len(eligible[horizon]):
                raise ValueError(
                    f"no eligible trajectories for horizon={horizon} "
                    f"({(4 * horizon - 3) / fps:.4f}s playback); maximum stored length="
                    f"{self.sequence_lengths.max()}, timed videos={int(timed.sum())}. "
                    "Add sufficiently long fixed-FPS videos or explicitly reduce the training curriculum.")
        return eligible

    def _read_sample(self, idx):
        """Read one full-length sample -> (latents (F,C,H,W), prompt, intrinsics (4,), poses (F,7))."""
        if self._sharded:
            sid, local_idx = self.index[idx]
            env = self.envs[sid]
            length = int(retrieve_row_from_lmdb(
                env, "lengths", np.int32, local_idx,
                shape=self._lengths_shapes[sid])[0])
            spatial = self._spatial_shapes[sid]
            latents = retrieve_row_from_lmdb(
                env, "latents", np.float16, local_idx, shape=(length,) + tuple(spatial))
            prompts = retrieve_row_from_lmdb(env, "prompts", str, local_idx)
            intrinsics = retrieve_row_from_lmdb(
                env, "intrinsics", np.float32, local_idx,
                shape=self._intrinsics_shapes[sid])
            poses = retrieve_row_from_lmdb(
                env, "poses", np.float32, local_idx,
                shape=(length,) + tuple(self._poses_shapes[sid]))
        else:
            length = int(retrieve_row_from_lmdb(
                self.env, "lengths", np.int32, idx, shape=self.lengths_shape[1:])[0])
            spatial = self.spatial_shape
            latents = retrieve_row_from_lmdb(
                self.env, "latents", np.float16, idx, shape=(length,) + tuple(spatial))
            prompts = retrieve_row_from_lmdb(self.env, "prompts", str, idx)
            intrinsics = retrieve_row_from_lmdb(
                self.env, "intrinsics", np.float32, idx,
                shape=self.intrinsics_shape[1:])
            poses = retrieve_row_from_lmdb(
                self.env, "poses", np.float32, idx,
                shape=(length,) + tuple(self.poses_shape[1:]))
        return latents, prompts, intrinsics, poses

    def __getitem__(self, idx):
        horizon = None
        requested_horizon = None
        if isinstance(idx, tuple):
            if len(idx) == 3:
                idx, requested_horizon, horizon = idx
            else:
                idx, horizon = idx
        latents, prompts, intrinsics, poses = self._read_sample(idx)
        viewmats, Ks = build_viewmats_and_Ks(intrinsics, poses, normalize=False)
        T = len(viewmats)
        W = self.window_frames
        target_frames = self.pred_latent_size * getattr(self, "prediction_chunks", 1)

        horizon = T if horizon is None else horizon
        requested_horizon = horizon if requested_horizon is None else requested_horizon
        if horizon > requested_horizon:
            raise ValueError("effective horizon cannot exceed the requested curriculum horizon")
        if horizon > T:
            raise ValueError(f"trajectory {idx} has {T} latent frames, cannot satisfy horizon={horizon}")
        first_target = self.memory_frames + (
            self.replay_chunks if self.include_replay else 1) * self.pred_latent_size
        minimum = first_target + target_frames
        if horizon < minimum:
            raise RuntimeError(
                f"Sample {idx} has horizon {horizon} < required {minimum}; "
                "filter short clips during preprocessing.")

        last_target = horizon // self.pred_latent_size * self.pred_latent_size - target_frames
        if self.horizon_tail_probability > 0 and random.random() < self.horizon_tail_probability:
            tail_start = ((3 * horizon // 4 + self.pred_latent_size - 1)
                          // self.pred_latent_size * self.pred_latent_size)
            first_target = max(first_target, min(last_target, tail_start))
        current_frame_idx = random.randrange(first_target, last_target + 1, self.pred_latent_size)
        if self.include_replay and self.memory_strategy == "complementary":
            targets = list(range(current_frame_idx - self.replay_chunks * self.pred_latent_size,
                                 current_frame_idx + 1, self.pred_latent_size))
            windows = select_complementary_windows(
                latents, viewmats, targets, self.memory_frames, self.temporal_context_size,
                self.pred_latent_size, self.bank_capacity, self.memory_ridge)
            sel = np.asarray(windows[-1], dtype=np.int64)
            replay = np.asarray(windows[:-1], dtype=np.int64)
        else:
            sel = self._select_window(latents, viewmats, current_frame_idx)
            replay = None
        if target_frames != self.pred_latent_size:
            sel = np.concatenate((sel[:self.memory_frames],
                                  np.arange(current_frame_idx, current_frame_idx + target_frames)))

        # memory_mask: True = memory/context frame, False = current chunk.
        memory_mask = np.ones(W, dtype=bool)
        memory_mask[self.memory_frames:] = False

        sample = {
            "prompts": prompts,
            "clean_latent": torch.tensor(latents[sel], dtype=torch.float32),
            "viewmats": torch.tensor(
                viewmats[sel] if target_frames != self.pred_latent_size else normalize_viewmats(viewmats[sel]),
                dtype=torch.float32),
            "Ks": torch.tensor(Ks[sel], dtype=torch.float32),
            "memory_mask": torch.tensor(memory_mask, dtype=torch.bool),
            "frame_indices": torch.tensor(sel, dtype=torch.long),
            "requested_horizon": torch.tensor(requested_horizon, dtype=torch.long),
            "effective_horizon": torch.tensor(horizon, dtype=torch.long),
            "timed_video": torch.tensor(
                self.temporal_metadata[idx] is not None
                and self.temporal_metadata[idx]["sampling"] == "fixed_fps", dtype=torch.bool),
        }
        if self.include_replay:
            if replay is None:
                replay = np.stack([
                    self._select_window(latents, viewmats, current)
                    for current in range(current_frame_idx - self.replay_chunks * self.pred_latent_size,
                                         current_frame_idx, self.pred_latent_size)
                ])
            sample.update({
                "replay_latent": torch.tensor(latents[replay], dtype=torch.float32),
                "replay_viewmats": torch.tensor(
                    np.stack([normalize_viewmats(viewmats[indices]) for indices in replay]),
                    dtype=torch.float32),
                "replay_Ks": torch.tensor(Ks[replay], dtype=torch.float32),
                "replay_frame_indices": torch.tensor(replay, dtype=torch.long),
            })
        if self.include_bootstrap:
            sample.update({
                "bootstrap_latent": torch.tensor(latents[:W], dtype=torch.float32),
                "bootstrap_viewmats": torch.tensor(viewmats[:W], dtype=torch.float32),
                "bootstrap_Ks": torch.tensor(Ks[:W], dtype=torch.float32),
            })
        return sample

    def _select_window(self, latents, viewmats, current):
        if self.memory_strategy == "complementary":
            selected = select_complementary_window(
                latents, viewmats, current, self.memory_frames, self.temporal_context_size,
                self.pred_latent_size, self.bank_capacity, self.memory_ridge)
        elif self.memory_strategy == "fov":
            selected = select_memory_window(
                normalize_viewmats(viewmats[:current + self.pred_latent_size]),
                current, self.memory_frames, self.temporal_context_size,
                self.pred_latent_size, self.points_local, self.fov_h_deg, self.fov_v_deg)
        else:
            selected = list(range(current - self.memory_frames, current + self.pred_latent_size))
        single_window = self.memory_frames + self.pred_latent_size
        if (len(selected) != single_window or len(set(selected)) != single_window
                or selected[-self.pred_latent_size:] != list(range(current, current + self.pred_latent_size))
                or any(index >= current for index in selected[:self.memory_frames])):
            raise RuntimeError("memory selection must contain historical context followed by exactly one target chunk")
        return np.asarray(selected, dtype=np.int64)


def cycle(dl):
    while True:
        for data in dl:
            yield data
