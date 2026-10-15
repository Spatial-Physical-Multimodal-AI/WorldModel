"""Input validation shared by the camera-aware LMDB builders."""

import csv
import json
import os
import sys
from zipfile import BadZipFile

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import decord
except ImportError:
    decord = None


class InvalidSampleError(ValueError):
    """A source sample cannot be decoded or does not match the data schema."""


def report_skip(path, reason):
    print(f"[skip] {path}: {reason}", file=sys.stderr, flush=True)


def validate_args(parser, args):
    if not os.path.isdir(args.data_dir):
        parser.error(f"data_dir is not a directory: {args.data_dir}")
    for name in ("target_h", "target_w"):
        value = getattr(args, name)
        if value <= 0 or value % 8:
            parser.error(f"{name} must be a positive multiple of 8")
    for name in ("target_frames", "min_latents", "frames_per_clip",
                 "clips_per_video", "clips_per_scene", "procs_per_gpu"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if getattr(args, "clip_stride", 0) < 0:
        parser.error("clip_stride must not be negative")


def read_captions(csv_path):
    if not csv_path:
        return {}
    captions = {}
    with open(csv_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "videoFile" not in reader.fieldnames:
            raise ValueError(f"{csv_path}: missing videoFile column")
        for line, row in enumerate(reader, start=2):
            video = row.get("videoFile")
            if not video or not video.strip():
                report_skip(f"{csv_path}:{line}", "missing videoFile")
                continue
            stem = os.path.splitext(os.path.basename(video))[0]
            captions[stem] = (row.get("caption") or "").strip()
    return captions


def float_array(value, label):
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InvalidSampleError(f"{label}: expected numeric values") from exc
    if not np.isfinite(array).all():
        raise InvalidSampleError(f"{label}: non-finite values")
    return array


def validate_transforms(matrices, label):
    matrices = float_array(matrices, label)
    if matrices.ndim not in (2, 3) or matrices.shape[-2:] != (4, 4):
        raise InvalidSampleError(f"{label}: expected (..., 4, 4) matrices")
    if matrices.size == 0:
        raise InvalidSampleError(f"{label}: empty camera sequence")
    if not np.allclose(matrices[..., 3, :], [0, 0, 0, 1], atol=1e-5):
        raise InvalidSampleError(f"{label}: invalid homogeneous matrix row")
    rotation = matrices[..., :3, :3]
    if (not np.allclose(rotation @ np.swapaxes(rotation, -1, -2), np.eye(3),
                        atol=1e-3)
            or not np.allclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise InvalidSampleError(f"{label}: singular or non-rigid camera rotation")
    return matrices


def validate_intrinsics(intrinsics):
    if (intrinsics.shape != (4,) or not np.isfinite(intrinsics).all()
            or np.any(intrinsics[:2] <= 0)):
        raise InvalidSampleError("intrinsics must be finite (fx, fy, cx, cy) with positive focal lengths")


def intrinsics_from_transforms(meta):
    values = []
    for name in ("w", "h", "fl_x", "fl_y", "cx", "cy"):
        if name not in meta:
            raise InvalidSampleError(f"missing camera field: {name}")
        value = meta[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidSampleError(f"{name}: expected a number")
        try:
            value = float(value)
        except OverflowError as exc:
            raise InvalidSampleError(f"{name}: value is too large") from exc
        if not np.isfinite(value):
            raise InvalidSampleError(f"{name}: non-finite value")
        values.append(value)
    w, h, fx, fy, cx, cy = values
    if w <= 0 or h <= 0:
        raise InvalidSampleError("image width and height must be positive")
    with np.errstate(over="ignore", invalid="ignore"):
        intrinsics = np.array([fx / w, fy / h, cx / w, cy / h], dtype=np.float32)
    validate_intrinsics(intrinsics)
    return intrinsics


def load_transforms(path):
    try:
        with open(path, encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, UnicodeError, ValueError) as exc:
        raise InvalidSampleError(f"cannot read transforms.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise InvalidSampleError("transforms.json must contain an object")
    intrinsics_from_transforms(meta)
    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        raise InvalidSampleError("frames must be a non-empty list")
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise InvalidSampleError(f"frame {index}: expected an object")
        path = frame.get("file_path")
        if not isinstance(path, str) or not path.strip() or "\0" in path:
            raise InvalidSampleError(f"frame {index}: invalid file_path")
        if os.path.basename(path) in ("", ".", ".."):
            raise InvalidSampleError(f"frame {index}: invalid image filename")
        if "transform_matrix" not in frame:
            raise InvalidSampleError(f"frame {index}: missing transform_matrix")
        validate_transforms(frame["transform_matrix"], f"frame {index}")
    return meta


def iter_scenes(data_dir):
    def walk_error(error):
        raise error

    return sorted(
        (root, os.path.join(root, "transforms.json"))
        for root, _, files in os.walk(data_dir, onerror=walk_error)
        if "transforms.json" in files
    )


def validate_indices(indices, count):
    indices = np.asarray(indices)
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(indices >= count)):
        raise InvalidSampleError(f"frame indices are empty or outside [0, {count})")
    return indices


def load_sekai_camera(npz_path, indices):
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            K = float_array(data["intrinsic"], "intrinsic")
            E = float_array(data["extrinsic"], "extrinsic")
    except (OSError, TypeError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise InvalidSampleError(f"cannot read camera NPZ: {exc}") from exc
    if K.shape != (3, 3):
        raise InvalidSampleError("intrinsic must have shape (3, 3)")
    if E.ndim != 3 or E.shape[1:] != (4, 4):
        raise InvalidSampleError("extrinsic must have shape (T, 4, 4)")
    validate_indices(indices, len(E))
    validate_transforms(E[indices], "extrinsic")
    with np.errstate(over="ignore", invalid="ignore"):
        intrinsics = np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32)
    validate_intrinsics(intrinsics)
    return intrinsics, E


def _video_reader(path):
    try:
        # Do not let decord silently replace corrupt frames with duplicate frames.
        return decord.VideoReader(str(path), fault_tol=0)
    except (decord.DECORDError, decord.DECORDLimitReachedError,
            OSError, ValueError, RuntimeError) as exc:
        raise InvalidSampleError(f"cannot open video: {exc}") from exc


def _capture(path):
    if cv2 is None:
        raise RuntimeError("Install decord or OpenCV to decode videos")
    try:
        cap = cv2.VideoCapture(str(path))
    except cv2.error as exc:
        raise InvalidSampleError(f"cannot open video {path}: {exc}") from exc
    if not cap.isOpened():
        cap.release()
        raise InvalidSampleError(f"cannot open video: {path}")
    return cap


def video_frame_count(path):
    if decord is not None:
        count = len(_video_reader(path))
    else:
        cap = _capture(path)
        try:
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        except cv2.error as exc:
            raise InvalidSampleError(f"cannot read video frame count: {exc}") from exc
        finally:
            cap.release()
    if not np.isfinite(count) or count < 1:
        raise InvalidSampleError("video has no readable frames")
    return int(count)


def video_frame_metadata(path):
    """Probe the frame count and source timebase without decoding/resizing frames."""
    if decord is not None:
        reader = _video_reader(path)
        try:
            count, fps = len(reader), float(reader.get_avg_fps())
            timestamps = np.asarray(reader.get_frame_timestamp(np.arange(count)))
        except (decord.DECORDError, decord.DECORDLimitReachedError,
                OSError, ValueError, RuntimeError) as exc:
            raise InvalidSampleError(f"cannot probe video timestamps: {exc}") from exc
        if count < 1 or not np.isfinite(fps) or fps <= 0:
            raise InvalidSampleError("video must have a positive frame count and source FPS")
        if (timestamps.shape != (count, 2) or not np.isfinite(timestamps).all()
                or not np.allclose(timestamps[:, 0] - timestamps[0, 0],
                                   np.arange(count) / fps, atol=1 / fps, rtol=0)):
            raise InvalidSampleError("variable or invalid frame timestamps; constant-FPS video is required")
    else:
        cap = _capture(path)
        try:
            count, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        except cv2.error as exc:
            raise InvalidSampleError(f"cannot probe video timebase: {exc}") from exc
        finally:
            cap.release()
    if not np.isfinite(count) or count < 1 or not np.isfinite(fps) or fps <= 0:
        raise InvalidSampleError("video must have a positive frame count and source FPS")
    return int(count), float(fps)


def frames_to_tensor(batch, target_h, target_w):
    if (batch.ndim != 4 or batch.shape[-1] != 3
            or any(size == 0 for size in batch.shape)):
        raise InvalidSampleError(f"invalid decoded RGB frame shape: {batch.shape}")
    tensor = torch.from_numpy(batch).float().permute(3, 0, 1, 2)
    if tensor.shape[2:] != (target_h, target_w):
        tensor = F.interpolate(
            tensor.unsqueeze(0), size=(tensor.shape[1], target_h, target_w),
            mode="trilinear", align_corners=False,
        ).squeeze(0)
    return (tensor / 255.0 - 0.5) * 2.0


def load_video_indices(path, indices, target_h=480, target_w=832):
    if decord is not None:
        vr = _video_reader(path)
        indices = validate_indices(indices, len(vr))
        try:
            batch = vr.get_batch(indices.tolist())
        except (decord.DECORDError, decord.DECORDLimitReachedError,
                OSError, ValueError, RuntimeError) as exc:
            raise InvalidSampleError(f"cannot decode video frames: {exc}") from exc
        batch = batch.numpy() if isinstance(batch, torch.Tensor) else batch.asnumpy()
    else:
        cap = _capture(path)
        try:
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not np.isfinite(count):
                raise InvalidSampleError("invalid video frame count")
            indices = validate_indices(indices, int(count))
            frames = []
            for index in indices:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                    raise InvalidSampleError(f"cannot seek to video frame {index}")
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise InvalidSampleError(f"cannot decode video frame {index}")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            batch = np.stack(frames)
        except (cv2.error, ValueError) as exc:
            raise InvalidSampleError(f"cannot decode video frames: {exc}") from exc
        finally:
            cap.release()
    if len(batch) != len(indices):
        raise InvalidSampleError("decoder returned an incomplete frame sequence")
    return frames_to_tensor(batch, target_h, target_w)


def load_image_indices(scene_dir, frames_meta, indices, target_h=480, target_w=832):
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) is required for DL3DV frame loading")
    indices = validate_indices(indices, len(frames_meta))
    image_dir = next(
        (os.path.join(scene_dir, name) for name in ("images_8", "images")
         if os.path.isdir(os.path.join(scene_dir, name))), None,
    )
    if image_dir is None:
        raise InvalidSampleError("missing images_8/ or images/ directory")
    frames = []
    for index in indices:
        frame = frames_meta[index]
        if not isinstance(frame, dict) or not isinstance(frame.get("file_path"), str):
            raise InvalidSampleError(f"frame {index}: invalid file_path")
        path = os.path.join(image_dir, os.path.basename(frame["file_path"]))
        if not os.path.isfile(path):
            raise InvalidSampleError(f"missing image: {path}")
        try:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None or not image.size:
                raise InvalidSampleError(f"cannot decode image: {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except cv2.error as exc:
            raise InvalidSampleError(f"cannot decode image {path}: {exc}") from exc
        if frames and image.shape != frames[0].shape:
            raise InvalidSampleError(f"inconsistent frame dimensions: {path}")
        frames.append(image)
    return frames_to_tensor(np.stack(frames), target_h, target_w)


def validate_encoded_sample(latents, intrinsics, poses, target_h, target_w,
                            min_latents=1, expected_latents=None):
    if latents.ndim != 4 or latents.shape[1:] != (16, target_h // 8, target_w // 8):
        raise InvalidSampleError(f"invalid latent shape: {latents.shape}")
    length = latents.shape[0]
    if length < min_latents:
        raise InvalidSampleError(f"encoded trajectory too short: {length} < {min_latents}")
    if expected_latents is not None and length != expected_latents:
        raise InvalidSampleError(f"latent frame mismatch: {length} != {expected_latents}")
    if poses.shape != (length, 7):
        raise InvalidSampleError(f"poses {poses.shape} do not match {length} latent frames")
    if not np.isfinite(latents).all() or not np.isfinite(poses).all():
        raise InvalidSampleError("non-finite latents or camera poses")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=1e-3):
        raise InvalidSampleError("invalid camera quaternions")
    validate_intrinsics(intrinsics)
