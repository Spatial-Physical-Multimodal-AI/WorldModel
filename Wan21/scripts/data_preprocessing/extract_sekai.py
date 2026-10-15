"""Extract paired Sekai videos/cameras from a ZIP or byte-split ZIP without joining it."""

import argparse
import bisect
import io
import os
from pathlib import Path
import shutil
import zipfile
import zlib


class JoinedParts(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.handles = []
        self.offsets = [0]
        self.position = 0
        try:
            for path in paths:
                self.handles.append(path.open("rb"))
                self.offsets.append(self.offsets[-1] + path.stat().st_size)
        except OSError:
            self.close()
            raise

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence not in (os.SEEK_SET, os.SEEK_CUR, os.SEEK_END):
            raise ValueError(f"invalid seek origin: {whence}")
        base = (0, self.position, self.offsets[-1])[whence]
        if base + offset < 0:
            raise ValueError("negative seek")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.offsets[-1] - self.position)
        size = remaining if size < 0 else min(size, remaining)
        pieces = []
        while size:
            part = bisect.bisect_right(self.offsets, self.position) - 1
            count = min(size, self.offsets[part + 1] - self.position)
            self.handles[part].seek(self.position - self.offsets[part])
            chunk = self.handles[part].read(count)
            if len(chunk) != count:
                raise OSError("archive part is truncated or still downloading")
            pieces.append(chunk)
            self.position += count
            size -= count
        return b"".join(pieces)

    def close(self):
        for handle in self.handles:
            handle.close()
        super().close()


def extract(data_root, output_dir, max_videos=0, skip_existing=False):
    if max_videos < 0:
        raise ValueError("max_videos must be nonnegative")
    archive_path = data_root / "sekai-game-walking.zip"
    parts = ([archive_path] if archive_path.is_file()
             else sorted(data_root.glob("sekai-game-walking.zip.part_*")))
    if not parts:
        raise FileNotFoundError(f"no Sekai ZIP or ZIP parts in {data_root}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with JoinedParts(parts) as joined, zipfile.ZipFile(joined) as archive:
        names = set(archive.namelist())
        videos = sorted(name for name in names
                        if name.endswith(".mp4") and name[:-4] + ".npz" in names)
        if not videos:
            raise ValueError("archive contains no paired MP4/NPZ samples")
        selected = videos[:max_videos] if max_videos else videos
        members = [item for video in selected for item in (video, video[:-4] + ".npz")]
        members += sorted(name for name in names if name.endswith(".csv"))
        destinations = [output_dir / Path(name).name for name in members]
        if len(set(destinations)) != len(destinations):
            raise ValueError("archive has duplicate output filenames")
        print(f"Archive: {len(videos)} paired videos; extracting {len(selected)}", flush=True)
        for name, destination in zip(members, destinations):
            info = archive.getinfo(name)
            if destination.exists():
                if not skip_existing or destination.is_symlink():
                    raise FileExistsError(f"refusing to overwrite {destination}")
                crc = 0
                with destination.open("rb") as handle:
                    while chunk := handle.read(4 << 20):
                        crc = zlib.crc32(chunk, crc)
                if destination.stat().st_size != info.file_size or crc != info.CRC:
                    raise ValueError(f"existing file does not match archive: {destination}")
                print(f"Verified existing {destination.name}", flush=True)
                continue
            temporary = destination.with_name(destination.name + ".partial")
            with temporary.open("xb") as target:
                try:
                    with archive.open(info) as source:
                        shutil.copyfileobj(source, target, 4 << 20)
                    target.flush()
                    os.link(temporary, destination)
                finally:
                    temporary.unlink()
            print(f"Extracted {destination.name}: {info.file_size} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("data/raw/Sekai"))
    parser.add_argument("--output_dir", type=Path,
                        default=Path("data/raw/Sekai/extracted/sekai-game-walking"))
    parser.add_argument("--max_videos", type=int, default=0, help="0 extracts all paired videos")
    parser.add_argument("--skip_existing", action="store_true",
                        help="reuse existing files only after size and CRC validation")
    args = parser.parse_args()
    extract(args.data_root, args.output_dir, args.max_videos, args.skip_existing)


if __name__ == "__main__":
    main()
