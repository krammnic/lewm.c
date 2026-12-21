"""Convert Push-T HDF5 to a memory-mapped RGB and action file once, outside training."""

import argparse
import hashlib
import math
import struct
from pathlib import Path


def write_packed(dst, size, rows, nt, nv, stats, chunks):
    """Stream indices, actions and RGB into the binary format read by both trainers."""
    header = struct.pack("<8s4I4f", b"PUSHT01", size, rows, nt, nv, *stats)
    digest = hashlib.sha256(header)
    with dst.open("xb") as out:
        out.write(header.ljust(80, b"\0"))
        for chunk in chunks:
            data = memoryview(chunk).cast("B")
            digest.update(data)
            out.write(data)
        out.seek(40)
        out.write(digest.digest())
    print(f"{dst} side={size} frames={rows} train={nt} val={nv} id={digest.hexdigest()}")


def demo(dst):
    """Four short trajectories of a moving square. Only the standard library is needed."""
    side, length = 32, 48
    rgb = bytearray(4 * length * side * side * 3)
    actions = []
    for frame in range(4 * length):
        episode, t = divmod(frame, length)
        angle = math.tau * t / length
        # The direction of travel is the action. Each episode follows a different ellipse.
        x = round(14 + (8 + episode) * math.cos(angle))
        y = round(14 + (11 - episode) * math.sin(angle))
        actions.extend((-math.sqrt(2) * math.sin(angle), math.sqrt(2) * math.cos(angle)))
        for row in range(y, y + 4):
            start = ((frame * side + row) * side + x) * 3
            rgb[start : start + 12] = bytes((255, 180, 64)) * 4
    indices = [i * length + t for i in range(4) for t in range(length - 19)]
    chunks = (
        struct.pack(f"<{len(indices)}I", *indices),
        struct.pack(f"<{len(actions)}f", *actions),
        rgb,
    )
    write_packed(dst, side, 4 * length, 3 * (length - 19), length - 19, (0, 0, 1, 1), chunks)


def validation_mask(groups):
    """Hold out 10% of demonstrations, keeping all replays on the same side."""
    import numpy as np

    order = list(dict.fromkeys(groups))
    if len(order) < 2:
        raise ValueError("need at least two demonstration groups")
    n = max(1, round(0.1 * len(order)))
    # Partial Fisher-Yates with the same MT19937 draws as the seed-0 CPU reference split.
    draws = np.random.RandomState(0).randint(0, 2**32, n, dtype=np.uint32)
    for i, draw in enumerate(draws):
        j = i + int(draw) % (len(order) - i)
        order[i], order[j] = order[j], order[i]
    return np.isin(groups, order[:n])


def pack(src, dst, replays=0, demos=0):
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np

    with h5py.File(src, "r", rdcc_nbytes=64 << 20) as f:
        pixels = f["pixels"]
        rows, size, w, c = pixels.shape
        if w != size or c != 3 or pixels.dtype != np.uint8 or size > 1024:
            raise ValueError("expected square uint8 RGB frames")
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:].reshape(-1)
        steps = f["step_idx"][:].reshape(-1)
        a = f["action"][:].astype("f4")
        if ep.size != rows or steps.size != rows or a.shape != (rows, 2):
            raise ValueError("expected aligned Push-T actions and episode metadata")
        starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        lengths = np.diff(np.r_[starts, rows])
        if (
            len(starts) != len(np.unique(ep))
            or np.any(steps[starts] != 0)
            or np.any(np.diff(steps)[ep[1:] == ep[:-1]] != 1)
        ):
            raise ValueError("episodes must be contiguous and in step order")
        states = f["state"][:][starts]
        _, group = np.unique(states.reshape(len(starts), -1), axis=0, return_inverse=True)
        group = group.ravel()
        if "val" in f:
            val = f["val"][:].astype(bool)
            held = val[starts]
            if not np.array_equal(np.repeat(held, lengths), val):
                raise ValueError("episode crosses the provided split")
        else:
            held = validation_mask(group)
        if set(group[held]) & set(group[~held]):
            raise ValueError("noisy replays cross the provided split")
        good = a[np.isfinite(a).all(axis=1)]
        if len(good) == 0:
            raise ValueError("no finite actions")
        mean = f["mean"][:] if "mean" in f else good.mean(0)
        std = f["std"][:] if "std" in f else good.std(0) + 1e-6
        if not (np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0)):
            raise ValueError("invalid action statistics")
        a = np.nan_to_num((a - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        # Subsample whole episodes *after* splitting and computing the original statistics.
        if demos and not 2 <= demos <= len(np.unique(group)):
            raise ValueError("choose at least two demos, up to the number available")
        val_demos = (
            min(len(np.unique(group[held])), max(1, round(demos * 0.1)), demos - 1) if demos else 0
        )
        if demos:
            val_demos = max(val_demos, demos - len(np.unique(group[~held])))
        chosen = []
        rng = np.random.default_rng(3072)
        for side in (False, True):
            groups = rng.permutation(np.unique(group[held == side]))
            if demos:
                groups = groups[: val_demos if side else demos - val_demos]
            for g in groups:
                ids = rng.permutation(np.flatnonzero(group == g))
                chosen.extend(ids[: replays or None])
        chosen = np.sort(chosen)
        total = int(lengths[chosen].sum())
        if not total or total > 2**32 - 1:
            raise ValueError("unsupported row count")
        indices = [[], []]
        offset = 0
        for i in chosen:
            indices[int(held[i])].append(
                np.arange(offset, offset + max(0, lengths[i] - 19), dtype="<u4")
            )
            offset += lengths[i]
        if not all(indices):
            raise ValueError("both splits need complete episodes")
        train, val = [np.concatenate(part) for part in indices]
        if not len(train) or not len(val):
            raise ValueError("both splits need complete windows")

        def chunks():
            yield train
            yield val
            kept = np.zeros(len(starts), dtype=bool)
            kept[chosen] = True
            yield a[np.repeat(kept, lengths)].astype("<f4")
            if len(chosen) == len(starts):
                for i in range(0, rows, 512):
                    yield pixels[i : i + 512]
            else:
                for i in chosen:
                    yield pixels[starts[i] : starts[i] + lengths[i]]

        print(f"demos={len(set(group[chosen]))}", flush=True)
        write_packed(dst, size, total, len(train), len(val), (*mean, *std), chunks())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, nargs="?", help="Push-T HDF5 input")
    p.add_argument("--demo", action="store_true", help="generate a tiny synthetic dataset")
    p.add_argument("dst", type=Path)
    p.add_argument("--replays", type=int, default=0, help="cap replays per demonstration")
    p.add_argument("--demos", type=int, default=0, help="sample this many demonstration groups")
    opt = p.parse_args()
    if min(opt.demos, opt.replays) < 0:
        p.error("sample limits must be non-negative")
    if opt.demo:
        if opt.src or opt.replays or opt.demos:
            p.error("use --demo with just an output path")
        demo(opt.dst)
    elif opt.src is None:
        p.error("pass an HDF5 input file or use --demo")
    else:
        pack(opt.src, opt.dst, opt.replays, opt.demos)
