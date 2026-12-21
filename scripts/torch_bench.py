"""Eager PyTorch throughput baseline for the same resident Push-T batches."""

import struct
import sys
import time

import numpy as np
import torch
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.regularizers.sigreg import SIGReg
from cleanjepa.training import warmup_cosine
from verify import mix, reference, write_model


def bench(path, dtype, weights, b=128, steps=60, warmup=10):
    torch.manual_seed(3072)
    with open(path, "rb") as f:
        magic, side, n, nt, nv = struct.unpack("<8s4I", f.read(24))
        assert magic == b"PUSHT01\0" and side == 224
        f.seek(80)
        train = np.fromfile(f, "<u4", nt)
        f.seek(nv * 4, 1)
        actions = torch.from_numpy(np.fromfile(f, "<f4", n * 2).reshape(n, 2)).cuda()
        rgb = torch.from_numpy(np.fromfile(f, "u1").reshape(n, side, side, 3)).cuda()
    frames = torch.arange(4, device="cuda") * 5
    aid = torch.arange(15, device="cuda")
    model = reference("lewm", dropout=0.1)
    write_model(model, weights)
    model = model.cuda().train()
    sig = SIGReg().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.001, fused=True)
    schedule = warmup_cosine(steps, max(1, steps // 20))
    scale = 256.0 if dtype == torch.float16 else 1.0
    for step in range(steps):
        if step == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        key = mix(3072 ^ mix(step) ^ 0x91CE7)
        idx = torch.tensor([int(train[mix(key + i) % nt]) for i in range(b)], device="cuda")
        act = actions[idx[:, None] + aid].reshape(b, 3, 10)
        px = gpu_normalize_pixels(rgb[idx[:, None] + frames].permute(0, 1, 4, 2, 3))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            z = model.encode_pixels(px)
            y = model.predict(z[:, :-1], model.encode_actions(act))
        loss = (y.float() - z[:, 1:].float()).square().mean() + 0.09 * sig(z)
        (loss * scale).backward()
        if scale != 1.0:
            torch._foreach_mul_([x.grad for x in model.parameters()], 1.0 / scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.param_groups[0]["lr"] = 5e-5 * schedule(step)
        opt.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    assert torch.isfinite(loss)
    print(
        f"torch={torch.__version__} eager {dtype} lewm params={sum(x.numel() for x in model.parameters())} "
        f"last_loss={loss.item():.6g} timed_steps={steps - warmup} "
        f"ms/step={1000 * elapsed / (steps - warmup):.4f} windows/s={b * (steps - warmup) / elapsed:.2f}"
    )


if __name__ == "__main__":
    for dtype in (torch.float16, torch.bfloat16):
        bench(sys.argv[1], dtype, sys.argv[2])
