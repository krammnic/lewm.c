"""Compare one native training step with a PyTorch reference and autograd."""

import argparse
import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.models.vit import ViTEncoder
from cleanjepa.regularizers.sigreg import SIGReg
from torch import nn


class Actions(nn.Module):
    """Released LeWM action path. Conv1d with kernel size 1 acts per time step."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv1d(10, 10, 1)
        self.embed = nn.Sequential(nn.Linear(10, 768), nn.SiLU(), nn.Linear(768, 192))

    def forward(self, x):
        return self.embed(self.patch_embed(x.transpose(1, 2)).transpose(1, 2))


def load_published(model, path):
    """Import quentinll/lewm-pusht weights.pt, including the two BatchNorm buffers."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607":
        raise ValueError("expected the published quentinll/lewm-pusht weights.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    converted = {}
    # The checkpoint stores each attention projection separately.
    for i in range(len(model.encoder.blocks)):
        prefix = f"encoder.encoder.layer.{i}.attention.attention."
        for suffix in ("weight", "bias"):
            parts = [state.pop(f"{prefix}{qkv}.{suffix}") for qkv in ("query", "key", "value")]
            converted[f"encoder.blocks.{i}.qkv.{suffix}"] = torch.cat(parts)

    names = {
        "encoder.embeddings.cls_token": "encoder.cls_token",
        "encoder.embeddings.position_embeddings": "encoder.pos_embed",
        "encoder.embeddings.patch_embeddings.projection.": "encoder.patch_embed.",
        "encoder.layernorm.": "encoder.norm.",
        "encoder.encoder.layer.": "encoder.blocks.",
        ".attention.output.dense.": ".proj.",
        ".intermediate.dense.": ".mlp.0.",
        ".output.dense.": ".mlp.3.",
        ".layernorm_before.": ".norm1.",
        ".layernorm_after.": ".norm2.",
        "predictor.pos_embedding": "predictor.frame_pos",
        "predictor.transformer.": "predictor.",
        ".attn.norm.": ".attn_norm.",
        ".attn.to_": ".to_",
        ".mlp.net.": ".mlp.",
        ".adaLN_modulation.": ".ada.",
        "pred_proj.": "pred_head.",
    }
    for key, tensor in state.items():
        for old, new in names.items():
            key = key.replace(old, new)
        if key in converted:
            raise ValueError(f"duplicate parameter {key}")
        converted[key] = tensor
    model.load_state_dict(converted, strict=True)
    return model.eval()


def reference(name, published=None, dropout=0.0):
    if name == "tiny":
        return JEPAWorldModel(
            ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4),
            10,
            embed_dim=32,
            predictor_depth=2,
            predictor_heads=2,
            predictor_dim_head=16,
            predictor_mlp_dim=64,
            projector_hidden_dim=64,
            dropout=dropout,
        )
    if name == "lewm":
        model = JEPAWorldModel(ViTEncoder(norm_eps=1e-12), 10, dropout=dropout)
        model.action_encoder = Actions()
        return load_published(model, published) if published is not None else model
    return JEPAWorldModel(ViTEncoder(), 10, dropout=dropout)


def arrays(model):
    yield from model.parameters()
    for module in (model.projector.net[1], model.pred_head.net[1]):
        yield module.running_mean
        yield module.running_var


def write_model(model, path):
    with open(path, "wb") as file:
        for x in arrays(model):
            x.detach().contiguous().numpy().tofile(file)


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def get_batch(path, batch, side, training):
    with open(path, "rb") as f:
        magic, s, rows, nt, nv = struct.unpack("<8s4I", f.read(24))
        assert magic == b"PUSHT01\0"
    idx = np.memmap(path, "<u4", mode="r", offset=80, shape=(nt + nv,))
    ids = idx[:nt] if training else idx[nt:]
    key = mix(3072 ^ (0x91CE7 if training else 0xBEEF))
    starts = np.array([ids[mix(key + i) % len(ids)] for i in range(batch)])
    offset = 80 + 4 * (nt + nv)
    actions = np.memmap(path, "<f4", mode="r", offset=offset, shape=(rows, 2))
    rgb = np.memmap(path, "u1", mode="r", offset=offset + 8 * rows, shape=(rows, s, s, 3))
    px = torch.from_numpy(rgb[starts[:, None] + 5 * np.arange(4)]).permute(0, 1, 4, 2, 3)
    act = torch.from_numpy(actions[starts[:, None] + np.arange(15)]).reshape(batch, 3, 10)
    return gpu_normalize_pixels(px, img_size=side), act


def predict_with_masks(model, z, act, seeds, rate):
    """Apply the exact native counter-based masks inside the reference predictor."""
    salts = iter(seeds)

    def dropout(x, p=0.5, training=True, inplace=False):
        assert p == rate and training and not inplace
        index = np.arange(x.numel(), dtype=np.uint32) + next(salts)
        u = ((mix(index) >> 9).astype("f4") + 0.5) / 8388608.0
        mask = torch.from_numpy((u >= p).reshape(x.shape)).float() / (1 - p)
        return x * mask

    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
        assert attn_mask is None and is_causal
        logits = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        future = torch.ones(logits.shape[-2:], dtype=torch.bool).triu(1)
        p = logits.masked_fill(future, -torch.inf).softmax(-1)
        return dropout(p, dropout_p) @ v

    with (
        patch("torch.nn.functional.dropout", dropout),
        patch("torch.nn.functional.scaled_dot_product_attention", attention),
    ):
        y = model.predict(z[:, :-1], model.encode_actions(act))
    assert next(salts, None) is None
    return y


def verify(exe, data, name, batch, published=None, mixed=False, dropout=0.0):
    torch.set_num_threads(3)
    torch.manual_seed(101)
    training = published is None
    model = reference(name, published, dropout).train(training)
    if training:
        # AdaLN-zero would hide errors in the action and attention backwards.
        with torch.no_grad():
            for block in model.predictor.layers:
                block.ada[1].weight.normal_(std=0.03)
                block.ada[1].bias.normal_(std=0.05)
    side, k, d = model.encoder.img_size, model.encoder.patch_size, model.embed_dim
    p = 64 if name == "tiny" else 1024
    pixels, act = get_batch(data, batch, side, training)
    with tempfile.TemporaryDirectory() as tmp:
        src, trace, dst = [Path(tmp) / s for s in ("initial", "trace", "updated")]
        write_model(model, src)
        subprocess.run(
            [
                exe,
                "--data",
                data,
                "--model",
                name,
                "--batch",
                str(batch),
                "--steps",
                "1",
                "--val",
                "0" if training else "1",
                "--dropout",
                str(dropout),
                "--load",
                src,
                "--trace",
                trace,
                "--export",
                dst,
                *([] if training else ["--eval"]),
            ],
            check=True,
        )
        with trace.open("rb") as f:

            def read(*shape):
                return torch.from_numpy(np.fromfile(f, "<f4", int(np.prod(shape))).reshape(shape))

            grid = side // k
            x = read(batch, 4, grid, grid, 3, k, k).permute(0, 1, 4, 2, 5, 3, 6)
            tol = 0.009 if mixed else 2e-6
            torch.testing.assert_close(x.reshape_as(pixels), pixels, rtol=tol, atol=tol)
            torch.testing.assert_close(read(batch, 3, 10), act, rtol=tol, atol=tol)
            directions = read(p, d).T
            torch.testing.assert_close(directions.norm(dim=0), torch.ones(p), atol=2e-6, rtol=0)
            z_native, y_native = read(batch, 4, d), read(batch, 3, d)
            mse_native, sig_native, norm_native = read(3)
            seeds = np.fromfile(f, "<u4", 4 * len(model.predictor.layers)) if training else None
            grads = torch.from_numpy(np.fromfile(f, "<f4"))
        updated = torch.from_numpy(np.fromfile(dst, "<f4"))
    with torch.set_grad_enabled(training):
        z = model.encode_pixels(pixels)
        y = (
            predict_with_masks(model, z, act, seeds, dropout)
            if training and dropout
            else model.predict(z[:, :-1], model.encode_actions(act))
        )
        mse = (y - z[:, 1:]).square().mean()
        with patch("torch.randn", return_value=directions):
            sig = SIGReg(num_proj=p)(z)
        loss = mse + 0.09 * sig
    print(
        f"reference mse={mse.item():.9g} sigreg={sig.item():.9g} "
        f"z_max={(z_native - z).abs().max().item():.4g} pred_max={(y_native - y).abs().max().item():.4g}"
    )
    if not mixed:
        for actual, expected in (
            (z_native, z),
            (y_native, y),
            (mse_native, mse),
            (sig_native, sig),
        ):
            torch.testing.assert_close(actual, expected, rtol=0.0005, atol=0.0005)
    if training:
        loss.backward()
        expected = torch.cat([x.grad.flatten() for x in model.parameters()])
        delta = (grads - expected).abs()
        rel_l2 = (delta.double().norm() / expected.double().norm()).item()
        print(f"grads={delta.numel()} relative_l2={rel_l2:.6g} max_abs={delta.max().item():.6g}")
        if mixed:
            assert rel_l2 < 0.2
            assert abs(mse_native - mse) < 0.02 and abs(sig_native - sig) < 0.05
            assert torch.isfinite(updated).all()
        else:
            assert rel_l2 < 0.001
        offset = 0
        for key, x in model.named_parameters():
            end = offset + x.numel()
            if not mixed:
                torch.testing.assert_close(
                    grads[offset:end],
                    expected[offset:end],
                    atol=3e-5,
                    rtol=0.002,
                    msg=lambda s, name=key: name + " " + s,
                )
            offset = end
        # Test the optimizer against the same gradients. Near a zero (e.g.
        # pre-BatchNorm biases), the first Adam step amplifies roundoff.
        offset = 0
        for x in model.parameters():
            x.grad.copy_(grads[offset : offset + x.numel()].view_as(x))
            offset += x.numel()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.testing.assert_close(norm_native, norm, atol=1e-4, rtol=0.001)
        torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.001).step()
    expected = torch.cat([x.detach().flatten() for x in arrays(model)])
    err = (updated - expected).abs()
    print(f"update_and_buffers_rms={err.square().mean().sqrt():.5g} max_abs={err.max():.5g}")
    n = sum(p.numel() for p in model.parameters())
    torch.testing.assert_close(updated[:n], expected[:n], rtol=2e-6, atol=2e-7)
    if not mixed:
        torch.testing.assert_close(updated[n:], expected[n:], rtol=2e-5, atol=2e-5)
    if not training:
        torch.testing.assert_close(updated, expected, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe")
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", default="tiny", choices=["tiny", "clean", "lewm"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--published", type=Path, help="test released LeWM in eval mode")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument(
        "--dropout", type=float, default=0.0, help="replay native predictor dropout masks"
    )
    args = parser.parse_args()
    if args.published:
        args.model = "lewm"
        if args.mixed:
            parser.error("use the FP32 executable for published-weight verification")
    verify(args.exe, args.data, args.model, args.batch, args.published, args.mixed, args.dropout)
