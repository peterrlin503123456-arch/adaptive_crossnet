import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from PIL import Image, ImageFile, PngImagePlugin
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import AutoTokenizer, CLIPTextModel


ImageFile.LOAD_TRUNCATED_IMAGES = True
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024
PngImagePlugin.MAX_TEXT_MEMORY = 500 * 1024 * 1024


def resolve_path(path_like, meta_path=None):
    p = Path(path_like)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    if meta_path is not None:
        candidate = Path(meta_path).parent / p
        if candidate.exists():
            return candidate
    return p


def load_rgb_tensor(path, resolution, device, dtype):
    img = Image.open(path).convert("RGB").resize((resolution, resolution), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return x.to(device=device, dtype=dtype)


def load_control_rgb_tensor_from_gray(gray_np, resolution, device, dtype):
    if gray_np.shape[0] != resolution or gray_np.shape[1] != resolution:
        gray_np = cv2.resize(gray_np, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    gray_np = np.clip(gray_np.astype(np.float32), 0.0, 1.0)
    arr = np.stack([gray_np, gray_np, gray_np], axis=-1)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return x.to(device=device, dtype=dtype)


def load_gray_np(path, resolution):
    img = Image.open(path).convert("L").resize((resolution, resolution), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    return arr


def normalize01(x):
    x = np.asarray(x).astype(np.float32)
    x = x - float(x.min())
    denom = float(x.max()) + 1e-8
    return x / denom


def depth_boundary_map(depth_np):
    d = normalize01(depth_np)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return normalize01(mag)


def shift_map_zero(x, dx, dy):
    h, w = x.shape
    out = np.zeros_like(x)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = x[src_y0:src_y1, src_x0:src_x1]

    return out


# MI compatibility helpers
def coarse_map(x, size=64, blur=15):
    x = normalize01(x)

    if blur % 2 == 0:
        blur += 1

    x = cv2.GaussianBlur(x, (blur, blur), 0)
    x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
    return normalize01(x)


def histogram_mi(x, y, bins=16, eps=1e-12):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    hist_2d, _, _ = np.histogram2d(
        x,
        y,
        bins=bins,
        range=[[0.0, 1.0], [0.0, 1.0]],
    )

    pxy = hist_2d / (hist_2d.sum() + eps)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    denom = px @ py

    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log((pxy[mask] + eps) / (denom[mask] + eps))))


def best_shift_mi(x, y, max_shift=16, step=2, bins=16):
    best_mi = -1e9
    best_shifted = x
    best_dx = 0
    best_dy = 0

    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            shifted = shift_map_zero(x, dx=dx, dy=dy)
            score = histogram_mi(shifted, y, bins=bins)
            if score > best_mi:
                best_mi = score
                best_shifted = shifted
                best_dx = dx
                best_dy = dy

    return {
        "mi": float(best_mi),
        "dx": int(best_dx),
        "dy": int(best_dy),
        "shifted": best_shifted,
    }


def shuffle_map(x, seed=123):
    rng = np.random.default_rng(seed)
    flat = np.asarray(x).reshape(-1).copy()
    rng.shuffle(flat)
    return flat.reshape(x.shape)


def active_regional_mi(
    x,
    y,
    patch_size=8,
    stride=4,
    bins=8,
    active_threshold=0.03,
    mode="union_weighted",
):
    x = np.asarray(x).astype(np.float32)
    y = np.asarray(y).astype(np.float32)
    assert x.shape == y.shape

    h, w = x.shape
    scores = []
    weights = []

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            px = x[i:i + patch_size, j:j + patch_size]
            py = y[i:i + patch_size, j:j + patch_size]

            mass_x = float(px.mean())
            mass_y = float(py.mean())

            if mode == "both":
                active = (mass_x > active_threshold) and (mass_y > active_threshold)
                weight = 1.0
            elif mode == "either":
                active = (mass_x > active_threshold) or (mass_y > active_threshold)
                weight = 1.0
            elif mode == "union_weighted":
                active = (mass_x > active_threshold) or (mass_y > active_threshold)
                weight = float(np.sqrt((mass_x + 1e-8) * (mass_y + 1e-8)))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if not active:
                continue

            score = histogram_mi(px, py, bins=bins)
            scores.append(score)
            weights.append(weight)

    if len(scores) == 0:
        return {
            "mean": 0.0,
            "weighted_mean": 0.0,
            "top10_mean": 0.0,
            "max": 0.0,
            "num_patches": 0,
        }

    scores = np.asarray(scores, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)

    k = max(1, int(0.10 * len(scores)))
    top10_mean = float(np.mean(np.sort(scores)[-k:]))
    weighted_mean = float(np.sum(scores * weights) / (np.sum(weights) + 1e-8))

    return {
        "mean": float(np.mean(scores)),
        "weighted_mean": weighted_mean,
        "top10_mean": top10_mean,
        "max": float(np.max(scores)),
        "num_patches": int(len(scores)),
    }


def compute_mi_lift_and_shift(
    canny_a_np,
    depth_b_np,
    seed=123,
    coarse_size=64,
    blur=15,
    max_shift=16,
    shift_step=2,
    bins_global=16,
    patch_size=8,
    stride=4,
    bins_regional=8,
    active_threshold=0.03,
):
    depth_b_boundary = depth_boundary_map(depth_b_np)

    canny_c = coarse_map(canny_a_np, size=coarse_size, blur=blur)
    depth_c = coarse_map(depth_b_boundary, size=coarse_size, blur=blur)

    best = best_shift_mi(
        canny_c,
        depth_c,
        max_shift=max_shift,
        step=shift_step,
        bins=bins_global,
    )

    shifted_canny_c = best["shifted"]

    real = active_regional_mi(
        shifted_canny_c,
        depth_c,
        patch_size=patch_size,
        stride=stride,
        bins=bins_regional,
        active_threshold=active_threshold,
        mode="union_weighted",
    )

    depth_shuf = shuffle_map(depth_c, seed=seed)

    shuffled = active_regional_mi(
        shifted_canny_c,
        depth_shuf,
        patch_size=patch_size,
        stride=stride,
        bins=bins_regional,
        active_threshold=active_threshold,
        mode="union_weighted",
    )

    lift = real["weighted_mean"] - shuffled["weighted_mean"]

    return {
        "compatibility_score": float(lift),
        "best_shift_dx": int(best["dx"]),
        "best_shift_dy": int(best["dy"]),
        "best_shift_mi": float(best["mi"]),
        "real_weighted_mi": float(real["weighted_mean"]),
        "shuffled_weighted_mi": float(shuffled["weighted_mean"]),
        "num_active_patches": int(real["num_patches"]),
    }


def apply_coarse_shift_to_fullres(canny_np, dx_coarse, dy_coarse, coarse_size=64):
    h, w = canny_np.shape
    scale_x = w / float(coarse_size)
    scale_y = h / float(coarse_size)
    dx = int(round(dx_coarse * scale_x))
    dy = int(round(dy_coarse * scale_y))
    return shift_map_zero(canny_np, dx=dx, dy=dy)



class ManifestDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")

        with open(manifest_path, "r") as f:
            self.items = json.load(f)

        if len(self.items) == 0:
            raise ValueError(f"Empty manifest: {manifest_path}")

    def __len__(self):
        return len(self.items)

    def load_meta_by_index(self, idx):
        meta_path = resolve_path(self.items[idx])
        with open(meta_path, "r") as f:
            meta = json.load(f)
        return meta, meta_path


def build_phase2_batch(
    dataset,
    batch_size,
    resolution,
    device,
    dtype,
    mi_threshold,
    max_pair_attempts,
    placement_mode,
    seed_base,
):
    pixel_values = []
    canny_controls = []
    depth_controls = []
    canny_gray_tensors = []
    depth_gray_tensors = []
    prompts = []
    pair_infos = []

    n = len(dataset)

    for b in range(batch_size):
        accepted = False
        last_info = None

        for attempt in range(max_pair_attempts):
            idx_a = random.randrange(n)
            idx_b = random.randrange(n)

            meta_a, meta_path_a = dataset.load_meta_by_index(idx_a)
            meta_b, meta_path_b = dataset.load_meta_by_index(idx_b)

            canny_path_a = resolve_path(meta_a["canny"], meta_path_a)
            depth_path_b = resolve_path(meta_b["depth"], meta_path_b)
            image_path_b = resolve_path(meta_b["image"], meta_path_b)

            canny_a_np = load_gray_np(canny_path_a, resolution)
            depth_b_np = load_gray_np(depth_path_b, resolution)

            info = compute_mi_lift_and_shift(
                canny_a_np=canny_a_np,
                depth_b_np=depth_b_np,
                seed=seed_base + b * 1000 + attempt,
            )
            last_info = info

            if info["compatibility_score"] >= mi_threshold:
                accepted = True
                break

        if not accepted:
            # Use the best/last attempt anyway, because an infinite loop would be
            # a deeply stupid way to spend A100 time.
            pass

        if placement_mode == "mi_shift":
            canny_used_np = apply_coarse_shift_to_fullres(
                canny_a_np,
                dx_coarse=last_info["best_shift_dx"],
                dy_coarse=last_info["best_shift_dy"],
                coarse_size=64,
            )
        elif placement_mode == "none":
            canny_used_np = canny_a_np
        else:
            raise ValueError(f"Unknown placement_mode: {placement_mode}")

        caption_a = str(meta_a.get("caption", "a high quality image")).strip()
        caption_b = str(meta_b.get("caption", "a high quality image")).strip()
        if len(caption_a) == 0:
            caption_a = "a high quality image"
        if len(caption_b) == 0:
            caption_b = "a high quality image"

        prompt = f"{caption_a}. {caption_b}"

        pixel_values.append(load_rgb_tensor(image_path_b, resolution, device, dtype))
        canny_controls.append(load_control_rgb_tensor_from_gray(canny_used_np, resolution, device, dtype))
        depth_controls.append(load_control_rgb_tensor_from_gray(depth_b_np, resolution, device, dtype))

        canny_gray = torch.from_numpy(canny_used_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        depth_gray = torch.from_numpy(depth_b_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
        canny_gray_tensors.append(canny_gray.to(device=device, dtype=dtype))
        depth_gray_tensors.append(depth_gray.to(device=device, dtype=dtype))

        prompts.append(prompt)
        pair_infos.append({
            "idx_a": idx_a,
            "idx_b": idx_b,
            "image_id_a": meta_a.get("image_id", idx_a),
            "image_id_b": meta_b.get("image_id", idx_b),
            "accepted": accepted,
            **last_info,
        })

    return {
        "pixel_values": torch.cat(pixel_values, dim=0),
        "canny": torch.cat(canny_controls, dim=0),
        "depth": torch.cat(depth_controls, dim=0),
        "canny_gray": torch.cat(canny_gray_tensors, dim=0),
        "depth_gray": torch.cat(depth_gray_tensors, dim=0),
        "prompts": prompts,
        "pair_infos": pair_infos,
    }



# CNN residual fusion gate
class SingleResidualCNNGate(nn.Module):
    def __init__(self, channels, hidden_channels=None, init_strength_bias=2.0):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = min(max(channels // 2, 32), 256)

        groups = 8
        while hidden_channels % groups != 0 and groups > 1:
            groups -= 1

        self.net = nn.Sequential(
            nn.Conv2d(2 * channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden_channels),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 3, kernel_size=1),
        )

        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[2] = init_strength_bias

        self.latest = None

    def forward(self, r_canny, r_depth):
        x = torch.cat([r_canny, r_depth], dim=1)
        out = self.net(x)

        alpha_logits = out[:, 0:2]
        strength_logit = out[:, 2:3]

        alpha = torch.softmax(alpha_logits, dim=1)
        strength = torch.sigmoid(strength_logit)

        w_canny = alpha[:, 0:1]
        w_depth = alpha[:, 1:2]

        fused = strength * (w_canny * r_canny + w_depth * r_depth)

        self.latest = {
            "alpha": alpha,
            "strength": strength,
            "canny_mean": w_canny.detach().float().mean().item(),
            "depth_mean": w_depth.detach().float().mean().item(),
            "strength_mean": strength.detach().float().mean().item(),
        }

        return fused


class FrozenExpertCNNFusionGate(nn.Module):
    def __init__(self, init_strength_bias=2.0):
        super().__init__()
        self.down_gates = nn.ModuleList()
        self.mid_gate = None
        self.initialized = False
        self.init_strength_bias = init_strength_bias

    def initialize_from_residuals(self, down_residuals, mid_residual):
        if self.initialized:
            return

        self.down_gates = nn.ModuleList([
            SingleResidualCNNGate(
                channels=r.shape[1],
                init_strength_bias=self.init_strength_bias,
            )
            for r in down_residuals
        ])

        self.mid_gate = SingleResidualCNNGate(
            channels=mid_residual.shape[1],
            init_strength_bias=self.init_strength_bias,
        )

        self.initialized = True

    def forward(self, canny_down, depth_down, canny_mid, depth_mid):
        if not self.initialized:
            self.initialize_from_residuals(canny_down, canny_mid)

        fused_down = []
        for r_c, r_d, g in zip(canny_down, depth_down, self.down_gates):
            fused_down.append(g(r_c, r_d))

        fused_mid = self.mid_gate(canny_mid, depth_mid)
        return fused_down, fused_mid

    def gate_stats(self):
        stats = {}
        for i, g in enumerate(self.down_gates):
            if g.latest is not None:
                stats[f"down_{i}"] = {
                    "canny_mean": g.latest["canny_mean"],
                    "depth_mean": g.latest["depth_mean"],
                    "strength_mean": g.latest["strength_mean"],
                }

        if self.mid_gate is not None and self.mid_gate.latest is not None:
            stats["mid"] = {
                "canny_mean": self.mid_gate.latest["canny_mean"],
                "depth_mean": self.mid_gate.latest["depth_mean"],
                "strength_mean": self.mid_gate.latest["strength_mean"],
            }

        return stats


def load_gate_checkpoint_after_init(gate, gate_checkpoint_path, map_location="cpu"):
    ckpt = torch.load(gate_checkpoint_path, map_location=map_location)
    state = ckpt["gate_state_dict"]
    missing, unexpected = gate.load_state_dict(state, strict=False)
    print("loaded gate:", gate_checkpoint_path)
    print("missing:", len(missing), "unexpected:", len(unexpected))


@torch.no_grad()
def encode_prompts(tokenizer, text_encoder, prompts, device):
    tokens = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    )

    input_ids = tokens.input_ids.to(device)
    attention_mask = tokens.attention_mask.to(device) if "attention_mask" in tokens else None

    return text_encoder(input_ids, attention_mask=attention_mask)[0]


def pred_x0_from_eps(noisy_latents, eps_pred, timesteps, noise_scheduler):
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(
        device=noisy_latents.device,
        dtype=noisy_latents.dtype,
    )

    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
    sqrt_alpha_t = torch.sqrt(alpha_t)
    sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

    x0 = (noisy_latents - sqrt_one_minus_alpha_t * eps_pred) / sqrt_alpha_t
    return x0


def decode_latents_to_image(vae, latents):
    latents = latents / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image / 2.0 + 0.5).clamp(0.0, 1.0)
    return image


def rgb_to_gray(x):
    # x: [B,3,H,W] in [0,1]
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def sobel_mag(x):
    # x: [B,1,H,W]
    x = x.float()
    kx = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    ky = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)

    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    mag = mag / (mag.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return mag


def silent_gate_loss(gate, canny_gray):
    """
    Penalize high Canny gate weight where source Canny is locally silent.
    Uses each gate's alpha map and resized Canny activity.
    """
    losses = []

    module = gate.module if hasattr(gate, "module") else gate

    for g in list(module.down_gates) + ([module.mid_gate] if module.mid_gate is not None else []):
        if g is None or g.latest is None:
            continue

        alpha = g.latest["alpha"]
        w_canny = alpha[:, 0:1].float()

        canny_resized = F.interpolate(
            canny_gray.float(),
            size=w_canny.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # local activity-ish. Keep it simple and differentiability is not needed through canny.
        silent = (1.0 - canny_resized).clamp(0.0, 1.0)
        losses.append((w_canny * silent).mean())

    if len(losses) == 0:
        return torch.tensor(0.0, device=canny_gray.device)

    return torch.stack(losses).mean()


def flatten_grads(grads, params):
    flats = []
    for g, p in zip(grads, params):
        if g is None:
            flats.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            flats.append(g.detach().float().reshape(-1))
    return torch.cat(flats, dim=0)


def project_simplex(v):
    """
    Euclidean projection onto simplex {x >= 0, sum x = 1}.
    """
    if v.numel() == 1:
        return torch.ones_like(v)

    u, _ = torch.sort(v, descending=True)
    cssv = torch.cumsum(u, dim=0) - 1
    ind = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = torch.clamp(v - theta, min=0)
    return w


def solve_mgda_alphas(flat_grads, iters=50, lr=0.1):
    """
    Minimize ||G^T alpha||^2 over simplex.
    flat_grads: list of [P] tensors.
    Returns alpha [K].
    """
    k = len(flat_grads)
    if k == 1:
        return torch.ones(1, device=flat_grads[0].device)

    G = torch.stack(flat_grads, dim=0)  # [K,P]
    Q = G @ G.t()                       # [K,K]

    alpha = torch.ones(k, device=G.device, dtype=torch.float32) / k

    # Scale LR somewhat sanely by spectral-ish size.
    q_norm = torch.linalg.matrix_norm(Q).detach().clamp(min=1.0)
    step = lr / q_norm

    for _ in range(iters):
        grad = 2.0 * (Q @ alpha)
        alpha = project_simplex(alpha - step * grad)

    return alpha.detach()


def mgda_weights(named_losses, params):
    active = []
    flat_grads = []

    for name, loss in named_losses:
        if loss is None:
            continue
        if not torch.isfinite(loss.detach()):
            continue

        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        flat = flatten_grads(grads, params)

        if torch.isfinite(flat).all() and flat.abs().sum() > 0:
            active.append((name, loss))
            flat_grads.append(flat)

    if len(active) == 0:
        raise RuntimeError("No active losses for MGDA.")

    alphas = solve_mgda_alphas(flat_grads)
    alpha_map = {name: float(alpha.item()) for alpha, (name, _) in zip(alphas, active)}

    total = sum(alpha.to(loss.device, loss.dtype) * loss for alpha, (_, loss) in zip(alphas, active))
    return total, alpha_map, active


def save_checkpoint(accelerator, gate, optimizer, output_dir, step, args, logs):
    if not accelerator.is_main_process:
        return

    output_dir = Path(output_dir)
    ckpt_dir = output_dir / f"checkpoint_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    unwrapped_gate = accelerator.unwrap_model(gate)

    torch.save(
        {
            "step": step,
            "gate_state_dict": unwrapped_gate.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "initialized": unwrapped_gate.initialized,
        },
        ckpt_dir / "gate.pt",
    )

    with open(ckpt_dir / "phase2_gate_logs.json", "w") as f:
        json.dump(logs, f, indent=2)

    print(f"saved: {ckpt_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--base_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--canny_controlnet", type=str, default="lllyasviel/control_v11p_sd15_canny")
    parser.add_argument("--depth_controlnet", type=str, default="lllyasviel/control_v11f1p_sd15_depth")

    parser.add_argument("--gate_checkpoint_path", type=str, required=True)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=12500)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=10)

    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--lambda_mse", type=float, default=0.1)
    parser.add_argument("--lambda_edge", type=float, default=1.0)
    parser.add_argument("--lambda_depth", type=float, default=1.0)
    parser.add_argument("--lambda_silent", type=float, default=0.1)

    parser.add_argument("--min_timestep", type=int, default=50)
    parser.add_argument("--max_timestep", type=int, default=650)

    parser.add_argument("--mi_threshold", type=float, default=0.03)
    parser.add_argument("--max_pair_attempts", type=int, default=25)
    parser.add_argument("--placement_mode", type=str, default="mi_shift", choices=["mi_shift", "none"])

    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--init_strength_bias", type=float, default=2.0)

    args = parser.parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=None if args.mixed_precision == "no" else args.mixed_precision,
    )

    device = accelerator.device

    if args.seed is not None:
        seed = args.seed + accelerator.process_index * 10000
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if args.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        weight_dtype = torch.float16
    else:
        weight_dtype = torch.float32

    if accelerator.is_main_process:
        print("device:", device)
        print("weight_dtype:", weight_dtype)
        print("num_processes:", accelerator.num_processes)
        print("output_dir:", args.output_dir)

    dataset = ManifestDataset(args.data_dir)

    if accelerator.is_main_process:
        print("dataset size:", len(dataset))

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        subfolder="tokenizer",
        use_fast=False,
    )

    text_encoder = CLIPTextModel.from_pretrained(
        args.base_model,
        subfolder="text_encoder",
        torch_dtype=weight_dtype,
    ).to(device)

    # Keep VAE and U-Net in fp32 because gradients flow through the
    # frozen U-Net/VAE decode path back into the trainable gate.
    vae = AutoencoderKL.from_pretrained(
        args.base_model,
        subfolder="vae",
        torch_dtype=torch.float32,
    ).to(device)

    unet = UNet2DConditionModel.from_pretrained(
        args.base_model,
        subfolder="unet",
        torch_dtype=torch.float32,
    ).to(device)

    canny_controlnet = ControlNetModel.from_pretrained(
        args.canny_controlnet,
        torch_dtype=torch.float32,
    ).to(device)

    depth_controlnet = ControlNetModel.from_pretrained(
        args.depth_controlnet,
        torch_dtype=torch.float32,
    ).to(device)

    noise_scheduler = DDPMScheduler.from_pretrained(
        args.base_model,
        subfolder="scheduler",
    )

    for model in [text_encoder, vae, unet, canny_controlnet, depth_controlnet]:
        model.requires_grad_(False)
        model.eval()

    gate = FrozenExpertCNNFusionGate(
        init_strength_bias=args.init_strength_bias,
    ).to(device)

    # Warmup to initialize lazy gate modules.
    warmup_batch = build_phase2_batch(
        dataset=dataset,
        batch_size=1,
        resolution=args.resolution,
        device=device,
        dtype=weight_dtype,
        mi_threshold=args.mi_threshold,
        max_pair_attempts=args.max_pair_attempts,
        placement_mode=args.placement_mode,
        seed_base=args.seed + accelerator.process_index * 1000,
    )

    with torch.no_grad():
        pixel_values = warmup_batch["pixel_values"].to(device=device, dtype=torch.float32)
        canny = warmup_batch["canny"].to(device=device, dtype=weight_dtype)
        depth = warmup_batch["depth"].to(device=device, dtype=weight_dtype)
        prompts = warmup_batch["prompts"]

        text_embeds = encode_prompts(tokenizer, text_encoder, prompts, device)
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * vae.config.scaling_factor

        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            args.min_timestep,
            args.max_timestep + 1,
            (latents.shape[0],),
            device=device,
        ).long()

        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

        canny_down, canny_mid = canny_controlnet(
            noisy_latents.float(),
            timesteps,
            encoder_hidden_states=text_embeds.float(),
            controlnet_cond=canny.float(),
            return_dict=False,
        )

        depth_down, depth_mid = depth_controlnet(
            noisy_latents.float(),
            timesteps,
            encoder_hidden_states=text_embeds.float(),
            controlnet_cond=depth.float(),
            return_dict=False,
        )

    gate.initialize_from_residuals(canny_down, canny_mid)
    # Train the gate in fp32 for stable gradients through the frozen U-Net.
    gate.to(device=device, dtype=torch.float32)

    load_gate_checkpoint_after_init(
        gate,
        gate_checkpoint_path=args.gate_checkpoint_path,
        map_location="cpu",
    )

    trainable_params = sum(p.numel() for p in gate.parameters() if p.requires_grad)

    if accelerator.is_main_process:
        print("trainable gate params:", trainable_params)
        print("num residual gates:", len(gate.down_gates), "+ mid")

    optimizer = torch.optim.AdamW(
        gate.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    gate, optimizer = accelerator.prepare(gate, optimizer)

    logs = []
    global_step = 0

    progress = tqdm(
        range(args.max_steps),
        disable=not accelerator.is_main_process,
        desc="phase2-frozen-expert-gate-mgda",
    )

    while global_step < args.max_steps:
        with accelerator.accumulate(gate):
            batch = build_phase2_batch(
                dataset=dataset,
                batch_size=args.train_batch_size,
                resolution=args.resolution,
                device=device,
                dtype=weight_dtype,
                mi_threshold=args.mi_threshold,
                max_pair_attempts=args.max_pair_attempts,
                placement_mode=args.placement_mode,
                seed_base=args.seed + global_step * 10000 + accelerator.process_index * 1000,
            )

            pixel_values = batch["pixel_values"].to(device=device, dtype=torch.float32)
            canny = batch["canny"].to(device=device, dtype=weight_dtype)
            depth = batch["depth"].to(device=device, dtype=weight_dtype)
            canny_gray = batch["canny_gray"].to(device=device, dtype=weight_dtype)
            depth_gray = batch["depth_gray"].to(device=device, dtype=weight_dtype)
            prompts = batch["prompts"]

            with torch.no_grad():
                text_embeds = encode_prompts(tokenizer, text_encoder, prompts, device)

                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)

                bsz = latents.shape[0]
                timesteps = torch.randint(
                    args.min_timestep,
                    args.max_timestep + 1,
                    (bsz,),
                    device=device,
                ).long()

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                canny_down, canny_mid = canny_controlnet(
                    noisy_latents.float(),
                    timesteps,
                    encoder_hidden_states=text_embeds.float(),
                    controlnet_cond=canny.float(),
                    return_dict=False,
                )

                depth_down, depth_mid = depth_controlnet(
                    noisy_latents.float(),
                    timesteps,
                    encoder_hidden_states=text_embeds.float(),
                    controlnet_cond=depth.float(),
                    return_dict=False,
                )

            # ControlNets may run in bf16, but the gate/U-Net path is fp32.
            canny_down = [r.float() for r in canny_down]
            depth_down = [r.float() for r in depth_down]
            canny_mid = canny_mid.float()
            depth_mid = depth_mid.float()

            fused_down, fused_mid = gate(
                canny_down,
                depth_down,
                canny_mid,
                depth_mid,
            )

            fused_down = [r.float() for r in fused_down]
            fused_mid = fused_mid.float()

            # Frozen U-Net, but not under no_grad, because gradients must flow
            # from loss -> U-Net residual inputs -> gate.
            noise_pred = unet(
                noisy_latents.float(),
                timesteps,
                encoder_hidden_states=text_embeds.float(),
                down_block_additional_residuals=fused_down,
                mid_block_additional_residual=fused_mid,
            ).sample

            loss_mse = F.mse_loss(noise_pred.float(), noise.float())

            # Predicted x0 auxiliary structural losses.
            x0_pred = pred_x0_from_eps(
                noisy_latents=noisy_latents,
                eps_pred=noise_pred,
                timesteps=timesteps,
                noise_scheduler=noise_scheduler,
            )

            decoded = decode_latents_to_image(vae, x0_pred)
            decoded_gray = rgb_to_gray(decoded)

            decoded_edges = sobel_mag(decoded_gray)
            target_canny = F.interpolate(
                canny_gray.float(),
                size=decoded_edges.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            loss_edge = F.l1_loss(decoded_edges.float(), target_canny.float())

            depth_boundary = sobel_mag(depth_gray)
            depth_boundary = F.interpolate(
                depth_boundary.float(),
                size=decoded_edges.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            loss_depth = F.l1_loss(decoded_edges.float(), depth_boundary.float())

            loss_silent = silent_gate_loss(gate, canny_gray)

            named_losses = [
                ("mse", args.lambda_mse * loss_mse),
                ("edge", args.lambda_edge * loss_edge),
                ("depth", args.lambda_depth * loss_depth),
                ("silent", args.lambda_silent * loss_silent),
            ]

            params = [p for p in gate.parameters() if p.requires_grad]
            total_loss, alpha_map, active_losses = mgda_weights(named_losses, params)

            accelerator.backward(total_loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(gate.parameters(), args.max_grad_norm)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            global_step += 1
            progress.update(1)

            if accelerator.is_main_process:
                unwrapped_gate = accelerator.unwrap_model(gate)
                stats = unwrapped_gate.gate_stats()

                accepted_rate = float(np.mean([1.0 if x["accepted"] else 0.0 for x in batch["pair_infos"]]))
                avg_mi = float(np.mean([x["compatibility_score"] for x in batch["pair_infos"]]))

                row = {
                    "step": global_step,
                    "total_loss": float(total_loss.detach().float().cpu()),
                    "loss_mse": float(loss_mse.detach().float().cpu()),
                    "loss_edge": float(loss_edge.detach().float().cpu()),
                    "loss_depth": float(loss_depth.detach().float().cpu()),
                    "loss_silent": float(loss_silent.detach().float().cpu()),
                    "mgda_alphas": alpha_map,
                    "accepted_rate": accepted_rate,
                    "avg_mi_lift": avg_mi,
                    "gate_stats": stats,
                }

                logs.append(row)

                if global_step % args.log_every == 0:
                    mid = stats.get("mid", {})
                    progress.set_postfix({
                        "loss": f"{row['total_loss']:.4f}",
                        "mse": f"{row['loss_mse']:.4f}",
                        "edge": f"{row['loss_edge']:.4f}",
                        "depth": f"{row['loss_depth']:.4f}",
                        "silent": f"{row['loss_silent']:.4f}",
                        "mi": f"{avg_mi:.3f}",
                        "mid_c": f"{mid.get('canny_mean', 0):.2f}",
                        "mid_d": f"{mid.get('depth_mean', 0):.2f}",
                        "mid_s": f"{mid.get('strength_mean', 0):.2f}",
                    })

            if global_step % args.save_every == 0:
                accelerator.wait_for_everyone()
                save_checkpoint(
                    accelerator=accelerator,
                    gate=gate,
                    optimizer=optimizer,
                    output_dir=args.output_dir,
                    step=global_step,
                    args=args,
                    logs=logs,
                )

    accelerator.wait_for_everyone()

    save_checkpoint(
        accelerator=accelerator,
        gate=gate,
        optimizer=optimizer,
        output_dir=args.output_dir,
        step=global_step,
        args=args,
        logs=logs,
    )

    if accelerator.is_main_process:
        final_dir = Path(args.output_dir) / "final"
        final_dir.mkdir(parents=True, exist_ok=True)

        unwrapped_gate = accelerator.unwrap_model(gate)

        torch.save(
            {
                "step": global_step,
                "gate_state_dict": unwrapped_gate.state_dict(),
                "args": vars(args),
                "initialized": unwrapped_gate.initialized,
            },
            final_dir / "gate.pt",
        )

        with open(final_dir / "phase2_gate_logs.json", "w") as f:
            json.dump(logs, f, indent=2)

        print("saved final:", final_dir)


if __name__ == "__main__":
    main()
