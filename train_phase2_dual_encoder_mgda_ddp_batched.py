import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
from transformers import AutoTokenizer, CLIPTextModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.option_c_condition_embedding import OptionCConditionEmbedding


def load_rgb_tensor(path, resolution, device, dtype):
    arr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError(f"Could not read RGB image: {path}")

    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    arr = cv2.resize(arr, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    arr = arr.astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0

    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return x.to(device=device, dtype=dtype)


def load_gray_np(path, resolution):
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError(f"Could not read grayscale image: {path}")

    arr = cv2.resize(arr, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    return arr.astype(np.float32) / 255.0


def gray_np_to_tensor(arr, device, dtype):
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device=device, dtype=dtype)


def find_weight_file(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)

    candidates = [
        checkpoint_dir / "diffusion_pytorch_model.safetensors",
        checkpoint_dir / "pytorch_model.bin",
    ]

    for c in candidates:
        if c.exists():
            return c

    safes = list(checkpoint_dir.rglob("*.safetensors"))
    bins = list(checkpoint_dir.rglob("*.bin"))

    if safes:
        return safes[0]
    if bins:
        return bins[0]

    raise FileNotFoundError(f"No .safetensors or .bin file found under {checkpoint_dir}")


def mi_normalize01(x, eps=1e-8):
    x = np.asarray(x).astype(np.float32)
    x = x - x.min()
    return x / (x.max() + eps)


def mi_coarse_map(x, size=64, blur=15):
    x = mi_normalize01(x)

    if blur % 2 == 0:
        blur += 1

    x = cv2.GaussianBlur(x, (blur, blur), 0)
    x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
    return mi_normalize01(x)


def mi_depth_boundary_map(depth):
    d = depth.astype(np.float32)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return mi_normalize01(mag)


def mi_histogram_mi(x, y, bins=16, eps=1e-12):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    hist_2d, _, _ = np.histogram2d(
        x,
        y,
        bins=bins,
        range=[[0, 1], [0, 1]],
    )

    pxy = hist_2d / (hist_2d.sum() + eps)
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    denom = px @ py

    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log((pxy[mask] + eps) / (denom[mask] + eps))))


def mi_shift_map_zero(x, dx, dy):
    H, W = x.shape
    out = np.zeros_like(x)

    src_x0 = max(0, -dx)
    src_x1 = min(W, W - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(W, W + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(H, H - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(H, H + dy)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return out

    out[dst_y0:dst_y1, dst_x0:dst_x1] = x[src_y0:src_y1, src_x0:src_x1]
    return out


def mi_best_shift_mi(x, y, max_shift=16, step=2, bins=16):
    best_mi = -1e9
    best_shifted = x
    best_dx = 0
    best_dy = 0

    for dy in range(-max_shift, max_shift + 1, step):
        for dx in range(-max_shift, max_shift + 1, step):
            shifted = mi_shift_map_zero(x, dx=dx, dy=dy)
            score = mi_histogram_mi(shifted, y, bins=bins)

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


def mi_active_regional_mi(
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

    H, W = x.shape
    scores = []
    weights = []

    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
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
                weight = np.sqrt((mass_x + 1e-8) * (mass_y + 1e-8))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            if not active:
                continue

            score = mi_histogram_mi(px, py, bins=bins)
            scores.append(score)
            weights.append(weight)

    if len(scores) == 0:
        return {
            "weighted_mean": 0.0,
            "num_patches": 0,
        }

    scores = np.array(scores, dtype=np.float32)
    weights = np.array(weights, dtype=np.float32)

    return {
        "weighted_mean": float(np.sum(scores * weights) / (np.sum(weights) + 1e-8)),
        "num_patches": int(len(scores)),
    }


def mi_shuffle_map(x, seed):
    rng = np.random.default_rng(seed)
    flat = x.reshape(-1).copy()
    rng.shuffle(flat)
    return flat.reshape(x.shape)


def compute_pair_mi_lift_score(
    canny_a_np,
    depth_b_np,
    seed=123,
    coarse_size=64,
    blur=15,
    max_shift=16,
    shift_step=2,
    bins_global=16,
    bins_regional=8,
    patch_size=8,
    stride=4,
    active_threshold=0.03,
):
    """
    Pair compatibility score:

        active-weighted regional MI after best shift
        -
        active-weighted regional MI against shuffled depth boundary
    """
    depth_boundary = mi_depth_boundary_map(depth_b_np)

    canny_c = mi_coarse_map(canny_a_np, size=coarse_size, blur=blur)
    depth_c = mi_coarse_map(depth_boundary, size=coarse_size, blur=blur)

    best = mi_best_shift_mi(
        canny_c,
        depth_c,
        max_shift=max_shift,
        step=shift_step,
        bins=bins_global,
    )

    shifted_canny = best["shifted"]

    real = mi_active_regional_mi(
        shifted_canny,
        depth_c,
        patch_size=patch_size,
        stride=stride,
        bins=bins_regional,
        active_threshold=active_threshold,
        mode="union_weighted",
    )

    depth_shuf = mi_shuffle_map(depth_c, seed=seed)

    shuffled = mi_active_regional_mi(
        shifted_canny,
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
        "real_weighted_mi": float(real["weighted_mean"]),
        "shuffled_weighted_mi": float(shuffled["weighted_mean"]),
        "num_active_patches": int(real["num_patches"]),
        "best_shift_dx": int(best["dx"]),
        "best_shift_dy": int(best["dy"]),
        "best_shift_mi": float(best["mi"]),
    }


def load_mi_threshold_from_json(path, key="q50"):
    with open(path, "r") as f:
        data = json.load(f)
    return float(data["compatibility_score"][key])



def bbox_from_edge_map(edge, threshold=0.05):
    ys, xs = np.where(edge > threshold)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def shift_fullres_map_zero(x, dx, dy):
    H, W = x.shape
    out = np.zeros_like(x)

    src_x0 = max(0, -dx)
    src_x1 = min(W, W - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(W, W + dx)

    src_y0 = max(0, -dy)
    src_y1 = min(H, H - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(H, H + dy)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return out

    out[dst_y0:dst_y1, dst_x0:dst_x1] = x[src_y0:src_y1, src_x0:src_x1]
    return out


def random_crop_place_source_canny(
    canny_np,
    resolution,
    min_scale=0.45,
    max_scale=0.85,
):
    bbox = bbox_from_edge_map(canny_np)
    if bbox is None:
        return np.zeros((resolution, resolution), dtype=np.float32)

    x0, y0, x1, y1 = bbox
    crop = canny_np[y0:y1, x0:x1]

    h, w = crop.shape
    if h < 4 or w < 4:
        return canny_np.copy()

    canvas = np.zeros((resolution, resolution), dtype=np.float32)

    target_h = int(random.uniform(min_scale, max_scale) * resolution)
    target_h = max(8, min(target_h, resolution))

    aspect = w / max(h, 1)
    target_w = int(target_h * aspect)

    if target_w > resolution:
        target_w = resolution
        target_h = int(target_w / max(aspect, 1e-6))

    target_w = max(8, min(target_w, resolution))
    target_h = max(8, min(target_h, resolution))

    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

    max_x = max(resolution - target_w, 0)
    max_y = max(resolution - target_h, 0)

    px = random.randint(0, max_x) if max_x > 0 else 0
    py = random.randint(0, max_y) if max_y > 0 else 0

    canvas[py:py + target_h, px:px + target_w] = np.maximum(
        canvas[py:py + target_h, px:px + target_w],
        resized,
    )

    return canvas


def place_source_canny_on_canvas(
    canny_np,
    resolution,
    placement_mode="mi_shift",
    pair_score_info=None,
    coarse_size=64,
    min_scale=0.45,
    max_scale=0.85,
):
    """
    placement_mode:
      original     : use Canny(A) as-is
      random_crop  : crop source edge bbox and randomly paste onto canvas
      mi_shift     : shift full-res Canny according to best coarse MI shift
    """
    if placement_mode == "original":
        return canny_np.copy()

    if placement_mode == "random_crop":
        return random_crop_place_source_canny(
            canny_np,
            resolution=resolution,
            min_scale=min_scale,
            max_scale=max_scale,
        )

    if placement_mode == "mi_shift":
        if pair_score_info is None:
            return canny_np.copy()

        scale = resolution / float(coarse_size)

        dx = int(round(pair_score_info.get("best_shift_dx", 0) * scale))
        dy = int(round(pair_score_info.get("best_shift_dy", 0) * scale))

        return shift_fullres_map_zero(canny_np, dx=dx, dy=dy)

    raise ValueError(f"Unknown placement_mode: {placement_mode}")


def make_phase2_control_from_arrays(
    canny_a_np,
    depth_b_np,
    resolution,
    device,
    dtype,
    placement_mode="mi_shift",
    pair_score_info=None,
    coarse_size=64,
    min_scale=0.45,
    max_scale=0.85,
):
    placed_canny = place_source_canny_on_canvas(
        canny_np=canny_a_np,
        resolution=resolution,
        placement_mode=placement_mode,
        pair_score_info=pair_score_info,
        coarse_size=coarse_size,
        min_scale=min_scale,
        max_scale=max_scale,
    )

    canny_t = gray_np_to_tensor(placed_canny, device, dtype)
    depth_t = gray_np_to_tensor(depth_b_np, device, dtype)

    control = torch.cat([canny_t, depth_t], dim=1)
    return control, canny_t, depth_t


def load_phase1_controlnet(model_id, checkpoint_dir, device, dtype, num_heads=4):
    print("Loading base U-Net for ControlNet initialization...")
    unet_for_init = UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
    )

    print("Creating ControlNetModel.from_unet(...)")
    controlnet = ControlNetModel.from_unet(unet_for_init)

    print("Replacing condition embedding with OptionCConditionEmbedding...")
    controlnet.controlnet_cond_embedding = OptionCConditionEmbedding(
        conditioning_embedding_channels=unet_for_init.config.block_out_channels[0],
        pyramid_channels=(64, 128, 320, 320),
        num_heads=num_heads,
    )

    del unet_for_init

    weight_file = find_weight_file(checkpoint_dir)
    print("Loading Phase 1 checkpoint:", weight_file)

    if str(weight_file).endswith(".safetensors"):
        state = load_file(str(weight_file), device="cpu")
    else:
        state = torch.load(weight_file, map_location="cpu")

    missing, unexpected = controlnet.load_state_dict(state, strict=False)

    print("missing keys:", len(missing))
    print("unexpected keys:", len(unexpected))

    if missing:
        print("first missing:", missing[:10])
    if unexpected:
        print("first unexpected:", unexpected[:10])

    controlnet.to(device=device, dtype=dtype)
    return controlnet


@torch.no_grad()
def encode_prompt(tokenizer, text_encoder, prompt, device, dtype):
    if isinstance(prompt, str):
        prompts = [prompt]
    else:
        prompts = list(prompt)

    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    input_ids = text_inputs.input_ids.to(device)
    embeds = text_encoder(input_ids)[0]
    return embeds.to(dtype=dtype)


def rgb_to_gray01(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def sobel_mag(x):
    kx = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)

    ky = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)

    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)

    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def normalize_per_sample(x, eps=1e-8):
    b = x.shape[0]
    flat = x.view(b, -1)
    mn = flat.min(dim=1)[0].view(b, 1, 1, 1)
    mx = flat.max(dim=1)[0].view(b, 1, 1, 1)
    return (x - mn) / (mx - mn + eps)


def edge_loss_from_generated(x_hat_01, source_canny):
    gray = rgb_to_gray01(x_hat_01)
    edges = normalize_per_sample(sobel_mag(gray))
    return F.l1_loss(edges, source_canny)


def depth_boundary_loss_from_generated(x_hat_01, target_depth):
    gray = rgb_to_gray01(x_hat_01)
    gen_edges = normalize_per_sample(sobel_mag(gray))
    depth_edges = normalize_per_sample(sobel_mag(target_depth))
    return F.l1_loss(gen_edges, depth_edges)


def silent_gate_loss(controlnet, source_canny, threshold=0.02, max_canny_weight=0.65):
    emb = controlnet.controlnet_cond_embedding

    if not hasattr(emb, "latest_gate_info"):
        return source_canny.new_tensor(0.0)

    gate_info = emb.latest_gate_info

    if gate_info is None or len(gate_info) == 0:
        return source_canny.new_tensor(0.0)

    density = F.avg_pool2d(source_canny, kernel_size=31, stride=1, padding=15)
    silent = (density < threshold).float()

    losses = []

    for _, info in gate_info.items():
        if not isinstance(info, dict):
            continue

        alpha = info.get("alpha", None)

        if alpha is None:
            continue

        if alpha.ndim != 4 or alpha.shape[1] < 2:
            continue

        canny_alpha = alpha[:, 0:1].to(device=source_canny.device, dtype=source_canny.dtype)

        if not canny_alpha.requires_grad:
            continue

        silent_s = F.interpolate(silent, size=canny_alpha.shape[-2:], mode="nearest")
        loss = (silent_s * F.relu(canny_alpha - max_canny_weight).pow(2)).mean()
        losses.append(loss)

    if not losses:
        return source_canny.new_tensor(0.0)

    return sum(losses) / len(losses)


def predict_x0_from_noise(noisy_latents, noise_pred, timesteps, scheduler):
    alphas_cumprod = scheduler.alphas_cumprod.to(
        device=noisy_latents.device,
        dtype=noisy_latents.dtype,
    )

    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
    beta_t = 1.0 - alpha_t

    pred_x0 = (noisy_latents - beta_t.sqrt() * noise_pred) / alpha_t.sqrt()
    return pred_x0


def decode_latents_differentiable(vae, latents):
    latents = latents / vae.config.scaling_factor
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    return image


def get_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def flatten_grads(grads, params):
    chunks = []

    for g, p in zip(grads, params):
        if g is None:
            chunks.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1))
        else:
            chunks.append(g.detach().float().reshape(-1))

    return torch.cat(chunks)


def project_to_simplex(v):
    u, _ = torch.sort(v, descending=True)
    cssv = torch.cumsum(u, dim=0) - 1
    ind = torch.arange(1, v.numel() + 1, device=v.device, dtype=v.dtype)

    cond = u - cssv / ind > 0

    if not torch.any(cond):
        return torch.ones_like(v) / v.numel()

    rho = torch.nonzero(cond, as_tuple=False)[-1].item()
    theta = cssv[rho] / (rho + 1.0)
    w = torch.clamp(v - theta, min=0)

    return w / (w.sum() + 1e-12)


def solve_mgda_weights(flat_grads, steps=60, lr=0.1):
    k = len(flat_grads)

    if k == 1:
        return torch.ones(1, device=flat_grads[0].device, dtype=torch.float32)

    G = torch.stack(flat_grads, dim=0).float()
    alpha = torch.ones(k, device=G.device, dtype=torch.float32) / k

    for _ in range(steps):
        combo = alpha @ G
        grad_alpha = 2.0 * (G @ combo)
        alpha = alpha - lr * grad_alpha
        alpha = project_to_simplex(alpha)

    return alpha.detach()


def mgda_weights(named_losses, params):
    """
    named_losses: list of (name, loss)
    Only losses that require gradients are used.
    """
    active = []

    for name, loss in named_losses:
        if loss is None:
            continue

        if not torch.is_tensor(loss):
            continue

        if not loss.requires_grad:
            continue

        active.append((name, loss))

    if len(active) == 0:
        raise RuntimeError("No active differentiable losses for MGDA.")

    flat_grads = []

    for _, loss in active:
        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        flat_grads.append(flatten_grads(grads, params))

    alphas = solve_mgda_weights(flat_grads)

    alpha_map = {name: 0.0 for name, _ in named_losses}

    for alpha, (name, _) in zip(alphas, active):
        alpha_map[name] = float(alpha.detach().cpu())

    return alphas, active, alpha_map


def set_trainable_params(controlnet, train_scope, verbose=True):
    for p in controlnet.parameters():
        p.requires_grad_(False)

    if train_scope == "cond_embedding":
        for p in controlnet.controlnet_cond_embedding.parameters():
            p.requires_grad_(True)

    elif train_scope == "fusion_only":
        keywords = [
            "fuse",
            "gate",
            "strength",
            "attn",
            "attention",
            "refine",
            "top",
            "lateral",
            "proj",
            "merge",
        ]

        enabled = 0

        for name, p in controlnet.controlnet_cond_embedding.named_parameters():
            if any(k in name.lower() for k in keywords):
                p.requires_grad_(True)
                enabled += p.numel()

        if enabled == 0:
            print("WARNING: fusion_only enabled zero params. Falling back to cond_embedding.")
            for p in controlnet.controlnet_cond_embedding.parameters():
                p.requires_grad_(True)

    else:
        raise ValueError(f"Unknown train_scope: {train_scope}")

    trainable = sum(p.numel() for p in controlnet.parameters() if p.requires_grad)
    total = sum(p.numel() for p in controlnet.parameters())

    if verbose:
        print(f"trainable params: {trainable:,} / {total:,}")

        print("Trainable parameter names:")
        for name, p in controlnet.named_parameters():
            if p.requires_grad:
                print("  ", name, tuple(p.shape))


def sample_cross_pair_with_mi_filter(
    items,
    resolution,
    mi_threshold,
    max_pair_attempts,
    seed,
    step,
):
    last = None

    for attempt in range(1, max_pair_attempts + 1):
        idx_a = random.randrange(len(items))
        idx_b = random.randrange(len(items))

        while idx_b == idx_a:
            idx_b = random.randrange(len(items))

        with open(items[idx_a], "r") as f:
            meta_a = json.load(f)

        with open(items[idx_b], "r") as f:
            meta_b = json.load(f)

        canny_a_np = load_gray_np(meta_a["canny"], resolution)
        depth_b_np = load_gray_np(meta_b["depth"], resolution)

        if mi_threshold is None:
            pair_score_info = {
                "compatibility_score": None,
                "accepted_attempt": attempt,
                "best_shift_dx": 0,
                "best_shift_dy": 0,
            }

            return idx_a, idx_b, meta_a, meta_b, canny_a_np, depth_b_np, pair_score_info, True

        pair_score_info = compute_pair_mi_lift_score(
            canny_a_np=canny_a_np,
            depth_b_np=depth_b_np,
            seed=seed + step * 1000 + attempt,
        )

        pair_score_info["accepted_attempt"] = attempt

        last = (idx_a, idx_b, meta_a, meta_b, canny_a_np, depth_b_np, pair_score_info)

        if pair_score_info["compatibility_score"] >= mi_threshold:
            return (*last, True)

    return (*last, False)


def build_phase2_batch(
    *,
    items,
    resolution,
    mi_threshold,
    max_pair_attempts,
    seed,
    step,
    train_batch_size,
    device,
    dtype,
    placement_mode,
    min_place_scale,
    max_place_scale,
):
    controls = []
    source_cannys = []
    target_depths = []
    target_images = []
    prompts = []
    rows = []
    accepted_count = 0

    for b in range(train_batch_size):
        sample_step = step * train_batch_size + b

        (
            idx_a,
            idx_b,
            meta_a,
            meta_b,
            canny_a_np,
            depth_b_np,
            pair_score_info,
            accepted,
        ) = sample_cross_pair_with_mi_filter(
            items=items,
            resolution=resolution,
            mi_threshold=mi_threshold,
            max_pair_attempts=max_pair_attempts,
            seed=seed,
            step=sample_step,
        )

        if accepted:
            accepted_count += 1

        caption_a = str(meta_a.get("caption", "a high quality image")).strip()
        caption_b = str(meta_b.get("caption", "a high quality image")).strip()

        if len(caption_a) == 0:
            caption_a = "a high quality image"
        if len(caption_b) == 0:
            caption_b = "a high quality image"

        prompt = f"{caption_a}. {caption_b}"

        control, source_canny, target_depth = make_phase2_control_from_arrays(
            canny_a_np=canny_a_np,
            depth_b_np=depth_b_np,
            resolution=resolution,
            device=device,
            dtype=dtype,
            placement_mode=placement_mode,
            pair_score_info=pair_score_info,
            coarse_size=64,
            min_scale=min_place_scale,
            max_scale=max_place_scale,
        )

        target_image_b = load_rgb_tensor(
            meta_b["image"],
            resolution=resolution,
            device=device,
            dtype=dtype,
        )

        controls.append(control)
        source_cannys.append(source_canny)
        target_depths.append(target_depth)
        target_images.append(target_image_b)
        prompts.append(prompt)

        rows.append({
            "idx_a": idx_a,
            "idx_b": idx_b,
            "image_id_a": meta_a.get("image_id"),
            "image_id_b": meta_b.get("image_id"),
            "prompt": prompt,
            "accepted": accepted,
            "pair_score_info": pair_score_info,
        })

    return {
        "control": torch.cat(controls, dim=0),
        "source_canny": torch.cat(source_cannys, dim=0),
        "target_depth": torch.cat(target_depths, dim=0),
        "target_image_b": torch.cat(target_images, dim=0),
        "prompts": prompts,
        "rows": rows,
        "accepted_count": accepted_count,
        "accepted_frac": accepted_count / max(train_batch_size, 1),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--phase1_checkpoint_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--train_scope", type=str, default="cond_embedding", choices=["cond_embedding", "fusion_only"])

    parser.add_argument("--lambda_mse", type=float, default=0.1)
    parser.add_argument("--lambda_edge", type=float, default=1.0)
    parser.add_argument("--lambda_depth", type=float, default=1.0)
    parser.add_argument("--lambda_silent", type=float, default=0.1)

    parser.add_argument("--min_timestep", type=int, default=50)
    parser.add_argument("--max_timestep", type=int, default=650)

    parser.add_argument("--placement_mode", type=str, default="mi_shift", choices=["original", "random_crop", "mi_shift"])
    parser.add_argument("--min_place_scale", type=float, default=0.45)
    parser.add_argument("--max_place_scale", type=float, default=0.85)

    parser.add_argument("--mi_threshold", type=float, default=None)
    parser.add_argument("--mi_threshold_json", type=str, default=None)
    parser.add_argument("--mi_threshold_key", type=str, default="q50")
    parser.add_argument("--max_pair_attempts", type=int, default=25)
    parser.add_argument("--mi_filter_log_every", type=int, default=50)

    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num_heads", type=int, default=4)

    args = parser.parse_args()

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="no" if args.mixed_precision == "fp32" else args.mixed_precision,
        kwargs_handlers=[ddp_kwargs],
    )

    device = accelerator.device

    if args.mi_threshold_json is not None:
        args.mi_threshold = load_mi_threshold_from_json(
            args.mi_threshold_json,
            key=args.mi_threshold_key,
        )

    if accelerator.is_main_process:
        print("DDP enabled via Accelerate")
        print("distributed_type:", accelerator.distributed_type)
        print("num_processes:", accelerator.num_processes)
        print("mi_threshold:", args.mi_threshold)
        print("mi_threshold_json:", args.mi_threshold_json)
        print("mi_threshold_key:", args.mi_threshold_key)
        print("max_pair_attempts:", args.max_pair_attempts)
        print("placement_mode:", args.placement_mode)

    print(
        f"rank={accelerator.process_index} "
        f"local_rank={accelerator.local_process_index} "
        f"device={device}",
        flush=True,
    )

    rank_seed = args.seed + accelerator.process_index * 100000
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(rank_seed)

    if args.mixed_precision == "bf16":
        dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    if accelerator.is_main_process:
        print("device:", device)
        print("dtype:", dtype)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.data_dir) / "manifest.json"
    with open(manifest_path, "r") as f:
        items = json.load(f)

    if accelerator.is_main_process:
        print("dataset size:", len(items))

    print("Loading frozen base models...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, subfolder="tokenizer", use_fast=False)

    text_encoder = CLIPTextModel.from_pretrained(
        args.model_id,
        subfolder="text_encoder",
    ).to(device=device, dtype=dtype)
    text_encoder.eval()
    text_encoder.requires_grad_(False)

    vae = AutoencoderKL.from_pretrained(
        args.model_id,
        subfolder="vae",
    ).to(device=device, dtype=dtype)
    vae.eval()
    vae.requires_grad_(False)

    unet = UNet2DConditionModel.from_pretrained(
        args.model_id,
        subfolder="unet",
    ).to(device=device, dtype=dtype)
    unet.eval()
    unet.requires_grad_(False)

    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    print("Loading Phase 1 dual-encoder ControlNet...")
    controlnet = load_phase1_controlnet(
        model_id=args.model_id,
        checkpoint_dir=args.phase1_checkpoint_dir,
        device=device,
        dtype=dtype,
        num_heads=args.num_heads,
    )

    set_trainable_params(controlnet, args.train_scope, verbose=accelerator.is_main_process)
    controlnet.train()

    params = get_trainable_params(controlnet)

    if len(params) == 0:
        raise RuntimeError("No trainable parameters selected. The model is frozen into a very expensive statue.")

    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=1e-2)

    controlnet, optimizer = accelerator.prepare(controlnet, optimizer)
    params = get_trainable_params(controlnet)

    losses_log = []
    pbar = tqdm(
        range(1, args.max_steps + 1),
        desc="phase2-mgda-ddp",
        disable=not accelerator.is_main_process,
    )

    for step in pbar:
        with accelerator.accumulate(controlnet):
            batch = build_phase2_batch(
                items=items,
                resolution=args.resolution,
                mi_threshold=args.mi_threshold,
                max_pair_attempts=args.max_pair_attempts,
                seed=rank_seed,
                step=step,
                train_batch_size=args.train_batch_size,
                device=device,
                dtype=dtype,
                placement_mode=args.placement_mode,
                min_place_scale=args.min_place_scale,
                max_place_scale=args.max_place_scale,
            )

            control = batch["control"]
            source_canny = batch["source_canny"]
            target_depth = batch["target_depth"]
            target_image_b = batch["target_image_b"]
            prompts = batch["prompts"]
            sample_rows = batch["rows"]
            accepted_frac = batch["accepted_frac"]

            if (
                accepted_frac < 1.0
                and accelerator.is_main_process
                and step % args.mi_filter_log_every == 0
                and args.mi_threshold is not None
            ):
                print(
                    f"WARNING step {step}: accepted_frac={accepted_frac:.2f}; "
                    f"some items did not pass threshold {args.mi_threshold:.6f} "
                    f"within {args.max_pair_attempts} attempts."
                )

            with torch.no_grad():
                encoder_hidden_states = encode_prompt(
                    tokenizer=tokenizer,
                    text_encoder=text_encoder,
                    prompt=prompts,
                    device=device,
                    dtype=dtype,
                )

                latents = vae.encode(target_image_b).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)

                bsz = latents.shape[0]
                timesteps = torch.randint(
                    args.min_timestep,
                    args.max_timestep + 1,
                    (bsz,),
                    device=device,
                    dtype=torch.long,
                )

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            down_samples, mid_sample = controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=control,
                return_dict=False,
            )

            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[x.to(dtype=dtype) for x in down_samples],
                mid_block_additional_residual=mid_sample.to(dtype=dtype),
            ).sample

            pred_z0 = predict_x0_from_noise(
                noisy_latents=noisy_latents,
                noise_pred=noise_pred,
                timesteps=timesteps,
                scheduler=noise_scheduler,
            )

            x_hat = decode_latents_differentiable(vae, pred_z0)

            loss_mse = F.mse_loss(noise_pred.float(), noise.float())
            loss_edge = edge_loss_from_generated(x_hat, source_canny)
            loss_depth = depth_boundary_loss_from_generated(x_hat, target_depth)
            loss_silent = silent_gate_loss(accelerator.unwrap_model(controlnet), source_canny)

            named_losses = [
                ("mse", args.lambda_mse * loss_mse if args.lambda_mse > 0 else None),
                ("edge", args.lambda_edge * loss_edge if args.lambda_edge > 0 else None),
                ("depth", args.lambda_depth * loss_depth if args.lambda_depth > 0 else None),
                ("silent", args.lambda_silent * loss_silent if args.lambda_silent > 0 else None),
            ]

            alphas, active_losses, alpha_map = mgda_weights(named_losses, params)

            total_loss = sum(
                alpha.detach() * loss
                for alpha, (_, loss) in zip(alphas, active_losses)
            )

            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(total_loss)

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        mi_scores = [
            r["pair_score_info"].get("compatibility_score")
            for r in sample_rows
            if r["pair_score_info"].get("compatibility_score") is not None
        ]
        mi_attempts = [
            r["pair_score_info"].get("accepted_attempt")
            for r in sample_rows
            if r["pair_score_info"].get("accepted_attempt") is not None
        ]

        mean_mi = float(np.mean(mi_scores)) if mi_scores else None
        mean_attempts = float(np.mean(mi_attempts)) if mi_attempts else None

        row = {
            "step": step,
            "train_batch_size_per_rank": args.train_batch_size,
            "global_batch_size": args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps,
            "loss_total": float(total_loss.detach().float().cpu()),
            "loss_mse": float(loss_mse.detach().float().cpu()),
            "loss_edge": float(loss_edge.detach().float().cpu()),
            "loss_depth": float(loss_depth.detach().float().cpu()),
            "loss_silent": float(loss_silent.detach().float().cpu()),

            "mgda_alpha_mse": float(alpha_map.get("mse", 0.0)),
            "mgda_alpha_edge": float(alpha_map.get("edge", 0.0)),
            "mgda_alpha_depth": float(alpha_map.get("depth", 0.0)),
            "mgda_alpha_silent": float(alpha_map.get("silent", 0.0)),

            "mi_threshold": args.mi_threshold,
            "mi_mean_compatibility_score": mean_mi,
            "mi_mean_accepted_attempt": mean_attempts,
            "mi_accepted_frac": float(accepted_frac),
            "placement_mode": args.placement_mode,
            "samples": sample_rows,
        }

        if accelerator.is_main_process:
            losses_log.append(row)

        if accelerator.is_main_process and step % args.log_every == 0:
            postfix = {
                "loss": f"{row['loss_total']:.4f}",
                "mse": f"{row['loss_mse']:.4f}",
                "edge": f"{row['loss_edge']:.4f}",
                "depth": f"{row['loss_depth']:.4f}",
                "silent": f"{row['loss_silent']:.4f}",
                "a_m": f"{row['mgda_alpha_mse']:.2f}",
                "a_e": f"{row['mgda_alpha_edge']:.2f}",
                "a_d": f"{row['mgda_alpha_depth']:.2f}",
                "a_s": f"{row['mgda_alpha_silent']:.2f}",
                "bs": str(args.train_batch_size),
            }

            if mean_mi is not None:
                postfix["mi"] = f"{mean_mi:.3f}"
            if mean_attempts is not None:
                postfix["try"] = f"{mean_attempts:.1f}"
            postfix["acc"] = f"{accepted_frac:.2f}"

            pbar.set_postfix(postfix)

        if step % args.save_every == 0 or step == args.max_steps:
            accelerator.wait_for_everyone()

            if accelerator.is_main_process:
                ckpt_dir = output_dir / f"checkpoint_{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)

                unwrapped_controlnet = accelerator.unwrap_model(controlnet)
                unwrapped_controlnet.save_pretrained(ckpt_dir)

                with open(ckpt_dir / "phase2_losses.json", "w") as f:
                    json.dump(losses_log, f, indent=2)

                torch.save(
                    {
                        "step": step,
                        "optimizer": optimizer.state_dict(),
                        "args": vars(args),
                        "num_processes": accelerator.num_processes,
                        "distributed_type": str(accelerator.distributed_type),
                    },
                    ckpt_dir / "phase2_training_state.pt",
                )

                print("saved:", ckpt_dir)

            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)

        unwrapped_controlnet = accelerator.unwrap_model(controlnet)
        unwrapped_controlnet.save_pretrained(final_dir)

        with open(final_dir / "phase2_losses.json", "w") as f:
            json.dump(losses_log, f, indent=2)

        print("saved final:", final_dir)

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
