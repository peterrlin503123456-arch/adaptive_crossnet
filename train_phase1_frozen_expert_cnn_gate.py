import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from PIL import Image, ImageFile, PngImagePlugin
from torch.utils.data import Dataset, DataLoader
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


def pil_to_target_tensor(path, resolution):
    """
    Returns image tensor in [-1, 1], with shape [3, H, W].
    """
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize((resolution, resolution), Image.BICUBIC)

    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr * 2.0 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def gray_or_rgb_control_tensor(path, resolution):
    """
    Pretrained ControlNets expect 3-channel control images in [0, 1].
    """
    with Image.open(path) as img:
        img = img.convert("RGB")
        img = img.resize((resolution, resolution), Image.BICUBIC)

    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


class ProcessedCocoControlDataset(Dataset):

    def __init__(self, data_dir, resolution=512, fallback_prompt="a high quality image"):
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        self.fallback_prompt = fallback_prompt

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")

        with open(manifest_path, "r") as f:
            self.items = json.load(f)

        if len(self.items) == 0:
            raise ValueError(f"Empty manifest: {manifest_path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        meta_path = resolve_path(self.items[idx])

        with open(meta_path, "r") as f:
            meta = json.load(f)

        image_path = resolve_path(meta["image"], meta_path)
        canny_path = resolve_path(meta["canny"], meta_path)
        depth_path = resolve_path(meta["depth"], meta_path)

        prompt = meta.get("caption", None)
        if prompt is None or len(str(prompt).strip()) == 0:
            prompt = self.fallback_prompt

        return {
            "pixel_values": pil_to_target_tensor(image_path, self.resolution),
            "canny": gray_or_rgb_control_tensor(canny_path, self.resolution),
            "depth": gray_or_rgb_control_tensor(depth_path, self.resolution),
            "prompt": str(prompt),
            "image_id": meta.get("image_id", idx),
        }


def collate_fn(batch):
    return {
        "pixel_values": torch.stack([x["pixel_values"] for x in batch], dim=0),
        "canny": torch.stack([x["canny"] for x in batch], dim=0),
        "depth": torch.stack([x["depth"] for x in batch], dim=0),
        "prompts": [x["prompt"] for x in batch],
        "image_ids": [x["image_id"] for x in batch],
    }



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

        # Initialize gate near:
        #   alpha_canny = alpha_depth = 0.5
        #   strength = sigmoid(2) ≈ 0.88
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
        for i, (r_c, r_d) in enumerate(zip(canny_down, depth_down)):
            fused_down.append(self.down_gates[i](r_c, r_d))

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

    attention_mask = None
    if "attention_mask" in tokens:
        attention_mask = tokens.attention_mask.to(device)

    text_embeds = text_encoder(
        input_ids,
        attention_mask=attention_mask,
    )[0]

    return text_embeds


def save_gate_checkpoint(accelerator, gate, optimizer, output_dir, step, args, logs):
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

    with open(ckpt_dir / "train_log.json", "w") as f:
        json.dump(logs, f, indent=2)

    print(f"saved: {ckpt_dir}")


def load_gate_if_requested(gate, resume_path, map_location="cpu"):
    if resume_path is None:
        return

    ckpt = torch.load(resume_path, map_location=map_location)
    state = ckpt["gate_state_dict"]

    missing, unexpected = gate.load_state_dict(state, strict=False)

    print("loaded gate:", resume_path)
    print("missing:", len(missing), "unexpected:", len(unexpected))


def make_autocast_context(device, mixed_precision):
    """
    Keeps model weights/tensors fp32, but uses bf16/fp16 compute under CUDA autocast.
    This avoids the Diffusers GroupNorm mixed-dtype crash while still giving mixed-precision speed.
    """
    enabled = mixed_precision in ["bf16", "fp16"] and device.type == "cuda"

    if mixed_precision == "bf16":
        dtype = torch.bfloat16
    elif mixed_precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    return torch.autocast(
        device_type="cuda",
        dtype=dtype,
        enabled=enabled,
    )



def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--base_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--canny_controlnet", type=str, default="lllyasviel/control_v11p_sd15_canny")
    parser.add_argument("--depth_controlnet", type=str, default="lllyasviel/control_v11f1p_sd15_depth")

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_train_steps", type=int, default=20000)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=25)

    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--resume_gate", type=str, default=None)
    parser.add_argument("--init_strength_bias", type=float, default=2.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    args = parser.parse_args()

    # We keep model weights in fp32 and use manual autocast for bf16/fp16.
    # This avoids the U-Net GroupNorm mixed-dtype crash.
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision="no",
    )

    device = accelerator.device
    model_dtype = torch.float32

    if args.mixed_precision == "bf16":
        autocast_dtype = torch.bfloat16
    elif args.mixed_precision == "fp16":
        autocast_dtype = torch.float16
    else:
        autocast_dtype = torch.float32

    autocast_enabled = args.mixed_precision in ["bf16", "fp16"] and device.type == "cuda"

    if args.seed is not None:
        random.seed(args.seed + accelerator.process_index)
        np.random.seed(args.seed + accelerator.process_index)
        torch.manual_seed(args.seed + accelerator.process_index)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + accelerator.process_index)

    if accelerator.is_main_process:
        print("device:", device)
        print("model_dtype:", model_dtype)
        print("autocast_dtype:", autocast_dtype)
        print("autocast_enabled:", autocast_enabled)
        print("num_processes:", accelerator.num_processes)

    dataset = ProcessedCocoControlDataset(
        data_dir=args.data_dir,
        resolution=args.resolution,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
    )

    if accelerator.is_main_process:
        print("dataset size:", len(dataset))

    # -----------------------------
    # Load frozen models in fp32.
    # -----------------------------
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        subfolder="tokenizer",
        use_fast=False,
    )

    text_encoder = CLIPTextModel.from_pretrained(
        args.base_model,
        subfolder="text_encoder",
    ).to(device=device, dtype=model_dtype)

    vae = AutoencoderKL.from_pretrained(
        args.base_model,
        subfolder="vae",
    ).to(device=device, dtype=model_dtype)

    unet = UNet2DConditionModel.from_pretrained(
        args.base_model,
        subfolder="unet",
    ).to(device=device, dtype=model_dtype)

    canny_controlnet = ControlNetModel.from_pretrained(
        args.canny_controlnet,
    ).to(device=device, dtype=model_dtype)

    depth_controlnet = ControlNetModel.from_pretrained(
        args.depth_controlnet,
    ).to(device=device, dtype=model_dtype)

    noise_scheduler = DDPMScheduler.from_pretrained(
        args.base_model,
        subfolder="scheduler",
    )

    for model in [text_encoder, vae, unet, canny_controlnet, depth_controlnet]:
        model.requires_grad_(False)
        model.eval()


    gate = FrozenExpertCNNFusionGate(
        init_strength_bias=args.init_strength_bias,
    ).to(device=device, dtype=model_dtype)


    warmup_batch = next(iter(dataloader))

    with torch.no_grad():
        pixel_values = warmup_batch["pixel_values"].to(device=device, dtype=model_dtype)
        canny = warmup_batch["canny"].to(device=device, dtype=model_dtype)
        depth = warmup_batch["depth"].to(device=device, dtype=model_dtype)
        prompts = warmup_batch["prompts"]

        with make_autocast_context(device, args.mixed_precision):
            text_embeds = encode_prompts(tokenizer, text_encoder, prompts, device)

            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)

            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=device,
            ).long()

            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            canny_down, canny_mid = canny_controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text_embeds,
                controlnet_cond=canny,
                return_dict=False,
            )

            depth_down, depth_mid = depth_controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text_embeds,
                controlnet_cond=depth,
                return_dict=False,
            )

    gate.initialize_from_residuals(canny_down, canny_mid)
    gate.to(device=device, dtype=model_dtype)

    load_gate_if_requested(gate, args.resume_gate, map_location="cpu")

    trainable_params = sum(p.numel() for p in gate.parameters() if p.requires_grad)
    if accelerator.is_main_process:
        print("trainable gate params:", trainable_params)
        print("num residual gates:", len(gate.down_gates), "+ mid")

    optimizer = torch.optim.AdamW(
        gate.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-2,
    )

    gate, optimizer, dataloader = accelerator.prepare(
        gate,
        optimizer,
        dataloader,
    )

    logs = []
    global_step = 0

    progress_bar = tqdm(
        range(args.max_train_steps),
        disable=not accelerator.is_main_process,
        desc="phase1-frozen-expert-cnn-gate",
    )

    while global_step < args.max_train_steps:
        for batch in dataloader:
            if global_step >= args.max_train_steps:
                break

            with accelerator.accumulate(gate):
                pixel_values = batch["pixel_values"].to(device=device, dtype=model_dtype)
                canny = batch["canny"].to(device=device, dtype=model_dtype)
                depth = batch["depth"].to(device=device, dtype=model_dtype)
                prompts = batch["prompts"]

                # Frozen expert/base models do not need parameter gradients.
                # But their outputs feed the trainable gate, so the U-Net forward below
                # must NOT be under no_grad.
                with torch.no_grad():
                    with make_autocast_context(device, args.mixed_precision):
                        text_embeds = encode_prompts(tokenizer, text_encoder, prompts, device)

                        latents = vae.encode(pixel_values).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor

                        noise = torch.randn_like(latents)

                        bsz = latents.shape[0]
                        timesteps = torch.randint(
                            0,
                            noise_scheduler.config.num_train_timesteps,
                            (bsz,),
                            device=device,
                        ).long()

                        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                        canny_down, canny_mid = canny_controlnet(
                            noisy_latents,
                            timesteps,
                            encoder_hidden_states=text_embeds,
                            controlnet_cond=canny,
                            return_dict=False,
                        )

                        depth_down, depth_mid = depth_controlnet(
                            noisy_latents,
                            timesteps,
                            encoder_hidden_states=text_embeds,
                            controlnet_cond=depth,
                            return_dict=False,
                        )


                with make_autocast_context(device, args.mixed_precision):
                    fused_down, fused_mid = gate(
                        canny_down,
                        depth_down,
                        canny_mid,
                        depth_mid,
                    )

                    noise_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=text_embeds,
                        down_block_additional_residuals=fused_down,
                        mid_block_additional_residual=fused_mid,
                    ).sample

                    loss = F.mse_loss(noise_pred.float(), noise.float())

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(gate.parameters(), args.max_grad_norm)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)

                row = {
                    "step": global_step,
                    "loss": float(loss.detach().float().cpu()),
                }

                if accelerator.is_main_process:
                    unwrapped_gate = accelerator.unwrap_model(gate)
                    stats = unwrapped_gate.gate_stats()
                    row["gate_stats"] = stats

                    if global_step % args.log_every == 0:
                        mid = stats.get("mid", {})
                        progress_bar.set_postfix({
                            "loss": f"{row['loss']:.4f}",
                            "mid_c": f"{mid.get('canny_mean', 0):.2f}",
                            "mid_d": f"{mid.get('depth_mean', 0):.2f}",
                            "mid_s": f"{mid.get('strength_mean', 0):.2f}",
                        })

                    logs.append(row)

                if global_step % args.save_every == 0:
                    accelerator.wait_for_everyone()
                    save_gate_checkpoint(
                        accelerator=accelerator,
                        gate=gate,
                        optimizer=optimizer,
                        output_dir=args.output_dir,
                        step=global_step,
                        args=args,
                        logs=logs,
                    )

    accelerator.wait_for_everyone()

    save_gate_checkpoint(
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

        with open(final_dir / "train_log.json", "w") as f:
            json.dump(logs, f, indent=2)

        print("saved final:", final_dir)


if __name__ == "__main__":
    main()
