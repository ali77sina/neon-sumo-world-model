"""
play.py - Real-time inference on trained DiT model
PROPER autoregressive generation starting from a real frame
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import math
from tqdm import tqdm

# ============================================================================
# DiT Model Architecture (MUST MATCH train_dit.py exactly)
# ============================================================================

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)

class ActionEmbedder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(action_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, actions):
        return self.mlp(actions)

class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=2, in_channels=14, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size),
        )
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )
        self.patch_size = patch_size
        self.out_channels = out_channels

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class DiT(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=2,
        in_channels=14,
        out_channels=4,
        hidden_size=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        action_dim=5,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_patches = (img_size // patch_size) ** 2
        
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        
        self.time_embed = TimestepEmbedder(hidden_size)
        self.action_embed = ActionEmbedder(action_dim, hidden_size)
        
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])
        
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        nn.init.normal_(self.pos_embed, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        p = self.patch_size
        h = w = self.img_size // p
        c = self.out_channels
        
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(x.shape[0], c, h * p, w * p)
        return x

    def forward(self, x, t, actions):
        x = self.patch_embed(x) + self.pos_embed
        
        t_emb = self.time_embed(t)
        a_emb = self.action_embed(actions)
        c = t_emb + a_emb
        
        for block in self.blocks:
            x = block(x, c)
        
        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        
        return x


# ============================================================================
# Diffusion Sampling
# ============================================================================

class Diffusion:
    def __init__(self, num_timesteps=1000, device='cuda'):
        self.num_timesteps = num_timesteps
        self.device = device
        
        self.betas = torch.linspace(0.0001, 0.02, num_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    @torch.no_grad()
    def ddim_sample(self, model, prev_latent, conds, actions, num_steps=8):
        """
        DDIM sampling to predict the NEXT frame given previous frame.
        
        The model was trained to predict noise added to the TARGET frame,
        conditioned on prev_latent + conds + actions.
        
        So we start from noise and denoise to get the next frame.
        """
        device = self.device
        b = prev_latent.shape[0]
        
        # Start from pure noise (this will become the next frame)
        x = torch.randn(b, 4, 32, 32, device=device)
        
        # DDIM timesteps
        timesteps = torch.linspace(self.num_timesteps - 1, 0, num_steps + 1, dtype=torch.long, device=device)
        
        for i in range(num_steps):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            
            # Model input: noisy_target + prev_latent + conds
            model_input = torch.cat([x, prev_latent, conds], dim=1)  # (B, 14, 32, 32)
            
            # Predict noise
            predicted_noise = model(model_input, t_batch, actions)
            
            # DDIM update
            alpha_t = self.alphas_cumprod[t]
            alpha_t_next = self.alphas_cumprod[t_next] if t_next >= 0 else torch.tensor(1.0, device=device)
            
            # Predicted x0 (clean next frame)
            x0_pred = (x - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -3, 3)
            
            # Direction pointing to x_t
            dir_xt = torch.sqrt(1 - alpha_t_next) * predicted_noise
            
            # x_{t-1}
            x = torch.sqrt(alpha_t_next) * x0_pred + dir_xt
        
        return x


# ============================================================================
# Main Inference
# ============================================================================

def decode_latent_to_image(vae, latent):
    with torch.no_grad():
        latent = latent / vae.config.scaling_factor
        image = vae.decode(latent).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = (image * 255).to(torch.uint8)
        return image

def latent_to_pil(vae, latent):
    image = decode_latent_to_image(vae, latent)
    image = image[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(image)

def generate_autoregressive_sequence(
    model, 
    vae, 
    diffusion,
    start_latent,  # Real frame to start from
    conds,         # Fixed conditions (arena doesn't move)
    action_sequence,  # List of [W,S,A,D,Punch] actions
    num_inference_steps=8,
    device='cuda'
):
    """
    Generate frames autoregressively:
    frame[t+1] = model(frame[t], action[t])
    """
    frames = []
    
    # Start from a REAL frame
    current_latent = start_latent.to(device)
    conds = conds.to(device)
    
    # Save the starting frame
    frames.append(latent_to_pil(vae, current_latent))
    
    print(f"Generating {len(action_sequence)} frames autoregressively...")
    print(f"  Starting from real frame")
    print(f"  Using {num_inference_steps}-step DDIM")
    
    for i, action in enumerate(tqdm(action_sequence)):
        actions = torch.tensor([action], dtype=torch.float32, device=device)
        
        # Predict NEXT frame based on current frame + action
        next_latent = diffusion.ddim_sample(
            model, 
            current_latent,  # prev_latent = current frame
            conds,
            actions,
            num_steps=num_inference_steps
        )
        
        # Decode and save
        frames.append(latent_to_pil(vae, next_latent))
        
        # The predicted frame becomes the input for the next iteration
        current_latent = next_latent
    
    return frames

def save_gif(frames, output_path, fps=10):
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000/fps),
        loop=0
    )
    print(f"Saved GIF to {output_path}")

def save_frames(frames, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(os.path.join(output_dir, f"frame_{i:04d}.png"))
    print(f"Saved {len(frames)} frames to {output_dir}/")


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Paths
    checkpoint_path = "checkpoints/dit_step_40000.pt"
    chunk_path = "processed/chunk_0000.pt"
    output_gif = "dream_autoregressive.gif"
    output_frames_dir = "dream_frames_ar"
    
    # Load VAE
    print("Loading VAE...")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse').to(device)
    vae.eval()
    
    # Load DiT model
    print("Loading DiT checkpoint...")
    model = DiT(
        img_size=32,
        patch_size=2,
        in_channels=14,
        out_channels=4,
        hidden_size=768,
        depth=12,
        num_heads=12,
        action_dim=5,
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    new_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace('module.', '')
        new_state_dict[new_key] = v
    
    model.load_state_dict(new_state_dict)
    model.eval()
    print(f"Loaded checkpoint")
    
    # Load REAL starting frame from training data
    print("Loading real starting frame...")
    data = torch.load(chunk_path, map_location='cpu', weights_only=True)
    
    # Use frame 100 as starting point (interesting state with both characters visible)
    start_frame_idx = 100
    start_latent = data['latents'][start_frame_idx:start_frame_idx+1]  # (1, 4, 32, 32)
    conds = data['conds'][start_frame_idx:start_frame_idx+1]           # (1, 6, 32, 32)
    
    print(f"  Start latent shape: {start_latent.shape}")
    print(f"  Conditions shape: {conds.shape}")
    
    # Define action sequence: Hold W (forward) for 30 frames, then punch, then idle
    action_sequence = []
    
    # Phase 1: Move forward (W pressed) for 20 frames
    for _ in range(20):
        action_sequence.append([1, 0, 0, 0, 0])  # W
    
    # Phase 2: Turn left while moving (W+A) for 10 frames
    for _ in range(10):
        action_sequence.append([1, 0, 1, 0, 0])  # W+A
    
    # Phase 3: PUNCH! for 5 frames
    for _ in range(5):
        action_sequence.append([0, 0, 0, 0, 1])  # Punch
    
    # Phase 4: Move right (D) for 10 frames
    for _ in range(10):
        action_sequence.append([0, 0, 0, 1, 0])  # D
    
    # Phase 5: Idle for 15 frames
    for _ in range(15):
        action_sequence.append([0, 0, 0, 0, 0])  # Idle
    
    print(f"\nAction sequence: {len(action_sequence)} frames")
    print(f"  [0-19]: Forward (W)")
    print(f"  [20-29]: Forward+Left (W+A)")
    print(f"  [30-34]: PUNCH!")
    print(f"  [35-44]: Right (D)")
    print(f"  [45-59]: Idle")
    
    # Initialize diffusion
    diffusion = Diffusion(num_timesteps=1000, device=device)
    
    # Generate sequence
    frames = generate_autoregressive_sequence(
        model=model,
        vae=vae,
        diffusion=diffusion,
        start_latent=start_latent,
        conds=conds,
        action_sequence=action_sequence,
        num_inference_steps=8,  # More steps for better quality
        device=device
    )
    
    # Save outputs
    save_gif(frames, output_gif, fps=10)
    save_frames(frames, output_frames_dir)
    
    print("\n✅ Done!")
    print(f"   - GIF: {output_gif}")
    print(f"   - Frames: {output_frames_dir}/")


if __name__ == "__main__":
    main()
