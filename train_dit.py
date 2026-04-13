"""
DiT (Diffusion Transformer) Training for Neon Sumo World Model
Based on "Scalable Diffusion Models with Transformers" (Peebles & Xie)

Architecture: DiT-B/2
- Input: 32x32 latents, patch size 2 -> 256 tokens
- In-channels: 14 (noisy_latent + prev_latent + depth + normal)
- Hidden: 768, Layers: 12, Heads: 12
- Conditioning: Action vector (5) via adaLN-Zero
"""

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
import numpy as np
from PIL import Image
from diffusers import AutoencoderKL

# ============================================================================
# DiT Model Components
# ============================================================================

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""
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
    """Embeds action vector [W,S,A,D,Punch] into hidden dimension."""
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
    """2D Image to Patch Embedding."""
    def __init__(self, img_size=32, patch_size=2, in_channels=14, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # (B, embed_dim, H/patch, W/patch)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x

class DiTBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning."""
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
        
        # adaLN-Zero parameters
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x, c):
        # c is the conditioning (time + action embedding)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Self-attention with adaLN
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # MLP with adaLN
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

class FinalLayer(nn.Module):
    """Final layer of DiT - unpatchify."""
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
    """Diffusion Transformer for Neon Sumo World Model."""
    def __init__(
        self,
        img_size=32,
        patch_size=2,
        in_channels=14,  # noisy_latent(4) + prev_latent(4) + depth(3) + normal(3)
        out_channels=4,  # predict noise for latent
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
        
        # Embeddings
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        
        # Conditioning embedders
        self.time_embed = TimestepEmbedder(hidden_size)
        self.action_embed = ActionEmbedder(action_dim, hidden_size)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)
        ])
        
        # Output
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)
        
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize pos_embed
        nn.init.normal_(self.pos_embed, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """Convert patch tokens back to image."""
        p = self.patch_size
        h = w = self.img_size // p
        c = self.out_channels
        
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(x.shape[0], c, h * p, w * p)
        return x

    def forward(self, x, t, actions):
        """
        x: (B, 14, 32, 32) - concatenated input
        t: (B,) - timesteps
        actions: (B, 5) - action vectors
        """
        # Patch embedding + positional encoding
        x = self.patch_embed(x) + self.pos_embed
        
        # Conditioning: time + action
        t_emb = self.time_embed(t)
        a_emb = self.action_embed(actions)
        c = t_emb + a_emb  # Combined conditioning
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x, c)
        
        # Final layer
        x = self.final_layer(x, c)
        x = self.unpatchify(x)
        
        return x

# ============================================================================
# Dataset
# ============================================================================

class NeonSumoDataset(Dataset):
    """Dataset for Neon Sumo training data - lazy loading."""
    def __init__(self, processed_dir):
        self.chunks = sorted(Path(processed_dir).glob("chunk_*.pt"))
        print(f"Found {len(self.chunks)} chunks")
        
        # Build index: (chunk_idx, frame_idx_in_chunk)
        self.index = []
        self.chunk_sizes = []
        
        for chunk_idx, chunk_path in enumerate(tqdm(self.chunks, desc="Indexing chunks")):
            data = torch.load(chunk_path, weights_only=True, map_location='cpu')
            size = data['latents'].shape[0]
            self.chunk_sizes.append(size)
            for frame_idx in range(size):
                self.index.append((chunk_idx, frame_idx))
        
        # Cache for loaded chunks (keep last 2 in memory)
        self.cache = {}
        self.cache_order = []
        self.max_cache = 4
        
        print(f"Total samples: {len(self.index)}")

    def _load_chunk(self, chunk_idx):
        if chunk_idx not in self.cache:
            data = torch.load(self.chunks[chunk_idx], weights_only=True, map_location='cpu')
            self.cache[chunk_idx] = data
            self.cache_order.append(chunk_idx)
            # Evict old chunks
            while len(self.cache_order) > self.max_cache:
                old_idx = self.cache_order.pop(0)
                if old_idx in self.cache:
                    del self.cache[old_idx]
        return self.cache[chunk_idx]

    def __len__(self):
        return len(self.index) - 1  # Need prev frame

    def __getitem__(self, idx):
        # Current frame (target)
        chunk_idx, frame_idx = self.index[idx + 1]
        chunk = self._load_chunk(chunk_idx)
        latent = chunk['latents'][frame_idx]
        cond = chunk['conds'][frame_idx]
        action = chunk['actions'][frame_idx]
        
        # Previous frame
        prev_chunk_idx, prev_frame_idx = self.index[idx]
        prev_chunk = self._load_chunk(prev_chunk_idx)
        prev_latent = prev_chunk['latents'][prev_frame_idx]
        
        return {
            'latent': latent,       # (4, 32, 32)
            'prev_latent': prev_latent,  # (4, 32, 32)
            'cond': cond,           # (6, 32, 32) - depth + normal
            'action': action,       # (5,)
        }

# ============================================================================
# Diffusion Utilities
# ============================================================================

def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

class GaussianDiffusion:
    def __init__(self, timesteps=1000, device='cuda'):
        self.timesteps = timesteps
        self.device = device
        
        betas = linear_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        """Add noise to x_start at timestep t."""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        
        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    @torch.no_grad()
    def ddim_sample(self, model, shape, prev_latent, cond, action, num_steps=50):
        """DDIM sampling for validation."""
        device = next(model.parameters()).device
        b = shape[0]
        
        # Start from pure noise
        x = torch.randn(shape, device=device)
        
        # DDIM timesteps
        step_size = self.timesteps // num_steps
        timesteps = list(range(0, self.timesteps, step_size))[::-1]
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            
            # Build input: noisy_latent + prev_latent + cond
            model_input = torch.cat([x, prev_latent, cond], dim=1)
            
            # Predict noise
            pred_noise = model(model_input, t_batch, action)
            
            # DDIM update
            alpha = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod[timesteps[i + 1]] if i < len(timesteps) - 1 else torch.tensor(1.0)
            
            pred_x0 = (x - torch.sqrt(1 - alpha) * pred_noise) / torch.sqrt(alpha)
            pred_x0 = torch.clamp(pred_x0, -1, 1)
            
            x = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1 - alpha_prev) * pred_noise
        
        return x

# ============================================================================
# Training
# ============================================================================

def train():
    # Config
    config = {
        'processed_dir': 'processed',
        'output_dir': 'checkpoints',
        'batch_size_per_gpu': 32,  # Reduced for L4 24GB
        'lr': 1e-4,
        'weight_decay': 0.0,
        'num_epochs': 100,
        'save_every': 5000,
        'val_every': 5000,
        'timesteps': 1000,
        'seed': 42,
    }
    
    # Initialize accelerator
    accelerator = Accelerator(mixed_precision='fp16')
    set_seed(config['seed'])
    
    if accelerator.is_main_process:
        os.makedirs(config['output_dir'], exist_ok=True)
        print(f"Training on {accelerator.num_processes} GPUs")
    
    # Model
    model = DiT(
        img_size=32,
        patch_size=2,
        in_channels=14,
        out_channels=4,
        hidden_size=768,
        depth=12,
        num_heads=12,
        action_dim=5,
    )
    
    if accelerator.is_main_process:
        num_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"DiT-B/2 Parameters: {num_params:.1f}M")
    
    # Dataset
    dataset = NeonSumoDataset(config['processed_dir'])
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size_per_gpu'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
    )
    
    # Diffusion
    diffusion = GaussianDiffusion(config['timesteps'], accelerator.device)
    
    # Prepare with accelerator
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    
    # Load VAE for validation decoding
    vae = None
    if accelerator.is_main_process:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
        vae = vae.to(accelerator.device)
        vae.eval()
    
    # Training loop
    global_step = 0
    
    for epoch in range(config['num_epochs']):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}", disable=not accelerator.is_main_process)
        
        for batch in pbar:
            latent = batch['latent']
            prev_latent = batch['prev_latent']
            cond = batch['cond']
            action = batch['action']
            
            # Sample timesteps
            t = torch.randint(0, config['timesteps'], (latent.shape[0],), device=latent.device)
            
            # Add noise
            noise = torch.randn_like(latent)
            noisy_latent = diffusion.q_sample(latent, t, noise)
            
            # Build model input: noisy_latent + prev_latent + cond
            model_input = torch.cat([noisy_latent, prev_latent, cond], dim=1)
            
            # Predict noise
            pred_noise = model(model_input, t, action)
            
            # Loss
            loss = F.mse_loss(pred_noise, noise)
            
            # Backward
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            
            global_step += 1
            pbar.set_postfix({'loss': loss.item(), 'step': global_step})
            
            # Save checkpoint
            if global_step % config['save_every'] == 0 and accelerator.is_main_process:
                ckpt_path = os.path.join(config['output_dir'], f"dit_step_{global_step}.pt")
                accelerator.save(accelerator.unwrap_model(model).state_dict(), ckpt_path)
                print(f"\nSaved checkpoint: {ckpt_path}")
            
            # Validation
            if global_step % config['val_every'] == 0 and accelerator.is_main_process:
                model.eval()
                with torch.no_grad():
                    # Sample one batch
                    sample_latent = diffusion.ddim_sample(
                        accelerator.unwrap_model(model),
                        shape=(1, 4, 32, 32),
                        prev_latent=prev_latent[:1],
                        cond=cond[:1],
                        action=action[:1],
                        num_steps=50,
                    )
                    
                    # Decode with VAE
                    if vae is not None:
                        sample_latent = sample_latent / vae.config.scaling_factor
                        decoded = vae.decode(sample_latent).sample
                        decoded = (decoded + 1) / 2  # [-1,1] -> [0,1]
                        decoded = decoded.clamp(0, 1)
                        
                        # Save image
                        img = (decoded[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                        img = Image.fromarray(img)
                        img.save(os.path.join(config['output_dir'], f"sample_step_{global_step}.png"))
                        print(f"\nSaved validation sample: sample_step_{global_step}.png")
                
                model.train()
    
    if accelerator.is_main_process:
        print("\n✅ Training complete!")

if __name__ == "__main__":
    train()

