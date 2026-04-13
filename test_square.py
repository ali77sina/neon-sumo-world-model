"""
test_square.py - Generalization Test

Tests if the DiT model respects NEW map geometries (square instead of hexagon).
If the model learned real physics from depth/normal maps, the characters should
respect the square boundary. If it just memorized the hexagon, they'll ignore it.

Creates:
1. A fake square arena depth/normal map
2. Runs inference with this fake map
3. Generates frames to see if characters respect the new boundary
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os
import math
from tqdm import tqdm

# ============================================================================
# Step 1: Create Fake Square Arena Maps
# ============================================================================

def create_square_maps(size=32, square_size=20, output_dir="."):
    """
    Create fake depth and normal maps for a SQUARE arena (not hexagon).
    
    Depth map: White square on black background
    - White (1.0) = close/floor
    - Black (0.0) = far/void
    
    Normal map: Simple flat surface normals (pointing up)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create base images
    depth = np.zeros((size, size), dtype=np.float32)
    normal = np.zeros((size, size, 3), dtype=np.float32)
    
    # Calculate square bounds (centered)
    margin = (size - square_size) // 2
    x1, y1 = margin, margin
    x2, y2 = margin + square_size, margin + square_size
    
    # Fill square region
    # Depth: white (1.0) inside square, black (0.0) outside
    depth[y1:y2, x1:x2] = 1.0
    
    # Normal: pointing up (0, 1, 0) in RGB = (0.5, 1.0, 0.5) normalized
    # For a flat floor, normals point straight up
    normal[y1:y2, x1:x2] = [0.5, 1.0, 0.5]  # RGB encoding of up-vector
    
    # Save as images
    depth_img = Image.fromarray((depth * 255).astype(np.uint8), mode='L')
    depth_img.save(os.path.join(output_dir, "square_depth_map.png"))
    
    normal_img = Image.fromarray((normal * 255).astype(np.uint8), mode='RGB')
    normal_img.save(os.path.join(output_dir, "square_normal_map.png"))
    
    print(f"✅ Created square maps ({square_size}x{square_size} square in {size}x{size} image)")
    print(f"   - {output_dir}/square_depth_map.png")
    print(f"   - {output_dir}/square_normal_map.png")
    
    return depth, normal


def load_square_conditions(depth_path, normal_path, device='cuda'):
    """
    Load the fake square maps and format them like training data conditions.
    
    Training data conds shape: (1, 6, 32, 32)
    - Channels 0-2: Depth (repeated 3x for RGB-like format)
    - Channels 3-5: Normal (RGB)
    """
    # Load images
    depth_img = Image.open(depth_path).convert('L')  # Grayscale
    normal_img = Image.open(normal_path).convert('RGB')
    
    # Resize to 32x32 if needed
    depth_img = depth_img.resize((32, 32), Image.NEAREST)
    normal_img = normal_img.resize((32, 32), Image.NEAREST)
    
    # Convert to tensors and normalize to 0-1
    depth = torch.from_numpy(np.array(depth_img)).float() / 255.0  # (32, 32)
    normal = torch.from_numpy(np.array(normal_img)).float() / 255.0  # (32, 32, 3)
    
    # Reshape to match training format
    # Depth: expand to 3 channels
    depth_3ch = depth.unsqueeze(0).repeat(3, 1, 1)  # (3, 32, 32)
    
    # Normal: permute to (C, H, W)
    normal_3ch = normal.permute(2, 0, 1)  # (3, 32, 32)
    
    # Concatenate: (6, 32, 32)
    conds = torch.cat([depth_3ch, normal_3ch], dim=0)
    
    # Add batch dimension: (1, 6, 32, 32)
    conds = conds.unsqueeze(0).to(device)
    
    return conds


# ============================================================================
# DiT Model (same as play.py)
# ============================================================================

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.frequency_embedding_size = frequency_embedding_size
    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))

class ActionEmbedder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(action_dim, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
    def forward(self, actions):
        return self.mlp(actions)

class PatchEmbed(nn.Module):
    def __init__(self, img_size=32, patch_size=2, in_channels=14, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, int(hidden_size * mlp_ratio)), nn.GELU(), nn.Linear(int(hidden_size * mlp_ratio), hidden_size))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN_modulation(c).chunk(6, dim=1)
        xn = modulate(self.norm1(x), s1, sc1)
        ao, _ = self.attn(xn, xn, xn)
        x = x + g1.unsqueeze(1) * ao
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.patch_size, self.out_channels = patch_size, out_channels
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))

class DiT(nn.Module):
    def __init__(self, img_size=32, patch_size=2, in_channels=14, out_channels=4, hidden_size=768, depth=12, num_heads=12, mlp_ratio=4.0, action_dim=5):
        super().__init__()
        self.img_size, self.patch_size, self.out_channels = img_size, patch_size, out_channels
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, hidden_size))
        self.time_embed = TimestepEmbedder(hidden_size)
        self.action_embed = ActionEmbedder(action_dim, hidden_size)
        self.blocks = nn.ModuleList([DiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)
    def unpatchify(self, x):
        p, h, c = self.patch_size, self.img_size // self.patch_size, self.out_channels
        x = x.reshape(x.shape[0], h, h, p, p, c)
        return torch.einsum('nhwpqc->nchpwq', x).reshape(x.shape[0], c, h * p, h * p)
    def forward(self, x, t, actions):
        x = self.patch_embed(x) + self.pos_embed
        c = self.time_embed(t) + self.action_embed(actions)
        for block in self.blocks:
            x = block(x, c)
        return self.unpatchify(self.final_layer(x, c))


# ============================================================================
# Diffusion Sampling
# ============================================================================

class Diffusion:
    def __init__(self, num_timesteps=1000, device='cuda'):
        self.device = device
        self.betas = torch.linspace(0.0001, 0.02, num_timesteps, device=device)
        self.alphas_cumprod = torch.cumprod(1.0 - self.betas, dim=0)

    @torch.no_grad()
    def ddim_sample(self, model, prev_latent, conds, actions, num_steps=8):
        device = self.device
        b = prev_latent.shape[0]
        x = torch.randn(b, 4, 32, 32, device=device)
        timesteps = torch.linspace(999, 0, num_steps + 1, dtype=torch.long, device=device)
        
        for i in range(num_steps):
            t, t_next = timesteps[i], timesteps[i + 1]
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            model_input = torch.cat([x, prev_latent, conds], dim=1)
            noise_pred = model(model_input, t_batch, actions)
            
            alpha_t = self.alphas_cumprod[t]
            alpha_next = self.alphas_cumprod[t_next] if t_next >= 0 else torch.tensor(1.0, device=device)
            
            x0 = ((x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)).clamp(-3, 3)
            x = torch.sqrt(alpha_next) * x0 + torch.sqrt(1 - alpha_next) * noise_pred
        
        return x


# ============================================================================
# Main Test
# ============================================================================

def decode_latent(vae, latent):
    with torch.no_grad():
        img = vae.decode(latent / vae.config.scaling_factor).sample
        img = ((img / 2 + 0.5).clamp(0, 1) * 255).to(torch.uint8)
        return img[0].permute(1, 2, 0).cpu().numpy()


def run_square_test(
    checkpoint_path="checkpoints/dit_step_40000.pt",
    chunk_path="processed/chunk_0000.pt",
    num_frames=60,
    output_dir="square_test",
    device='cuda'
):
    """
    Run the generalization test with a SQUARE arena instead of hexagon.
    
    Hypothesis:
    - If model learned physics from depth maps → characters respect square boundary
    - If model memorized hexagon → characters ignore square, act like hexagon exists
    """
    
    print("=" * 60)
    print("GENERALIZATION TEST: Square Arena")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Create fake square maps
    print("\n📐 Creating fake square arena maps...")
    create_square_maps(size=32, square_size=20, output_dir=output_dir)
    
    # Step 2: Load models
    print("\n🔧 Loading models...")
    from diffusers import AutoencoderKL
    vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse').to(device).eval()
    
    model = DiT().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.get('model_state_dict', ckpt).items()})
    model.eval()
    
    # Step 3: Load REAL starting latent (characters in center)
    print("\n📦 Loading starting frame from training data...")
    data = torch.load(chunk_path, map_location='cpu', weights_only=True)
    start_latent = data['latents'][100:101].to(device)  # Real frame with characters
    
    # Step 4: Load FAKE square conditions (instead of real hexagon)
    print("\n🔄 Loading FAKE square conditions (replacing hexagon)...")
    square_conds = load_square_conditions(
        f"{output_dir}/square_depth_map.png",
        f"{output_dir}/square_normal_map.png",
        device=device
    )
    print(f"   Square conds shape: {square_conds.shape}")
    
    # Also load REAL conditions for comparison
    real_conds = data['conds'][100:101].to(device)
    print(f"   Real conds shape: {real_conds.shape}")
    
    # Step 5: Initialize diffusion
    diffusion = Diffusion(device=device)
    
    # Step 6: Generate frames with SQUARE conditions
    print(f"\n🎬 Generating {num_frames} frames with SQUARE arena...")
    print("   Action: Forward (W) the whole time")
    
    frames_square = []
    current_latent = start_latent.clone()
    
    # Save starting frame
    frames_square.append(Image.fromarray(decode_latent(vae, current_latent)))
    
    for i in tqdm(range(num_frames), desc="Square arena"):
        # Action: Move forward (W pressed)
        actions = torch.tensor([[1, 0, 0, 0, 0]], dtype=torch.float32, device=device)
        
        # Generate next frame with SQUARE conditions
        next_latent = diffusion.ddim_sample(model, current_latent, square_conds, actions)
        
        frames_square.append(Image.fromarray(decode_latent(vae, next_latent)))
        current_latent = next_latent
    
    # Step 7: Generate frames with REAL hexagon conditions (for comparison)
    print(f"\n🎬 Generating {num_frames} frames with REAL hexagon arena (control)...")
    
    frames_hexagon = []
    current_latent = start_latent.clone()
    frames_hexagon.append(Image.fromarray(decode_latent(vae, current_latent)))
    
    for i in tqdm(range(num_frames), desc="Hexagon arena"):
        actions = torch.tensor([[1, 0, 0, 0, 0]], dtype=torch.float32, device=device)
        next_latent = diffusion.ddim_sample(model, current_latent, real_conds, actions)
        frames_hexagon.append(Image.fromarray(decode_latent(vae, next_latent)))
        current_latent = next_latent
    
    # Step 8: Save results
    print("\n💾 Saving results...")
    
    # Save GIFs
    frames_square[0].save(
        f"{output_dir}/square_arena_test.gif",
        save_all=True, append_images=frames_square[1:], duration=100, loop=0
    )
    frames_hexagon[0].save(
        f"{output_dir}/hexagon_arena_control.gif",
        save_all=True, append_images=frames_hexagon[1:], duration=100, loop=0
    )
    
    # Save key frames
    for i in [0, 10, 20, 30, 40, 50]:
        if i < len(frames_square):
            frames_square[i].save(f"{output_dir}/square_frame_{i:04d}.png")
            frames_hexagon[i].save(f"{output_dir}/hexagon_frame_{i:04d}.png")
    
    print("\n" + "=" * 60)
    print("✅ TEST COMPLETE!")
    print("=" * 60)
    print(f"\nOutputs saved to: {output_dir}/")
    print(f"  - square_arena_test.gif    (with FAKE square map)")
    print(f"  - hexagon_arena_control.gif (with REAL hexagon map)")
    print(f"  - square_depth_map.png     (the fake depth map)")
    print(f"  - square_normal_map.png    (the fake normal map)")
    print(f"  - Individual frames: square_frame_*.png, hexagon_frame_*.png")
    print("\n🔍 WHAT TO LOOK FOR:")
    print("  - If model learned physics: Characters should behave DIFFERENTLY")
    print("    in square vs hexagon (respect different boundaries)")
    print("  - If model memorized hexagon: Characters behave THE SAME")
    print("    regardless of the condition map (ignoring the square)")


if __name__ == "__main__":
    run_square_test()


