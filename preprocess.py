"""
Preprocess Neon Sumo dataset for diffusion model training.
Encodes RGB frames to VAE latents and prepares conditioning data.
"""

import os
import json
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from diffusers import AutoencoderKL
import torchvision.transforms as T
import torch.nn.functional as F

# Configuration
DATASET_DIR = "dataset"
OUTPUT_DIR = "processed"
CHUNK_SIZE = 1000
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_vae():
    """Load the VAE model"""
    print(f"Loading VAE from {VAE_MODEL}...")
    vae = AutoencoderKL.from_pretrained(VAE_MODEL)
    vae = vae.to(DEVICE)
    vae.eval()
    print(f"VAE loaded on {DEVICE}")
    return vae

def encode_rgb(vae, image_path):
    """Encode RGB image to VAE latent (4x32x32)"""
    img = Image.open(image_path).convert("RGB")
    
    # Transform to tensor and normalize to [-1, 1]
    transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        latent = vae.encode(img_tensor).latent_dist.sample()
        latent = latent * vae.config.scaling_factor
    
    return latent.squeeze(0).cpu()  # (4, 32, 32)

def process_depth_normal(image_path, size=32):
    """Resize depth/normal to 32x32 and normalize to 0-1"""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((size, size), Image.NEAREST)
    
    # Convert to tensor and normalize to 0-1
    tensor = T.ToTensor()(img)  # (3, 32, 32)
    return tensor

def load_action(json_path):
    """Load action from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return torch.tensor(data['inputs'], dtype=torch.float32)  # [W, S, A, D, Punch]

def get_all_frames(dataset_dir):
    """Get all frame paths sorted by session and frame number"""
    frames = []
    
    for session_dir in sorted(Path(dataset_dir).iterdir()):
        if not session_dir.is_dir():
            continue
            
        # Find all unique frame numbers
        frame_nums = set()
        for f in session_dir.iterdir():
            if f.name.endswith('.json') and f.name.startswith('frame_'):
                frame_num = f.name.replace('frame_', '').replace('.json', '')
                frame_nums.add(frame_num)
        
        for frame_num in sorted(frame_nums):
            rgb_path = session_dir / f"frame_{frame_num}_rgb.png"
            depth_path = session_dir / f"frame_{frame_num}_depth.png"
            normal_path = session_dir / f"frame_{frame_num}_normal.png"
            json_path = session_dir / f"frame_{frame_num}.json"
            
            if all(p.exists() for p in [rgb_path, depth_path, normal_path, json_path]):
                frames.append({
                    'rgb': rgb_path,
                    'depth': depth_path,
                    'normal': normal_path,
                    'json': json_path,
                    'session': session_dir.name,
                    'frame': frame_num
                })
    
    return frames

def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load VAE
    vae = load_vae()
    
    # Get all frames
    print(f"Scanning {DATASET_DIR}...")
    frames = get_all_frames(DATASET_DIR)
    print(f"Found {len(frames)} complete frames")
    
    if len(frames) == 0:
        print("No frames found!")
        return
    
    # Process in chunks
    chunk_idx = 0
    latents_list = []
    conds_list = []
    actions_list = []
    
    for frame_info in tqdm(frames, desc="Processing frames"):
        try:
            # Encode RGB to latent
            latent = encode_rgb(vae, frame_info['rgb'])
            
            # Process depth and normal
            depth = process_depth_normal(frame_info['depth'])
            normal = process_depth_normal(frame_info['normal'])
            
            # Concatenate depth and normal as conditioning (6, 32, 32)
            cond = torch.cat([depth, normal], dim=0)
            
            # Load action
            action = load_action(frame_info['json'])
            
            latents_list.append(latent)
            conds_list.append(cond)
            actions_list.append(action)
            
            # Save chunk when full
            if len(latents_list) >= CHUNK_SIZE:
                chunk_data = {
                    'latents': torch.stack(latents_list),  # (N, 4, 32, 32)
                    'conds': torch.stack(conds_list),      # (N, 6, 32, 32)
                    'actions': torch.stack(actions_list)   # (N, 5)
                }
                
                chunk_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_idx:04d}.pt")
                torch.save(chunk_data, chunk_path)
                print(f"\nSaved {chunk_path} ({len(latents_list)} frames)")
                
                chunk_idx += 1
                latents_list = []
                conds_list = []
                actions_list = []
                
        except Exception as e:
            print(f"\nError processing {frame_info['rgb']}: {e}")
            continue
    
    # Save remaining frames
    if latents_list:
        chunk_data = {
            'latents': torch.stack(latents_list),
            'conds': torch.stack(conds_list),
            'actions': torch.stack(actions_list)
        }
        
        chunk_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_idx:04d}.pt")
        torch.save(chunk_data, chunk_path)
        print(f"\nSaved {chunk_path} ({len(latents_list)} frames)")
    
    print(f"\n✅ Done! Processed {len(frames)} frames into {chunk_idx + 1} chunks")
    print(f"Output saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()

