"""
Fast parallel preprocessing with async image loading + batched VAE
"""

import os
import json
import torch
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from diffusers import AutoencoderKL
import torchvision.transforms as T
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading

DATASET_DIR = "dataset"
OUTPUT_DIR = "processed"
CHUNK_SIZE = 1000
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
BATCH_SIZE = 64
NUM_WORKERS = 8  # Parallel image loaders

def get_all_frames(dataset_dir):
    frames = []
    for session_dir in sorted(Path(dataset_dir).iterdir()):
        if not session_dir.is_dir():
            continue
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
                    'rgb': str(rgb_path),
                    'depth': str(depth_path),
                    'normal': str(normal_path),
                    'json': str(json_path),
                })
    return frames

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def load_single_frame(frame_info):
    """Load a single frame's data (runs in thread pool)"""
    try:
        rgb = Image.open(frame_info['rgb']).convert("RGB")
        rgb_tensor = transform(rgb)
        
        depth = Image.open(frame_info['depth']).convert("RGB").resize((32, 32), Image.NEAREST)
        normal = Image.open(frame_info['normal']).convert("RGB").resize((32, 32), Image.NEAREST)
        depth_t = T.ToTensor()(depth)
        normal_t = T.ToTensor()(normal)
        cond = torch.cat([depth_t, normal_t], dim=0)
        
        with open(frame_info['json'], 'r') as f:
            action = torch.tensor(json.load(f)['inputs'], dtype=torch.float32)
        
        return rgb_tensor, cond, action
    except:
        return None

def process_gpu(gpu_id, frames, start_chunk_idx):
    device = f"cuda:{gpu_id}"
    print(f"[GPU {gpu_id}] Loading VAE on {device}...")
    
    vae = AutoencoderKL.from_pretrained(VAE_MODEL, torch_dtype=torch.float16)
    vae = vae.to(device)
    vae.eval()
    
    latents_list, conds_list, actions_list = [], [], []
    chunk_idx = start_chunk_idx
    
    # Process in batches with parallel loading
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        for batch_start in tqdm(range(0, len(frames), BATCH_SIZE), desc=f"GPU {gpu_id}", position=gpu_id):
            batch_frames = frames[batch_start:batch_start + BATCH_SIZE]
            
            # Load batch in parallel
            results = list(executor.map(load_single_frame, batch_frames))
            results = [r for r in results if r is not None]
            
            if not results:
                continue
            
            rgb_tensors = [r[0] for r in results]
            conds = [r[1] for r in results]
            actions = [r[2] for r in results]
            
            # Batch encode with VAE
            rgb_batch = torch.stack(rgb_tensors).to(device, dtype=torch.float16)
            
            with torch.no_grad():
                latents = vae.encode(rgb_batch).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
            latents = latents.cpu().float()
            
            for i in range(len(results)):
                latents_list.append(latents[i])
                conds_list.append(conds[i])
                actions_list.append(actions[i])
            
            # Save chunk when full
            while len(latents_list) >= CHUNK_SIZE:
                chunk_data = {
                    'latents': torch.stack(latents_list[:CHUNK_SIZE]),
                    'conds': torch.stack(conds_list[:CHUNK_SIZE]),
                    'actions': torch.stack(actions_list[:CHUNK_SIZE])
                }
                chunk_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_idx:04d}.pt")
                torch.save(chunk_data, chunk_path)
                print(f"\n[GPU {gpu_id}] Saved {chunk_path}")
                chunk_idx += 1
                latents_list = latents_list[CHUNK_SIZE:]
                conds_list = conds_list[CHUNK_SIZE:]
                actions_list = actions_list[CHUNK_SIZE:]
    
    # Save remaining
    if latents_list:
        chunk_data = {
            'latents': torch.stack(latents_list),
            'conds': torch.stack(conds_list),
            'actions': torch.stack(actions_list)
        }
        chunk_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_idx:04d}.pt")
        torch.save(chunk_data, chunk_path)
        print(f"\n[GPU {gpu_id}] Saved {chunk_path}")

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Scanning dataset...")
    frames = get_all_frames(DATASET_DIR)
    print(f"Found {len(frames)} frames")
    print(f"Batch size: {BATCH_SIZE}, Workers: {NUM_WORKERS}")
    
    mid = len(frames) // 2
    frames_gpu0 = frames[:mid]
    frames_gpu1 = frames[mid:]
    
    print(f"GPU 0: {len(frames_gpu0)} frames")
    print(f"GPU 1: {len(frames_gpu1)} frames")
    
    from multiprocessing import Process
    
    p0 = Process(target=process_gpu, args=(0, frames_gpu0, 0))
    p1 = Process(target=process_gpu, args=(1, frames_gpu1, 500))
    
    p0.start()
    p1.start()
    p0.join()
    p1.join()
    
    print("\n✅ Done!")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
