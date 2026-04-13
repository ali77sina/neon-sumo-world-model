"""
Neon Sumo Data Collection Server
Receives frames (RGB, Depth, Normal) and inputs from the game
Saves them to disk in an organized folder structure
"""

import os
import base64
import asyncio
import aiofiles
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

app = FastAPI(title="Neon Sumo Data Server")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Base directory for datasets
DATASET_DIR = "dataset"

class FrameData(BaseModel):
    session_id: str
    step: int
    rgb: str  # Base64 encoded PNG
    depth: str  # Base64 encoded PNG
    normal: str  # Base64 encoded PNG
    inputs: list[int]  # [W, S, A, D, Punch] as 0/1

class SessionStart(BaseModel):
    session_id: str
    seed: int
    timestamp: Optional[str] = None

# Track active sessions
active_sessions = {}

@app.post("/session/start")
async def start_session(data: SessionStart):
    """Initialize a new data collection session"""
    session_dir = os.path.join(DATASET_DIR, data.session_id)
    os.makedirs(session_dir, exist_ok=True)
    
    active_sessions[data.session_id] = {
        "seed": data.seed,
        "start_time": datetime.now().isoformat(),
        "frames_saved": 0
    }
    
    # Save session metadata
    metadata_path = os.path.join(session_dir, "metadata.txt")
    async with aiofiles.open(metadata_path, 'w') as f:
        await f.write(f"session_id: {data.session_id}\n")
        await f.write(f"seed: {data.seed}\n")
        await f.write(f"start_time: {active_sessions[data.session_id]['start_time']}\n")
    
    print(f"📁 Session started: {data.session_id} (seed={data.seed})")
    return {"status": "ok", "session_id": data.session_id}

@app.post("/frame")
async def save_frame(data: FrameData):
    """Save a single frame's data (RGB, Depth, Normal, Inputs)"""
    session_dir = os.path.join(DATASET_DIR, data.session_id)
    
    # Create session dir if it doesn't exist
    if not os.path.exists(session_dir):
        os.makedirs(session_dir, exist_ok=True)
    
    step_str = f"{data.step:06d}"  # Zero-padded step number
    
    # Decode and save images concurrently
    async def save_image(filename: str, base64_data: str):
        # Remove data URL prefix if present
        if "," in base64_data:
            base64_data = base64_data.split(",")[1]
        
        image_bytes = base64.b64decode(base64_data)
        filepath = os.path.join(session_dir, filename)
        async with aiofiles.open(filepath, 'wb') as f:
            await f.write(image_bytes)
    
    # Save inputs as JSON
    async def save_inputs():
        import json
        filepath = os.path.join(session_dir, f"frame_{step_str}.json")
        input_data = {
            "step": data.step,
            "inputs": data.inputs  # [W, S, A, D, Punch]
        }
        async with aiofiles.open(filepath, 'w') as f:
            await f.write(json.dumps(input_data))
    
    # Run all saves concurrently
    await asyncio.gather(
        save_image(f"frame_{step_str}_rgb.png", data.rgb),
        save_image(f"frame_{step_str}_depth.png", data.depth),
        save_image(f"frame_{step_str}_normal.png", data.normal),
        save_inputs()
    )
    
    # Update session stats
    if data.session_id in active_sessions:
        active_sessions[data.session_id]["frames_saved"] += 1
    
    return {"status": "ok", "step": data.step}

@app.post("/session/end")
async def end_session(data: dict):
    """End a data collection session"""
    session_id = data.get("session_id")
    if session_id in active_sessions:
        session = active_sessions[session_id]
        print(f"✅ Session ended: {session_id} ({session['frames_saved']} frames)")
        del active_sessions[session_id]
    return {"status": "ok"}

@app.get("/status")
async def get_status():
    """Get server status and active sessions"""
    return {
        "status": "running",
        "active_sessions": len(active_sessions),
        "sessions": active_sessions
    }

@app.get("/")
async def root():
    return {
        "name": "Neon Sumo Data Server",
        "endpoints": [
            "POST /session/start - Start a new session",
            "POST /frame - Save frame data",
            "POST /session/end - End a session",
            "GET /status - Server status"
        ]
    }

if __name__ == "__main__":
    print("🎮 Neon Sumo Data Collection Server")
    print("=" * 40)
    os.makedirs(DATASET_DIR, exist_ok=True)
    uvicorn.run(app, host="0.0.0.0", port=8000)


