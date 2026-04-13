"""
Determinism Test - Run same seed twice, compare results
If FIXED_DT is working, identical seeds = identical outputs
"""

import os
import json
from pathlib import Path

def load_inputs(session_path: str, max_frames: int = 100) -> list:
    """Load first N frames of inputs from a session."""
    inputs = []
    for i in range(max_frames):
        json_file = Path(session_path) / f"frame_{i:06d}.json"
        if json_file.exists():
            with open(json_file) as f:
                data = json.load(f)
                inputs.append(data["inputs"])
    return inputs

def compare_sessions(session1: str, session2: str) -> bool:
    """Compare two sessions frame by frame."""
    inputs1 = load_inputs(session1)
    inputs2 = load_inputs(session2)
    
    print(f"Session 1: {len(inputs1)} frames")
    print(f"Session 2: {len(inputs2)} frames")
    
    min_len = min(len(inputs1), len(inputs2))
    
    if min_len == 0:
        print("❌ No frames to compare!")
        return False
    
    mismatches = 0
    for i in range(min_len):
        if inputs1[i] != inputs2[i]:
            mismatches += 1
            if mismatches <= 5:  # Show first 5 mismatches
                print(f"  Frame {i}: {inputs1[i]} vs {inputs2[i]}")
    
    if mismatches == 0:
        print(f"✅ DETERMINISTIC! All {min_len} frames match perfectly.")
        return True
    else:
        print(f"❌ NOT DETERMINISTIC! {mismatches}/{min_len} frames differ.")
        return False

if __name__ == "__main__":
    print("="*50)
    print("DETERMINISM TEST")
    print("="*50)
    print("\nInstructions:")
    print("1. Open: http://localhost:5173/?server=true&seed=999&session_id=test_A")
    print("2. Let it run for 10 seconds, then close the tab")
    print("3. Open: http://localhost:5173/?server=true&seed=999&session_id=test_B")
    print("4. Let it run for 10 seconds, then close the tab")
    print("5. Run this script again with: python test_determinism.py compare")
    print("\n")
    
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        session_a = "dataset/test_A"
        session_b = "dataset/test_B"
        
        if not os.path.exists(session_a) or not os.path.exists(session_b):
            print("❌ Sessions not found. Run both test sessions first.")
        else:
            compare_sessions(session_a, session_b)


