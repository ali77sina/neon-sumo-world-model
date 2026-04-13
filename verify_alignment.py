"""
Frame-Action Alignment Verification Script
Verifies that JSON inputs are correctly aligned with image frames.

This script performs several checks:
1. File matching: Every frame_X.json has matching frame_X_rgb.png, frame_X_depth.png, frame_X_normal.png
2. Step consistency: The 'step' field in JSON matches the filename
3. Sequence continuity: Checks for gaps in frame numbers
4. Input validity: Inputs are valid (0 or 1 values)
"""

import os
import json
import sys
from pathlib import Path

def verify_session(session_path: str) -> dict:
    """Verify alignment for a single session."""
    results = {
        "session": os.path.basename(session_path),
        "total_frames": 0,
        "missing_files": [],
        "step_mismatches": [],
        "invalid_inputs": [],
        "gaps": [],
        "passed": True
    }
    
    # Find all JSON files
    json_files = sorted(Path(session_path).glob("frame_*.json"))
    results["total_frames"] = len(json_files)
    
    if len(json_files) == 0:
        print(f"  ❌ No frames found!")
        results["passed"] = False
        return results
    
    prev_step = -1
    
    for json_file in json_files:
        # Extract step number from filename
        filename = json_file.stem  # frame_000123
        file_step = int(filename.split("_")[1])
        
        # Check for gaps
        if prev_step >= 0 and file_step != prev_step + 1:
            # Small gaps are OK due to frame skipping, but report large ones
            gap = file_step - prev_step
            if gap > 5:  # Allow up to 5 frame skip
                results["gaps"].append(f"Gap from {prev_step} to {file_step} (missing {gap-1} frames)")
        prev_step = file_step
        
        # Check matching image files exist
        rgb_file = json_file.parent / f"{filename}_rgb.png"
        depth_file = json_file.parent / f"{filename}_depth.png"
        normal_file = json_file.parent / f"{filename}_normal.png"
        
        for img_file in [rgb_file, depth_file, normal_file]:
            if not img_file.exists():
                results["missing_files"].append(str(img_file.name))
                results["passed"] = False
        
        # Load and verify JSON
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Check step matches filename
            if data.get("step") != file_step:
                results["step_mismatches"].append(
                    f"{filename}: file says {file_step}, JSON says {data.get('step')}"
                )
                results["passed"] = False
            
            # Check inputs are valid
            inputs = data.get("inputs", [])
            if len(inputs) != 5:
                results["invalid_inputs"].append(f"{filename}: expected 5 inputs, got {len(inputs)}")
                results["passed"] = False
            elif not all(i in [0, 1] for i in inputs):
                results["invalid_inputs"].append(f"{filename}: inputs contain non-binary values: {inputs}")
                results["passed"] = False
                
        except json.JSONDecodeError as e:
            results["invalid_inputs"].append(f"{filename}: JSON parse error: {e}")
            results["passed"] = False
    
    return results

def print_results(results: dict):
    """Print verification results."""
    status = "✅ PASSED" if results["passed"] else "❌ FAILED"
    print(f"\n{'='*50}")
    print(f"Session: {results['session']}")
    print(f"Status: {status}")
    print(f"Total frames: {results['total_frames']}")
    
    if results["missing_files"]:
        print(f"\n⚠️  Missing files ({len(results['missing_files'])}):")
        for f in results["missing_files"][:5]:
            print(f"    - {f}")
        if len(results["missing_files"]) > 5:
            print(f"    ... and {len(results['missing_files'])-5} more")
    
    if results["step_mismatches"]:
        print(f"\n❌ Step mismatches ({len(results['step_mismatches'])}):")
        for m in results["step_mismatches"][:5]:
            print(f"    - {m}")
    
    if results["invalid_inputs"]:
        print(f"\n❌ Invalid inputs ({len(results['invalid_inputs'])}):")
        for i in results["invalid_inputs"][:5]:
            print(f"    - {i}")
    
    if results["gaps"]:
        print(f"\n⚠️  Large gaps in sequence ({len(results['gaps'])}):")
        for g in results["gaps"][:5]:
            print(f"    - {g}")
    
    print(f"{'='*50}\n")

def sample_check(session_path: str, num_samples: int = 5):
    """Print a few sample frame-input pairs for manual verification."""
    print(f"\n📋 Sample frames from {os.path.basename(session_path)}:")
    print("-" * 40)
    
    json_files = sorted(Path(session_path).glob("frame_*.json"))
    
    # Sample evenly across the dataset
    if len(json_files) < num_samples:
        samples = json_files
    else:
        step = len(json_files) // num_samples
        samples = [json_files[i * step] for i in range(num_samples)]
    
    for json_file in samples:
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        inputs = data.get("inputs", [])
        input_names = ["W", "S", "A", "D", "Punch"]
        active = [input_names[i] for i, v in enumerate(inputs) if v == 1]
        active_str = ", ".join(active) if active else "None"
        
        print(f"  Frame {data['step']:6d}: inputs={inputs}  ({active_str})")
    
    print("-" * 40)

def main():
    dataset_dir = "dataset"
    
    if len(sys.argv) > 1:
        dataset_dir = sys.argv[1]
    
    if not os.path.exists(dataset_dir):
        print(f"❌ Dataset directory not found: {dataset_dir}")
        sys.exit(1)
    
    print("🔍 Frame-Action Alignment Verification")
    print("=" * 50)
    
    # Find all sessions
    sessions = [d for d in Path(dataset_dir).iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not sessions:
        print(f"❌ No sessions found in {dataset_dir}")
        sys.exit(1)
    
    print(f"Found {len(sessions)} session(s)\n")
    
    all_passed = True
    
    for session_dir in sorted(sessions):
        results = verify_session(str(session_dir))
        print_results(results)
        sample_check(str(session_dir))
        
        if not results["passed"]:
            all_passed = False
    
    # Final summary
    print("\n" + "=" * 50)
    if all_passed:
        print("✅ ALL SESSIONS PASSED VERIFICATION")
        print("   Frame-action alignment is correct!")
    else:
        print("❌ SOME SESSIONS FAILED VERIFICATION")
        print("   Please check the errors above.")
    print("=" * 50)
    
    sys.exit(0 if all_passed else 1)

if __name__ == "__main__":
    main()


