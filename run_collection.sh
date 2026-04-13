#!/bin/bash
cd ~/neon-sumo
mkdir -p logs dataset

# Kill any existing processes
pkill -f 'uvicorn server' || true
pkill -f 'vite' || true
pkill -f 'google-chrome' || true
pkill -f Xvfb || true
sleep 2

# Start virtual display
Xvfb :99 -screen 0 1024x768x24 &
export DISPLAY=:99
sleep 2

# Start data server
~/.local/bin/uvicorn server:app --host 0.0.0.0 --port 8000 > logs/server.log 2>&1 &
sleep 3

# Start game server
npm run dev -- --host 0.0.0.0 > logs/game.log 2>&1 &
sleep 5

# Launch 10 Chrome instances with GPU
TIMESTAMP=$(date +%s)
for i in 1 2 3 4 5 6 7 8 9 10; do
    SEED=$((TIMESTAMP + i * 12345))
    SESSION="run_${TIMESTAMP}_${i}"
    
    DISPLAY=:99 google-chrome --headless=new --no-sandbox --disable-dev-shm-usage \
        --use-gl=angle --use-angle=swiftshader-webgl \
        --enable-webgl --ignore-gpu-blocklist \
        --window-size=256,256 --disable-extensions \
        "http://localhost:5173/?server=true&seed=${SEED}&session_id=${SESSION}" \
        > logs/chrome_${i}.log 2>&1 &
    
    echo "Started instance $i"
    sleep 2
done

echo "All 10 instances started!"
echo "Monitoring..."

# Monitor loop
while true; do
    sleep 300
    FRAMES=$(find ~/neon-sumo/dataset -name "*.json" 2>/dev/null | wc -l)
    echo "$(date): $FRAMES frames collected"
done

