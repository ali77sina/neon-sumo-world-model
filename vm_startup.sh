#!/bin/bash
# VM Startup Script for Neon Sumo Data Collection
# This runs automatically when the VM starts

LOG_DIR=/home/alikavoosi/neon-sumo/logs
mkdir -p $LOG_DIR

exec > >(tee -a $LOG_DIR/startup.log) 2>&1
echo "=========================================="
echo "Starting Neon Sumo Data Collection"
echo "Time: $(date)"
echo "=========================================="

cd /home/alikavoosi/neon-sumo

# Start virtual display
echo "Starting Xvfb..."
Xvfb :99 -screen 0 1024x768x24 &
export DISPLAY=:99
sleep 3

# Start Python data server
echo "Starting data server..."
export PATH=$PATH:/home/alikavoosi/.local/bin
nohup python3 server.py > $LOG_DIR/server.log 2>&1 &
sleep 3

# Start game server
echo "Starting game server..."
nohup npm run dev -- --host 0.0.0.0 > $LOG_DIR/game.log 2>&1 &
sleep 5

# Verify servers are running
echo "Checking servers..."
curl -s http://localhost:8000/status || echo "Data server not responding"
curl -s http://localhost:5173/ | head -1 || echo "Game server not responding"

# Launch 10 Chrome instances
echo ""
echo "Launching 10 Chrome instances..."
TIMESTAMP=$(date +%s)

for i in $(seq 1 10); do
    SEED=$((TIMESTAMP + i * 12345))
    SESSION_ID="run_${TIMESTAMP}_${i}"
    URL="http://localhost:5173/?server=true&seed=${SEED}&session_id=${SESSION_ID}"
    
    echo "  Instance $i: seed=$SEED session=$SESSION_ID"
    
    DISPLAY=:99 google-chrome \
        --headless=new \
        --no-sandbox \
        --disable-dev-shm-usage \
        --disable-gpu \
        --use-gl=swiftshader \
        --window-size=256,256 \
        --disable-extensions \
        --disable-background-networking \
        --disable-sync \
        "$URL" > $LOG_DIR/chrome_$i.log 2>&1 &
    
    sleep 3
done

echo ""
echo "All instances launched!"
echo "Monitoring data collection..."

# Monitor loop - log status every 5 minutes
while true; do
    sleep 300
    echo ""
    echo "=== Status at $(date) ==="
    curl -s http://localhost:8000/status
    echo ""
    
    # Count total frames
    TOTAL_FRAMES=$(find /home/alikavoosi/neon-sumo/dataset -name "*.json" 2>/dev/null | wc -l)
    echo "Total frames collected: $TOTAL_FRAMES"
    
    # Check if Chrome is still running
    CHROME_COUNT=$(pgrep -c chromium || echo 0)
    echo "Chrome processes: $CHROME_COUNT"
    
    if [ "$CHROME_COUNT" -eq 0 ]; then
        echo "WARNING: No Chrome processes running! Restarting..."
        # Could add restart logic here
    fi
done

