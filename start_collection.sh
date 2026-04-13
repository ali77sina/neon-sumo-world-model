#!/bin/bash
# =============================================================================
# Neon Sumo - Multi-Instance Data Collection Launcher
# For GCP VM deployment
# =============================================================================

set -e

# Configuration
NUM_INSTANCES=${1:-5}        # Default 5 instances (safe for 8GB RAM)
DURATION_HOURS=${2:-8}       # Default 8 hours
BASE_PORT=5173
SERVER_PORT=8000
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=============================================="
echo "🎮 NEON SUMO - Data Collection Launcher"
echo "=============================================="
echo "Instances: $NUM_INSTANCES"
echo "Duration: $DURATION_HOURS hours"
echo "Project: $PROJECT_DIR"
echo ""

# Check memory
TOTAL_MEM_KB=$(grep MemTotal /proc/meminfo 2>/dev/null | awk '{print $2}' || echo "8000000")
TOTAL_MEM_GB=$((TOTAL_MEM_KB / 1024 / 1024))
echo "💾 Available RAM: ~${TOTAL_MEM_GB}GB"

# Memory safety check (~500MB per Chrome instance)
MAX_SAFE_INSTANCES=$((TOTAL_MEM_GB * 2 - 2))
if [ "$NUM_INSTANCES" -gt "$MAX_SAFE_INSTANCES" ]; then
    echo "⚠️  Warning: $NUM_INSTANCES instances may exceed safe memory limit"
    echo "   Recommended max for ${TOTAL_MEM_GB}GB RAM: $MAX_SAFE_INSTANCES instances"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check disk space (need ~50MB per 1000 frames per instance)
DISK_FREE_GB=$(df -BG "$PROJECT_DIR" | tail -1 | awk '{print $4}' | tr -d 'G')
echo "💿 Free disk: ${DISK_FREE_GB}GB"

if [ "$DISK_FREE_GB" -lt 10 ]; then
    echo "❌ Not enough disk space! Need at least 10GB free."
    exit 1
fi

# Create logs directory
mkdir -p "$PROJECT_DIR/logs"
mkdir -p "$PROJECT_DIR/dataset"

# Kill any existing processes
echo ""
echo "🧹 Cleaning up existing processes..."
pkill -f "python.*server.py" 2>/dev/null || true
pkill -f "chromium.*neon" 2>/dev/null || true
pkill -f "chrome.*neon" 2>/dev/null || true
sleep 2

# Start the data server
echo ""
echo "🚀 Starting data collection server..."
cd "$PROJECT_DIR"
nohup python3 server.py > logs/server.log 2>&1 &
SERVER_PID=$!
echo "   Server PID: $SERVER_PID"
sleep 3

# Check server is running
if ! curl -s "http://localhost:$SERVER_PORT/status" > /dev/null; then
    echo "❌ Server failed to start! Check logs/server.log"
    exit 1
fi
echo "   ✅ Server running"

# Start the game dev server (if not already running)
echo ""
echo "🎮 Starting game server..."
cd "$PROJECT_DIR"
nohup npm run dev > logs/game.log 2>&1 &
GAME_PID=$!
echo "   Game server PID: $GAME_PID"
sleep 5

# Generate unique seeds
TIMESTAMP=$(date +%s)

# Launch Chrome instances
echo ""
echo "🌐 Launching $NUM_INSTANCES browser instances..."

PIDS=()
for i in $(seq 1 $NUM_INSTANCES); do
    SEED=$((TIMESTAMP + i * 12345))
    SESSION_ID="session_${TIMESTAMP}_${i}"
    URL="http://localhost:$BASE_PORT/?server=true&seed=$SEED&session_id=$SESSION_ID"
    
    echo "   Instance $i: seed=$SEED, session=$SESSION_ID"
    
    # Try chromium first (common on Linux), then chrome
    if command -v chromium-browser &> /dev/null; then
        CHROME_CMD="chromium-browser"
    elif command -v chromium &> /dev/null; then
        CHROME_CMD="chromium"
    elif command -v google-chrome &> /dev/null; then
        CHROME_CMD="google-chrome"
    else
        echo "❌ No Chrome/Chromium found! Install with: sudo apt install chromium-browser"
        exit 1
    fi
    
    # Launch headless Chrome
    nohup $CHROME_CMD \
        --headless \
        --disable-gpu \
        --no-sandbox \
        --disable-dev-shm-usage \
        --window-size=256,256 \
        --disable-extensions \
        --disable-background-networking \
        --js-flags="--max-old-space-size=256" \
        "$URL" \
        > "logs/chrome_$i.log" 2>&1 &
    
    PIDS+=($!)
    
    # Stagger launches to avoid thundering herd
    sleep 2
done

echo ""
echo "=============================================="
echo "✅ DATA COLLECTION STARTED"
echo "=============================================="
echo ""
echo "📊 Monitor status:"
echo "   curl http://localhost:$SERVER_PORT/status"
echo ""
echo "📁 Data saved to: $PROJECT_DIR/dataset/"
echo ""
echo "🛑 To stop collection:"
echo "   ./stop_collection.sh"
echo "   OR: pkill -f 'chromium|chrome|server.py'"
echo ""
echo "📋 Logs: $PROJECT_DIR/logs/"
echo ""

# Calculate end time
END_TIME=$(($(date +%s) + DURATION_HOURS * 3600))
END_DATE=$(date -d "@$END_TIME" 2>/dev/null || date -r "$END_TIME")
echo "⏰ Will run until: $END_DATE"
echo ""

# Save PIDs for stop script
echo "$SERVER_PID" > "$PROJECT_DIR/logs/server.pid"
echo "$GAME_PID" > "$PROJECT_DIR/logs/game.pid"
printf '%s\n' "${PIDS[@]}" > "$PROJECT_DIR/logs/chrome.pids"

# Optional: Wait and auto-stop after duration
if [ "$DURATION_HOURS" -gt 0 ]; then
    echo "💤 Running for $DURATION_HOURS hours..."
    sleep $((DURATION_HOURS * 3600))
    
    echo ""
    echo "⏰ Time's up! Stopping collection..."
    "$PROJECT_DIR/stop_collection.sh"
fi


