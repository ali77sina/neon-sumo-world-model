#!/bin/bash
# Stop all data collection processes

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "🛑 Stopping data collection..."

# Kill Chrome instances
if [ -f "$PROJECT_DIR/logs/chrome.pids" ]; then
    while read pid; do
        kill "$pid" 2>/dev/null && echo "   Killed Chrome $pid"
    done < "$PROJECT_DIR/logs/chrome.pids"
fi

# Kill server
if [ -f "$PROJECT_DIR/logs/server.pid" ]; then
    kill "$(cat $PROJECT_DIR/logs/server.pid)" 2>/dev/null && echo "   Killed server"
fi

# Kill game server
if [ -f "$PROJECT_DIR/logs/game.pid" ]; then
    kill "$(cat $PROJECT_DIR/logs/game.pid)" 2>/dev/null && echo "   Killed game server"
fi

# Cleanup any stragglers
pkill -f "python.*server.py" 2>/dev/null || true
pkill -f "chromium.*localhost" 2>/dev/null || true
pkill -f "chrome.*localhost" 2>/dev/null || true

# Show final stats
echo ""
echo "📊 Final dataset stats:"
if [ -d "$PROJECT_DIR/dataset" ]; then
    NUM_SESSIONS=$(find "$PROJECT_DIR/dataset" -maxdepth 1 -type d | wc -l)
    TOTAL_SIZE=$(du -sh "$PROJECT_DIR/dataset" 2>/dev/null | cut -f1)
    echo "   Sessions: $((NUM_SESSIONS - 1))"
    echo "   Total size: $TOTAL_SIZE"
fi

echo ""
echo "✅ Collection stopped"


