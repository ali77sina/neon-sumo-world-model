#!/bin/bash
# =============================================================================
# Deploy Neon Sumo to GCP VM and start data collection
# =============================================================================

set -e

# Configuration - EDIT THESE
VM_NAME="neon-sumo-collector"
ZONE="us-central1-a"
MACHINE_TYPE="e2-standard-4"  # 4 vCPU, 16GB RAM (~10 instances safe)
DISK_SIZE="100GB"
NUM_INSTANCES=8
DURATION_HOURS=8

echo "=============================================="
echo "🚀 GCP Deployment for Neon Sumo"
echo "=============================================="

# Check if VM exists
if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" &>/dev/null; then
    echo "VM '$VM_NAME' already exists."
    read -p "Start collection on existing VM? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 0
    fi
else
    echo "Creating VM: $VM_NAME ($MACHINE_TYPE)..."
    
    gcloud compute instances create "$VM_NAME" \
        --zone="$ZONE" \
        --machine-type="$MACHINE_TYPE" \
        --boot-disk-size="$DISK_SIZE" \
        --image-family="ubuntu-2204-lts" \
        --image-project="ubuntu-os-cloud" \
        --tags="http-server" \
        --metadata=startup-script='#!/bin/bash
            apt-get update
            apt-get install -y nodejs npm chromium-browser python3-pip
            pip3 install fastapi uvicorn aiofiles pydantic
        '
    
    echo "⏳ Waiting for VM to be ready..."
    sleep 60
fi

# Get VM IP
VM_IP=$(gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --format='get(networkInterfaces[0].accessConfigs[0].natIP)')
echo "VM IP: $VM_IP"

# Copy project files
echo ""
echo "📦 Uploading project files..."
gcloud compute scp --zone="$ZONE" --recurse \
    --exclude="node_modules" \
    --exclude="dataset" \
    --exclude=".git" \
    ./ "$VM_NAME":~/neon-sumo/

# Install dependencies and start
echo ""
echo "🔧 Installing dependencies..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --command="
    cd ~/neon-sumo
    npm install
    pip3 install -r requirements.txt
"

# Start collection
echo ""
echo "🎮 Starting data collection..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --command="
    cd ~/neon-sumo
    nohup ./start_collection.sh $NUM_INSTANCES $DURATION_HOURS > collection.log 2>&1 &
    sleep 5
    echo ''
    echo 'Collection started! Check status:'
    curl -s http://localhost:8000/status | python3 -m json.tool
"

echo ""
echo "=============================================="
echo "✅ DEPLOYMENT COMPLETE"
echo "=============================================="
echo ""
echo "📊 Check status:"
echo "   gcloud compute ssh $VM_NAME --zone=$ZONE --command='curl http://localhost:8000/status'"
echo ""
echo "📥 Download data when done:"
echo "   gcloud compute scp --zone=$ZONE --recurse $VM_NAME:~/neon-sumo/dataset ./dataset-from-vm"
echo ""
echo "🛑 Stop collection:"
echo "   gcloud compute ssh $VM_NAME --zone=$ZONE --command='cd ~/neon-sumo && ./stop_collection.sh'"
echo ""
echo "💀 Delete VM when done:"
echo "   gcloud compute instances delete $VM_NAME --zone=$ZONE"


