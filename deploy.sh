#!/bin/bash
# Deploy RDU Chatbot to Google Compute Engine
# Run this script from inside the cloned repo directory

set -e

echo "=== RDU Chatbot Compute Engine Deployment ==="

# 1. Install Docker if not present
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh
    sudo usermod -aG docker $USER
    echo "Docker installed. Please log out and back in, then re-run this script."
    exit 0
fi

# 2. Install Docker Compose if not present
if ! docker compose version &> /dev/null; then
    echo "Installing Docker Compose..."
    sudo apt-get update && sudo apt-get install -y docker-compose-plugin
fi

# 3. Create .env if not present
if [ ! -f ".env" ]; then
    echo "Creating .env from template..."
    cat > .env << 'EOF'
GOOGLE_API_KEY=your_actual_gemini_key_here
ADMIN_MODE=false
LOCAL_DB_PATH=/app/data/local.db
CHROMA_PATH=/app/chroma_db
PORT=8000
EOF
    echo "IMPORTANT: Edit .env and add your GOOGLE_API_KEY!"
fi

# 4. Create directories
mkdir -p chroma_db data

# 5. Build and start
echo "Building and starting containers..."
docker compose up -d --build

echo ""
echo "=== Deployment Complete ==="
VM_IP=$(curl -s http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip -H 'Metadata-Flavor: Google' 2>/dev/null || echo "<VM_IP>")
echo "App URL: http://$VM_IP"
echo "API docs: http://$VM_IP/docs"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your GOOGLE_API_KEY: nano .env"
echo "2. Restart: docker compose restart kb-api"
echo "3. View logs: docker compose logs -f kb-api"

