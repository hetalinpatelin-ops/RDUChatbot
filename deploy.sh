#!/bin/bash
# Deploy RDU Chatbot to Google Compute Engine
# Run this script ON the VM after SSH'ing in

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

# 3. Clone repo (if not already done)
if [ ! -d "/home/$USER/kb-chatbot" ]; then
    echo "Cloning repository..."
    git clone https://github.com/hetalinpatelin-ops/RDUChatbot.git /home/$USER/kb-chatbot
fi

cd /home/$USER/kb-chatbot

# 4. Create .env from example
if [ ! -f ".env" ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
    echo "IMPORTANT: Edit .env and add your GOOGLE_API_KEY!"
fi

# 5. Create directories
mkdir -p chroma_db data

# 6. Build and start
echo "Building and starting containers..."
docker compose up -d --build

echo ""
echo "=== Deployment Complete ==="
echo "App URL: http://$(curl -s http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip -H 'Metadata-Flavor: Google')"
echo "API docs: http://<VM_IP>/docs"
echo ""
echo "Next steps:"
echo "1. Edit .env and add your GOOGLE_API_KEY"
echo "2. Restart: docker compose restart kb-api"
echo "3. View logs: docker compose logs -f kb-api"
