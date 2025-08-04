#!/bin/bash

echo "Starting DataAgent Setup for Linux/Mac..."
echo

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}ERROR: Python 3 is not installed${NC}"
    echo "Please install Python 3.8+ using your package manager"
    echo "Ubuntu/Debian: sudo apt install python3 python3-pip python3-venv"
    echo "macOS: brew install python"
    exit 1
fi

echo -e "${GREEN}✓ Python found${NC}"
echo

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo -e "${RED}ERROR: Python $python_version found, but Python $required_version+ is required${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python version $python_version is compatible${NC}"
echo

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to create virtual environment${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Virtual environment created${NC}"
echo

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to activate virtual environment${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Virtual environment activated${NC}"
echo

# Upgrade pip
echo "Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo "Installing Python packages..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo -e "${RED}ERROR: Failed to install requirements${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Python packages installed${NC}"
echo

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}WARNING: Ollama is not installed${NC}"
    echo "Please install Ollama:"
    echo "curl -fsSL https://ollama.ai/install.sh | sh"
    echo "After installation, run: ollama pull mistral"
    echo
else
    echo -e "${GREEN}✓ Ollama found${NC}"
    echo
    
    # Check if Ollama service is running
    if ! pgrep -x "ollama" > /dev/null; then
        echo "Starting Ollama service..."
        ollama serve &
        sleep 3
    fi
    
    # Pull Mistral model
    echo "Downloading Mistral model (this may take a few minutes)..."
    ollama pull mistral
    if [ $? -ne 0 ]; then
        echo -e "${YELLOW}WARNING: Failed to download Mistral model${NC}"
        echo "You can try again later with: ollama pull mistral"
    else
        echo -e "${GREEN}✓ Mistral model downloaded${NC}"
    fi
fi

echo
echo "================================"
echo "    DataAgent Setup Complete!"
echo "================================"
echo
echo "To start the application:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Run the app: streamlit run app.py"
echo "3. Open browser to: http://localhost:8501"
echo
echo "For help, see INSTALLATION.md"
echo
