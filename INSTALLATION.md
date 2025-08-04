# DataAgent Installation & Setup Guide

This guide provides detailed instructions for setting up DataAgent on different operating systems.

## 📋 Prerequisites

### System Requirements
- **Operating System**: Windows 10+, macOS 10.15+, or Linux (Ubuntu 18.04+)
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space
- **Python**: 3.8 or higher
- **Internet**: Required for initial setup and Ollama model download

### Required Software
1. **Python 3.8+** - [Download from python.org](https://www.python.org/downloads/)
2. **Git** - [Download from git-scm.com](https://git-scm.com/downloads)
3. **Ollama** - [Download from ollama.ai](https://ollama.ai/)

## 🚀 Installation Methods

### Method 1: Quick Setup (Recommended)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   ```

2. **Run the setup script:**
   ```bash
   # Windows
   setup.bat
   
   # Linux/Mac
   chmod +x setup.sh
   ./setup.sh
   ```

### Method 2: Manual Setup

#### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/dataagent.git
cd dataagent
```

#### Step 2: Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (Command Prompt)
venv\Scripts\activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Linux/Mac
source venv/bin/activate
```

#### Step 3: Install Dependencies
```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

#### Step 4: Setup Ollama
```bash
# Install Ollama (visit https://ollama.ai/ for your OS)

# Pull the Mistral model
ollama pull mistral

# Verify installation
ollama list
```

#### Step 5: Verify Installation
```bash
# Test the application
streamlit run app.py
```

## 🖥️ Platform-Specific Instructions

### Windows Setup

1. **Install Python:**
   - Download from [python.org](https://www.python.org/downloads/)
   - ✅ Check "Add Python to PATH" during installation
   - Verify: `python --version`

2. **Install Git:**
   - Download from [git-scm.com](https://git-scm.com/download/win)
   - Use default settings during installation
   - Verify: `git --version`

3. **Install Ollama:**
   - Download from [ollama.ai](https://ollama.ai/download/windows)
   - Run the installer
   - Verify: `ollama --version`

4. **Setup DataAgent:**
   ```cmd
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ollama pull mistral
   streamlit run app.py
   ```

### macOS Setup

1. **Install Homebrew (if not installed):**
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```

2. **Install dependencies:**
   ```bash
   # Install Python and Git
   brew install python git
   
   # Install Ollama
   brew install ollama
   ```

3. **Setup DataAgent:**
   ```bash
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ollama pull mistral
   streamlit run app.py
   ```

### Linux (Ubuntu/Debian) Setup

1. **Update system and install dependencies:**
   ```bash
   sudo apt update
   sudo apt install python3 python3-pip python3-venv git curl
   ```

2. **Install Ollama:**
   ```bash
   curl -fsSL https://ollama.ai/install.sh | sh
   ```

3. **Setup DataAgent:**
   ```bash
   git clone https://github.com/yourusername/dataagent.git
   cd dataagent
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ollama pull mistral
   streamlit run app.py
   ```

## 🔧 Configuration

### Environment Variables (Optional)
Create a `.env` file in the project root:
```bash
# Ollama configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=mistral

# Streamlit configuration  
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=localhost

# Logging level
LOG_LEVEL=INFO
```

### Custom Configuration
Edit `config.py` to customize:
- Quality assessment thresholds
- Feature engineering parameters
- Visualization settings
- LLM timeout and parameters

## 🧪 Testing Installation

### Quick Test
```bash
# Navigate to project directory
cd dataagent

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Run a quick test
python -c "import streamlit, pandas, numpy; print('All dependencies installed successfully!')"

# Test Ollama connection
ollama list

# Start the application
streamlit run app.py
```

### Full Test with Sample Data
1. Start the application: `streamlit run app.py`
2. Open browser to `http://localhost:8501`
3. Upload the sample file: `test_sales_dataset.csv`
4. Verify all agents complete successfully
5. Check that visualizations and report are generated

## 🐛 Troubleshooting

### Common Issues

#### 1. Python not found
```bash
# Windows: Add Python to PATH
# Linux/Mac: Use python3 instead of python
python3 --version
```

#### 2. Permission denied (Linux/Mac)
```bash
chmod +x setup.sh
sudo chown -R $USER:$USER /path/to/dataagent
```

#### 3. Ollama connection failed
```bash
# Check if Ollama is running
ollama serve

# Verify model is installed
ollama list

# Test model
ollama run mistral "Hello, world!"
```

#### 4. Streamlit port in use
```bash
# Use different port
streamlit run app.py --server.port 8502

# Kill existing processes
# Windows
netstat -ano | findstr :8501
taskkill /PID <process_id> /F

# Linux/Mac
lsof -ti:8501 | xargs kill -9
```

#### 5. Memory errors
- Close other applications
- Use smaller datasets for testing
- Increase virtual memory/swap space

#### 6. Module import errors
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # or venv\Scripts\activate

# Reinstall requirements
pip install -r requirements.txt --force-reinstall
```

### Getting Help
- 📖 Check the main [README.md](README.md)
- 🐛 Report issues on [GitHub Issues](https://github.com/yourusername/dataagent/issues)
- 💬 Ask questions in [Discussions](https://github.com/yourusername/dataagent/discussions)

## 🔄 Updating DataAgent

### Update to Latest Version
```bash
# Navigate to project directory
cd dataagent

# Pull latest changes
git pull origin main

# Activate virtual environment
source venv/bin/activate  # or venv\Scripts\activate

# Update dependencies
pip install -r requirements.txt --upgrade

# Update Ollama models if needed
ollama pull mistral
```

### Version Management
```bash
# Check current version
git describe --tags

# Switch to specific version
git checkout v1.0.0

# Return to latest
git checkout main
```

## 🚀 Production Deployment

### Docker Deployment (Coming Soon)
```bash
# Build image
docker build -t dataagent .

# Run container
docker run -p 8501:8501 dataagent
```

### Environment Setup for Production
- Use production-grade WSGI server
- Configure reverse proxy (nginx)
- Set up proper logging and monitoring
- Configure secure file upload limits
- Enable HTTPS and authentication

---

**✅ Installation Complete!** 

Open your browser to `http://localhost:8501` and start analyzing your data!
