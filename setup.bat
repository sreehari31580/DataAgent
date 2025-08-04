@echo off
echo Starting DataAgent Setup for Windows...
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo ✓ Python found
echo.

REM Create virtual environment
echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

echo ✓ Virtual environment created
echo.

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo ✓ Virtual environment activated
echo.

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo Installing Python packages...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install requirements
    pause
    exit /b 1
)

echo ✓ Python packages installed
echo.

REM Check if Ollama is installed
ollama --version >nul 2>&1
if errorlevel 1 (
    echo WARNING: Ollama is not installed
    echo Please install Ollama from https://ollama.ai/
    echo After installation, run: ollama pull mistral
    echo.
) else (
    echo ✓ Ollama found
    echo.
    
    REM Pull Mistral model
    echo Downloading Mistral model (this may take a few minutes)...
    ollama pull mistral
    if errorlevel 1 (
        echo WARNING: Failed to download Mistral model
        echo You can try again later with: ollama pull mistral
    ) else (
        echo ✓ Mistral model downloaded
    )
)

echo.
echo ================================
echo    DataAgent Setup Complete!
echo ================================
echo.
echo To start the application:
echo 1. Activate virtual environment: venv\Scripts\activate
echo 2. Run the app: streamlit run app.py
echo 3. Open browser to: http://localhost:8501
echo.
echo For help, see INSTALLATION.md
echo.
pause
