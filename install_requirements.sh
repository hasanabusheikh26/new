#!/bin/bash
# Installation script for Apple Silicon Macs with newer Python versions

echo "=================================="
echo "Installing Dependencies"
echo "=================================="
echo ""

# Check if in virtual environment
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  Not in a virtual environment!"
    echo "Run: source venv/bin/activate"
    echo ""
    read -p "Continue anyway? (y/n): " response
    if [ "$response" != "y" ]; then
        exit 1
    fi
fi

echo "Python version: $(python3 --version)"
echo "Architecture: $(uname -m)"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo ""

# Install PyTorch (Apple Silicon optimized)
echo "Installing PyTorch for Apple Silicon..."
echo "This may take a few minutes..."
pip install torch torchvision torchaudio

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ PyTorch installation failed!"
    echo ""
    echo "Trying alternative method (nightly build)..."
    pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cpu
    
    if [ $? -ne 0 ]; then
        echo ""
        echo "❌ Still failed. Your Python version (3.14) might be too new."
        echo ""
        echo "Solutions:"
        echo "  1. Use Python 3.11 or 3.12 instead"
        echo "  2. Wait for PyTorch to support Python 3.14"
        echo ""
        echo "To use Python 3.11:"
        echo "  brew install python@3.11"
        echo "  python3.11 -m venv venv"
        echo "  source venv/bin/activate"
        echo "  ./install_requirements.sh"
        exit 1
    fi
fi

echo "✅ PyTorch installed successfully!"
echo ""

# Install other requirements
echo "Installing other dependencies..."
pip install transformers>=4.40.0
pip install gradio>=4.0.0
pip install opencv-python>=4.8.0
pip install ultralytics>=8.0.0
pip install Pillow>=10.0.0
pip install numpy>=1.26.0
pip install accelerate>=0.20.0
pip install python-dotenv>=1.0.0

if [ $? -ne 0 ]; then
    echo "❌ Some packages failed to install"
    exit 1
fi

echo ""
echo "=================================="
echo "✅ Installation Complete!"
echo "=================================="
echo ""
echo "Test installation with: python test_system.py"
echo "Start application with: python app.py"
echo ""

