# 🐍 Python Version Fix

## Problem
Python 3.14 is too new! Some packages (Gradio, pydantic) can't compile against it yet.

## ✅ Quick Solution - Use Command Line Version

**The system works!** Just use the simpler version:

```bash
# Test the command-line version (works with Python 3.14)
python app_simple.py your_video.mp4 "Which worker picked up the box?"
```

## 🔧 Full Solution - Use Python 3.11 or 3.12

For the **full Gradio web interface**, install an older Python version:

### Option 1: Using pyenv (Recommended)

```bash
# Install pyenv if you don't have it
brew install pyenv

# Install Python 3.12
pyenv install 3.12.7
pyenv local 3.12.7

# Create new virtual environment
python -m venv venv_312
source venv_312/bin/activate

# Install all packages (should work now!)
pip install -r requirements.txt

# Run full web interface
python app.py
```

### Option 2: Using Homebrew

```bash
# Install Python 3.12
brew install python@3.12

# Create virtual environment
python3.12 -m venv venv_312
source venv_312/bin/activate

# Install packages
pip install -r requirements.txt

# Run app
python app.py
```

### Option 3: Download from python.org

1. Go to https://python.org/downloads/
2. Download Python 3.12.x
3. Install it
4. Use `python3.12` command instead of `python3`

## 📋 What Works With Each Version

| Feature | Python 3.14 | Python 3.12 |
|---------|-------------|-------------|
| ✅ Video Processing | ✓ | ✓ |
| ✅ Object Detection | ✓ | ✓ |
| ✅ Cosmos AI Model | ✓ | ✓ |
| ✅ Command Line Interface | ✓ | ✓ |
| ❌ Gradio Web Interface | ✗ | ✓ |

## 🚀 Recommended Workflow

### For Testing (Python 3.14 - Current Setup)
```bash
# Use command line version
python app_simple.py video.mp4 "Your question here"
```

### For Full Experience (Python 3.12)
```bash
# Switch to Python 3.12
pyenv local 3.12.7
source venv_312/bin/activate
pip install -r requirements.txt

# Use web interface
python app.py
# Open: http://localhost:7860
```

## 🐛 Why This Happens

- **pydantic-core**: Written in Rust, needs compilation
- **PyO3**: The Rust-Python bridge doesn't support Python 3.14 yet
- **Gradio**: Depends on pydantic, so it breaks too

This is normal with bleeding-edge Python versions!

## 💡 Pro Tip

Keep Python 3.12 for projects and Python 3.14 for experimentation:

```bash
# Set Python 3.12 for this project
pyenv local 3.12.7

# Use Python 3.14 globally
pyenv global 3.14.0
```
