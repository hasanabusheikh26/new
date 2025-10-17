# 🎥 Video Monitoring System with Cosmos-Reason1-7B

An intelligent video analysis system that detects and tracks objects (workers, children, dangerous items) in videos, then uses NVIDIA's Cosmos-Reason1-7B model to answer questions about what happened.

## Features

- 🎯 **Object Detection & ID Assignment**: Automatically detects and labels people, objects
- 🧠 **AI-Powered Reasoning**: Uses Cosmos-Reason1-7B for intelligent video understanding
- 🖥️ **User-Friendly UI**: Gradio-based web interface for easy interaction
- ⚡ **GPU Accelerated**: Optimized for CUDA when available
- 📊 **Detailed Analysis**: Provides reasoning process and final answers

## System Requirements

### Hardware
- **Minimum**: 16GB RAM, CPU (slow processing)
- **Recommended**: 16GB+ RAM, NVIDIA GPU with 8GB+ VRAM
- **Storage**: ~20GB for models

### Software
- Python 3.8 or higher
- CUDA 11.8+ (for GPU support)

## Installation

### 1. Clone or Navigate to Project Directory

```bash
cd /Users/has/Desktop/Dev/video_test
```

### 2. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First run will download models:
- YOLOv8: ~6MB (automatic)
- Cosmos-Reason1-7B: ~14GB (automatic on first use)

## Usage

### 1. Start the Application

```bash
python app.py
```

### 2. Open Web Interface

The application will start a web server. Open your browser to:
```
http://localhost:7860
```

### 3. Use the Interface

1. **Upload a video** using the upload button
2. **Enter your question** (e.g., "Which worker picked up the dropped box?")
3. **Adjust settings** (optional):
   - Frame Interval: Process every N frames (higher = faster but may miss details)
   - Confidence Threshold: Detection sensitivity
   - Max Frames: Number of frames to analyze with AI
4. **Click "Process Video"** and wait for results

### 4. View Results

The system will display:
- **Processed Video**: Video with overlaid IDs on detected objects
- **Reasoning**: AI's thought process with reference to IDs
- **Answer**: Final answer to your question
- **Detections**: Summary of all detected objects

## Example Queries

- "Which worker picked up the dropped box?"
- "What dangerous objects are present in the warehouse?"
- "Did any child enter the restricted area?"
- "How many workers are in the video?"
- "What is worker-2 doing?"

## Configuration

### Advanced Settings in UI

- **Frame Interval**: 1-30 (default: 10)
  - Lower = more frames analyzed = slower but more detailed
  - Higher = fewer frames = faster but may miss events

- **Detection Confidence**: 0.1-0.9 (default: 0.5)
  - Lower = more detections (may include false positives)
  - Higher = fewer but more confident detections

- **Max Frames for Model**: 4-16 (default: 8)
  - Limited by Cosmos model context window
  - Evenly samples from processed frames

### Modifying Code

Edit these files for customization:

- `object_detector.py`: Change detection classes, colors, ID assignment logic
- `cosmos_inference.py`: Modify system prompt, generation parameters
- `app.py`: Customize UI, add features
- `video_processor.py`: Adjust processing pipeline

## Project Structure

```
video_test/
├── app.py                  # Gradio UI (main entry point)
├── object_detector.py      # YOLOv8 detection & ID overlay
├── video_processor.py      # Video processing pipeline
├── cosmos_inference.py     # Cosmos model integration
├── utils.py               # Helper functions
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Troubleshooting

### Model Download Issues

If model download fails:
```bash
# Pre-download Cosmos model
python -c "from transformers import AutoProcessor, AutoModelForVision2Seq; AutoProcessor.from_pretrained('nvidia/Cosmos-Reason1-7B'); AutoModelForVision2Seq.from_pretrained('nvidia/Cosmos-Reason1-7B')"
```

### GPU Not Detected

Check CUDA installation:
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Out of Memory Errors

- Reduce `Max Frames for Model` (try 4)
- Increase `Frame Interval` (try 20-30)
- Close other applications
- Use CPU mode (slower but works)

### Video Format Issues

If video doesn't load, convert it:
```bash
ffmpeg -i input_video.mov -c:v libx264 -c:a aac output_video.mp4
```

## Performance Tips

1. **GPU Usage**: Ensure CUDA is available for 10-20x speedup
2. **Frame Sampling**: Start with high frame interval (20) for testing
3. **Video Length**: Shorter videos (30-60 seconds) process faster
4. **Resolution**: Lower resolution videos process faster

## Technical Details

### Detection Classes

The system can detect:
- **People**: Automatically classified as workers or children based on size
- **Objects**: Knives, boxes, bottles, scissors, and more (COCO dataset classes)

### ID Assignment

- Each detected object gets a unique ID: `class-number` (e.g., `worker-1`, `knife-2`)
- IDs persist across frames in the same video
- Colors indicate class: Green=worker, Orange=child, Red=knife, etc.

### Cosmos Model

- **Model**: NVIDIA Cosmos-Reason1-7B
- **Purpose**: Vision-language reasoning
- **Output Format**: Structured with `<think>` reasoning and `<answer>` sections
- **Context**: Can process multiple frames simultaneously

## System Prompt

The system uses this prompt for Cosmos:

```
You are a helpful warehouse monitoring system. The provided video is a processed clip where each worker is overlaid with an ID. You must refer to the worker based on the ID overlaid on the worker in the video.
<think>
your reasoning, with reference to worker IDs shown in the video
</think>
<answer>
your answer, with reference to worker IDs shown in the video
</answer>
```

## License

This project uses:
- YOLOv8 (AGPL-3.0)
- NVIDIA Cosmos-Reason1-7B (check NVIDIA license)
- Gradio (Apache 2.0)
- Transformers (Apache 2.0)

## Support

For issues or questions:
1. Check troubleshooting section
2. Review logs in terminal
3. Ensure all dependencies are installed correctly

## Future Enhancements

Possible improvements:
- Multi-camera support
- Real-time streaming
- Custom object classes
- Database for historical queries
- Alert system for dangerous situations
- Export reports as PDF

---

**Built with**: Python, PyTorch, Transformers, YOLOv8, Gradio, OpenCV

