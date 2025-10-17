# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# or: venv\Scripts\activate  # Windows

# Install packages
pip install -r requirements.txt
```

### Step 2: Test Installation (Optional but Recommended)

```bash
python test_system.py
```

This will verify:
- ✅ All packages installed
- ✅ CUDA availability (GPU)
- ✅ YOLOv8 model works
- ✅ Custom modules load
- ✅ Cosmos model (optional, downloads ~14GB)

### Step 3: Launch Application

```bash
# Start web interface (Flask - works with Python 3.14!)
python app.py

# OR use command line
python app_simple.py your_video.mp4 "Your question here"
```

Then open your browser to: **http://localhost:7860**

---

## 📹 Using the App

1. **Upload a video** (MP4, AVI, MOV formats)
2. **Ask a question** like:
   - "Which worker picked up the dropped box?"
   - "What dangerous objects are visible?"
   - "How many people are in the video?"
3. **Click "Process Video"** and wait
4. **View results**:
   - Processed video with ID labels
   - AI reasoning
   - Final answer

---

## ⚙️ Adjusting Settings

- **Frame Interval**: Higher = faster, but may miss details
  - Start with: 10-15
  - For short clips: 5-10
  - For long videos: 20-30

- **Confidence Threshold**: Higher = fewer detections
  - Start with: 0.5
  - More detections: 0.3
  - Fewer false positives: 0.7

- **Max Frames**: Number of frames sent to AI
  - Default: 8 (balanced)
  - Faster: 4
  - More context: 12-16

---

## 🐛 Troubleshooting

### "CUDA out of memory"
- Reduce Max Frames to 4
- Increase Frame Interval to 20+
- Close other applications

### "Video won't load"
- Convert to MP4: `ffmpeg -i input.mov -c:v libx264 output.mp4`
- Try shorter video first

### "Model download failed"
- Check internet connection
- Ensure ~20GB free disk space
- Try manual download (see README)

### "Slow processing"
- Normal on CPU (10-20x slower than GPU)
- Reduce video length
- Increase Frame Interval

---

## 📊 Performance Expectations

| Setup | 30-sec Video | Notes |
|-------|-------------|-------|
| GPU (good) | ~1-2 min | Fast, recommended |
| GPU (low VRAM) | ~3-5 min | Reduce settings |
| CPU | ~10-30 min | Very slow, but works |

First run adds:
- YOLOv8 download: ~10 seconds
- Cosmos download: ~5-10 minutes (one-time)

---

## 💡 Pro Tips

1. **Start Small**: Test with 10-30 second clips first
2. **GPU Matters**: 10-20x faster than CPU
3. **Frame Interval**: Balance between speed and accuracy
4. **Clear Questions**: Be specific about what you want to know
5. **ID References**: Ask about specific worker IDs in follow-ups

---

## 🎯 Example Workflow

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Launch app
python app.py

# 3. In browser (http://localhost:7860):
#    - Upload video
#    - Query: "Which worker picked up the box?"
#    - Settings: Frame Interval=10, Confidence=0.5, Max Frames=8
#    - Click "Process Video"

# 4. Wait for results (1-5 minutes)

# 5. Review:
#    - Watch processed video with IDs
#    - Read AI's reasoning
#    - See final answer
```

---

## 📚 Need More Help?

- Full documentation: `README.md`
- Test installation: `python test_system.py`
- System architecture: See plan file

**Ready to start? Run:** `python app.py`

