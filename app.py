"""
Enhanced Interactive Video Monitoring System with Real-Time AI Conversations
Compatible with Python 3.14! Features live detection, Q&A, task assignment, and verification.
"""
from flask import Flask, render_template_string, request, jsonify, send_file, Response
from flask_socketio import SocketIO, emit
import os
import cv2
import tempfile
import threading
import time
import base64
from io import BytesIO
from werkzeug.utils import secure_filename
from video_processor import VideoProcessor
from cosmos_inference import CosmosInference
from object_detector import ObjectDetector
from utils import audio_manager, realtime_processor, interaction_logger
import numpy as np

app = Flask(__name__)
app.config['SECRET_KEY'] = 'video-monitoring-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()

# Enable WebSocket support
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Global models and state
cosmos_model = None
video_processor = None
object_detector = None
camera = None
is_live_mode = False
live_thread = None

def initialize_models(frame_interval=10, confidence=0.5):
    """Initialize models (lazy loading)"""
    global cosmos_model, video_processor, object_detector
    
    if object_detector is None or object_detector.confidence_threshold != confidence:
        print("Initializing Enhanced Object Detector...")
        object_detector = ObjectDetector(confidence_threshold=confidence)
    
    if video_processor is None or video_processor.frame_interval != frame_interval:
        print("Initializing Video Processor...")
        video_processor = VideoProcessor(
            frame_interval=frame_interval,
            confidence_threshold=confidence
        )
    
    if cosmos_model is None:
        print("Loading Cosmos model (this may take several minutes)...")
        cosmos_model = CosmosInference()
        cosmos_model.start_background_analysis()  # Enable background processing
    
    return video_processor, cosmos_model, object_detector


def start_live_detection():
    """Start live camera detection in background thread."""
    global camera, is_live_mode, live_thread, object_detector
    
    if is_live_mode:
        return True
        
    try:
        # Initialize camera
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("Warning: Camera not available, using dummy mode")
            return False
        
        # Initialize models
        _, _, detector = initialize_models()
        
        # Start live processing thread
        is_live_mode = True
        live_thread = threading.Thread(target=live_detection_worker)
        live_thread.daemon = True
        live_thread.start()
        
        # Start logging
        interaction_logger.start_logging()
        
        print("✅ Live detection started!")
        return True
        
    except Exception as e:
        print(f"Failed to start live detection: {e}")
        return False


def stop_live_detection():
    """Stop live camera detection."""
    global is_live_mode, camera
    
    is_live_mode = False
    
    if camera:
        camera.release()
        camera = None
    
    interaction_logger.stop_logging()
    
    if cosmos_model:
        cosmos_model.stop_background_analysis()
    
    print("Live detection stopped")


def live_detection_worker():
    """Worker function for live camera detection."""
    global camera, object_detector, is_live_mode
    
    fps_counter = 0
    last_fps_time = time.time()
    
    while is_live_mode and camera and camera.isOpened():
        try:
            ret, frame = camera.read()
            if not ret:
                print("Failed to capture frame")
                time.sleep(0.1)
                continue
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Run detection
            labeled_frame, detections = object_detector.detect_and_label(frame_rgb)
            
            # Convert back to BGR for streaming
            labeled_frame_bgr = cv2.cvtColor(labeled_frame, cv2.COLOR_RGB2BGR)
            
            # Encode frame for web streaming
            _, buffer = cv2.imencode('.jpg', labeled_frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Emit to web clients
            socketio.emit('live_frame', {
                'frame': frame_b64,
                'detections': detections,
                'fps': fps_counter
            }, namespace='/live')
            
            # Calculate FPS
            fps_counter += 1
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                print(f"Live detection FPS: {fps_counter}")
                fps_counter = 0
                last_fps_time = current_time
            
            # Brief pause to prevent overload
            time.sleep(0.03)  # ~30 FPS max
            
        except Exception as e:
            print(f"Live detection error: {e}")
            time.sleep(0.5)


@socketio.on('connect', namespace='/live')
def handle_live_connect():
    print("Client connected to live feed")
    emit('status', {'message': 'Connected to live feed'})


@socketio.on('disconnect', namespace='/live')  
def handle_live_disconnect():
    print("Client disconnected from live feed")


@socketio.on('start_live', namespace='/live')
def handle_start_live():
    """Start live detection when requested."""
    success = start_live_detection()
    emit('status', {
        'message': 'Live detection started' if success else 'Failed to start camera',
        'live_mode': success
    })


@socketio.on('stop_live', namespace='/live')
def handle_stop_live():
    """Stop live detection when requested."""
    stop_live_detection()
    emit('status', {'message': 'Live detection stopped', 'live_mode': False})


@socketio.on('ask_question', namespace='/live')
def handle_ask_question(data):
    """Handle question from user to worker."""
    worker_id = data.get('worker_id')
    question = data.get('question')
    
    if not worker_id or not question:
        emit('error', {'message': 'Worker ID and question required'})
        return
    
    # Get recent frames
    recent_frames = realtime_processor.get_recent_frames(5)
    if not recent_frames:
        emit('error', {'message': 'No recent frames available'})
        return
    
    try:
        # Queue the question for background processing
        cosmos_model.queue_analysis(
            recent_frames,
            f"Ask Worker-{worker_id}: {question}",
            mode='conversation'
        )
        
        emit('status', {'message': f'Question sent to Worker-{worker_id}'})
        
    except Exception as e:
        emit('error', {'message': f'Failed to ask question: {e}'})


@socketio.on('give_task', namespace='/live')
def handle_give_task(data):
    """Handle task assignment to worker."""
    worker_id = data.get('worker_id')
    task = data.get('task')
    
    if not worker_id or not task:
        emit('error', {'message': 'Worker ID and task required'})
        return
    
    # Get recent frames
    recent_frames = realtime_processor.get_recent_frames(3)
    if not recent_frames:
        emit('error', {'message': 'No recent frames available'})
        return
    
    try:
        # Give task instruction through Cosmos
        result = cosmos_model.give_task_instruction(worker_id, task, recent_frames)
        
        emit('task_assigned', {
            'worker_id': worker_id,
            'task': task,
            'instruction': result['answer'],
            'reasoning': result['reasoning']
        })
        
    except Exception as e:
        emit('error', {'message': f'Failed to assign task: {e}'})


@socketio.on('verify_task', namespace='/live')
def handle_verify_task(data):
    """Handle task verification request."""
    worker_id = data.get('worker_id')
    
    if not worker_id:
        emit('error', {'message': 'Worker ID required'})
        return
    
    # Get recent frames
    recent_frames = realtime_processor.get_recent_frames(10)
    if not recent_frames:
        emit('error', {'message': 'No recent frames available'})
        return
    
    try:
        # Verify task completion
        result = cosmos_model.verify_task_completion(worker_id, recent_frames)
        
        emit('task_verified', {
            'worker_id': worker_id,
            'verification': result['answer'],
            'reasoning': result['reasoning']
        })
        
    except Exception as e:
        emit('error', {'message': f'Failed to verify task: {e}'})


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Interactive AI Video Monitoring System</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.2/socket.io.js"></script>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 16px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }
        header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        header h1 { font-size: 2.5em; margin-bottom: 10px; }
        header p { opacity: 0.9; font-size: 1.1em; }
        .content { padding: 40px; }
        .section { margin-bottom: 30px; }
        .section-title {
            font-size: 1.5em;
            font-weight: bold;
            margin-bottom: 15px;
            color: #333;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .emoji { font-size: 1.2em; }
        .form-group { margin-bottom: 20px; }
        label {
            display: block;
            font-weight: 600;
            margin-bottom: 8px;
            color: #555;
        }
        input[type="file"],
        input[type="text"],
        input[type="number"],
        textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #ddd;
            border-radius: 8px;
            font-size: 1em;
            transition: border-color 0.3s;
        }
        input:focus, textarea:focus {
            outline: none;
            border-color: #667eea;
        }
        textarea { min-height: 80px; resize: vertical; }
        .settings-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 40px;
            border: none;
            border-radius: 8px;
            font-size: 1.1em;
            font-weight: bold;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
            width: 100%;
        }
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(102, 126, 234, 0.4);
        }
        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }
        #status {
            margin-top: 20px;
            padding: 15px;
            border-radius: 8px;
            display: none;
        }
        .status-processing { background: #fff3cd; border-left: 4px solid #ffc107; }
        .status-success { background: #d4edda; border-left: 4px solid #28a745; }
        .status-error { background: #f8d7da; border-left: 4px solid #dc3545; }
        .results {
            margin-top: 30px;
            display: none;
        }
        .result-box {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
        }
        .result-box h3 {
            margin-bottom: 15px;
            color: #333;
        }
        .result-box pre {
            white-space: pre-wrap;
            word-wrap: break-word;
            background: white;
            padding: 15px;
            border-radius: 6px;
            border: 1px solid #ddd;
            max-height: 400px;
            overflow-y: auto;
        }
        video {
            width: 100%;
            max-width: 800px;
            border-radius: 8px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }
        .spinner {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(102,126,234,.3);
            border-radius: 50%;
            border-top-color: #667eea;
            animation: spin 1s ease-in-out infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        .info-box {
            background: #e7f3ff;
            border-left: 4px solid #2196F3;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .info-box ul {
            list-style-position: inside;
            margin-top: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🎥 Interactive AI Video Monitoring</h1>
            <p>Real-Time Conversations with Cosmos-Reason1-7B & YOLOv8</p>
            <div style="margin-top: 15px;">
                <button id="toggleLive" class="btn" style="background: #28a745; width: auto; padding: 10px 20px;">
                    🔴 Start Live Mode
                </button>
                <span id="liveStatus" style="color: #fff; margin-left: 15px;">Live mode off</span>
            </div>
        </header>
        
        <div class="content">
            <!-- Live Video Section -->
            <div class="section" id="liveSection" style="display: none;">
                <div class="section-title">
                    <span class="emoji">📡</span>
                    Live Video Feed & Interaction
                </div>
                <div class="live-container" style="display: grid; grid-template-columns: 2fr 1fr; gap: 20px;">
                    <div>
                        <canvas id="liveVideo" style="width: 100%; max-width: 800px; border-radius: 8px; background: #000;"></canvas>
                        <div id="detectionStatus" style="margin-top: 10px; color: #666;">Waiting for live feed...</div>
                    </div>
                    <div class="interaction-panel" style="background: #f8f9fa; padding: 20px; border-radius: 8px;">
                        <h3>🗣️ AI Interaction</h3>
                        
                        <div style="margin: 15px 0;">
                            <label>Worker ID:</label>
                            <select id="workerSelect" style="width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #ddd;">
                                <option value="">Select worker...</option>
                            </select>
                        </div>
                        
                        <div style="margin: 15px 0;">
                            <label>Ask Question:</label>
                            <input type="text" id="questionInput" placeholder="What's your name?" style="width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #ddd;">
                            <button onclick="askQuestion()" style="width: 100%; margin-top: 8px; padding: 8px; background: #007bff; color: white; border: none; border-radius: 4px;">Ask</button>
                        </div>
                        
                        <div style="margin: 15px 0;">
                            <label>Give Task:</label>
                            <input type="text" id="taskInput" placeholder="Move the box to zone A" style="width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #ddd;">
                            <button onclick="giveTask()" style="width: 100%; margin-top: 8px; padding: 8px; background: #ffc107; color: black; border: none; border-radius: 4px;">Assign Task</button>
                        </div>
                        
                        <div style="margin: 15px 0;">
                            <button onclick="verifyTask()" style="width: 100%; padding: 8px; background: #28a745; color: white; border: none; border-radius: 4px;">Verify Task Completion</button>
                        </div>
                        
                        <div id="conversationLog" style="margin-top: 20px; max-height: 300px; overflow-y: auto; background: white; padding: 10px; border-radius: 4px; font-size: 0.9em;">
                            <div style="color: #999;">Conversation log will appear here...</div>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Batch Processing Section -->
            <div class="info-box" id="batchInfo">
                <strong>📋 Two Modes Available:</strong>
                <ul>
                    <li><strong>Live Mode:</strong> Real-time camera, AI conversations, task assignment</li>
                    <li><strong>Batch Mode:</strong> Upload videos for analysis (scroll down)</li>
                </ul>
            </div>
            
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="section">
                    <div class="section-title">
                        <span class="emoji">📤</span>
                        Upload Video
                    </div>
                    <div class="form-group">
                        <label for="video">Video File (MP4, AVI, MOV)</label>
                        <input type="file" id="video" name="video" accept="video/*" required>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-title">
                        <span class="emoji">❓</span>
                        Your Question
                    </div>
                    <div class="form-group">
                        <label for="query">What do you want to know?</label>
                        <textarea id="query" name="query" placeholder="e.g., Which worker picked up the dropped box?" required></textarea>
                    </div>
                </div>
                
                <div class="section">
                    <div class="section-title">
                        <span class="emoji">⚙️</span>
                        Settings (Optional)
                    </div>
                    <div class="settings-grid">
                        <div class="form-group">
                            <label for="frame_interval">Frame Interval</label>
                            <input type="number" id="frame_interval" name="frame_interval" value="10" min="1" max="30">
                        </div>
                        <div class="form-group">
                            <label for="confidence">Confidence</label>
                            <input type="number" id="confidence" name="confidence" value="0.5" min="0.1" max="0.9" step="0.05">
                        </div>
                        <div class="form-group">
                            <label for="max_frames">Max Frames for AI</label>
                            <input type="number" id="max_frames" name="max_frames" value="8" min="4" max="16" step="2">
                        </div>
                    </div>
                </div>
                
                <button type="submit" class="btn" id="submitBtn">
                    🚀 Process Video
                </button>
            </form>
            
            <div id="status"></div>
            
            <div class="results" id="results">
                <div class="section">
                    <div class="section-title">
                        <span class="emoji">📊</span>
                        Results
                    </div>
                    
                    <div class="result-box">
                        <h3>📼 Processed Video (with IDs)</h3>
                        <video id="processedVideo" controls></video>
                    </div>
                    
                    <div class="result-box">
                        <h3>💭 AI Reasoning</h3>
                        <pre id="reasoning"></pre>
                    </div>
                    
                    <div class="result-box">
                        <h3>✅ Answer</h3>
                        <pre id="answer"></pre>
                    </div>
                    
                    <div class="result-box">
                        <h3>📋 Detection Summary</h3>
                        <pre id="detections"></pre>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // WebSocket connection for live features
        const socket = io('/live');
        let liveMode = false;
        let canvas, ctx;
        
        // Initialize when page loads
        document.addEventListener('DOMContentLoaded', function() {
            canvas = document.getElementById('liveVideo');
            ctx = canvas.getContext('2d');
            canvas.width = 800;
            canvas.height = 600;
            
            setupSocketEvents();
            setupUIEvents();
        });
        
        function setupSocketEvents() {
            // Live frame updates
            socket.on('live_frame', (data) => {
                displayLiveFrame(data);
                updateDetections(data.detections);
                document.getElementById('detectionStatus').textContent = `Live • FPS: ${data.fps}`;
            });
            
            // Status updates
            socket.on('status', (data) => {
                showStatus(data.message, 'info');
                if (data.live_mode !== undefined) {
                    updateLiveMode(data.live_mode);
                }
            });
            
            // Error handling
            socket.on('error', (data) => {
                showStatus(data.message, 'error');
            });
            
            // Task assignment feedback
            socket.on('task_assigned', (data) => {
                addToConversationLog(`🎯 Task assigned to Worker-${data.worker_id}`, data.instruction);
            });
            
            // Task verification feedback
            socket.on('task_verified', (data) => {
                addToConversationLog(`✅ Task verification for Worker-${data.worker_id}`, data.verification);
            });
        }
        
        function setupUIEvents() {
            // Toggle live mode
            document.getElementById('toggleLive').addEventListener('click', toggleLiveMode);
            
            // Batch form submission
            const form = document.getElementById('uploadForm');
            if (form) {
                form.addEventListener('submit', handleBatchSubmission);
            }
        }
        
        function toggleLiveMode() {
            if (liveMode) {
                socket.emit('stop_live');
            } else {
                socket.emit('start_live');
            }
        }
        
        function updateLiveMode(enabled) {
            liveMode = enabled;
            const toggleBtn = document.getElementById('toggleLive');
            const liveSection = document.getElementById('liveSection');
            const liveStatus = document.getElementById('liveStatus');
            
            if (enabled) {
                toggleBtn.textContent = '🟢 Stop Live Mode';
                toggleBtn.style.background = '#dc3545';
                liveSection.style.display = 'block';
                liveStatus.textContent = 'Live mode active';
            } else {
                toggleBtn.textContent = '🔴 Start Live Mode';
                toggleBtn.style.background = '#28a745';
                liveSection.style.display = 'none';
                liveStatus.textContent = 'Live mode off';
            }
        }
        
        function displayLiveFrame(data) {
            const img = new Image();
            img.onload = function() {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
            };
            img.src = 'data:image/jpeg;base64,' + data.frame;
        }
        
        function updateDetections(detections) {
            const workerSelect = document.getElementById('workerSelect');
            
            // Clear existing options except first
            while (workerSelect.children.length > 1) {
                workerSelect.removeChild(workerSelect.lastChild);
            }
            
            // Add currently detected workers
            detections.forEach(det => {
                if (det.class === 'worker' || det.class === 'child') {
                    const option = document.createElement('option');
                    option.value = det.id;
                    option.textContent = `${det.label} (conf: ${det.confidence.toFixed(2)})`;
                    workerSelect.appendChild(option);
                }
            });
        }
        
        function askQuestion() {
            const workerSelect = document.getElementById('workerSelect');
            const questionInput = document.getElementById('questionInput');
            
            const workerId = workerSelect.value;
            const question = questionInput.value.trim();
            
            if (!workerId) {
                showStatus('Please select a worker first', 'error');
                return;
            }
            
            if (!question) {
                showStatus('Please enter a question', 'error');
                return;
            }
            
            // Send question via WebSocket
            socket.emit('ask_question', {
                worker_id: parseInt(workerId),
                question: question
            });
            
            addToConversationLog(`❓ You asked Worker-${workerId}`, question);
            questionInput.value = '';
        }
        
        function giveTask() {
            const workerSelect = document.getElementById('workerSelect');
            const taskInput = document.getElementById('taskInput');
            
            const workerId = workerSelect.value;
            const task = taskInput.value.trim();
            
            if (!workerId) {
                showStatus('Please select a worker first', 'error');
                return;
            }
            
            if (!task) {
                showStatus('Please enter a task description', 'error');
                return;
            }
            
            // Send task via WebSocket
            socket.emit('give_task', {
                worker_id: parseInt(workerId),
                task: task
            });
            
            addToConversationLog(`📋 You assigned task to Worker-${workerId}`, task);
            taskInput.value = '';
        }
        
        function verifyTask() {
            const workerSelect = document.getElementById('workerSelect');
            const workerId = workerSelect.value;
            
            if (!workerId) {
                showStatus('Please select a worker first', 'error');
                return;
            }
            
            // Send verification request
            socket.emit('verify_task', {
                worker_id: parseInt(workerId)
            });
            
            addToConversationLog(`🔍 Verifying task completion for Worker-${workerId}`, 'Checking...');
        }
        
        function addToConversationLog(title, message) {
            const log = document.getElementById('conversationLog');
            const timestamp = new Date().toLocaleTimeString();
            
            const entry = document.createElement('div');
            entry.innerHTML = `
                <div style="border-bottom: 1px solid #eee; padding: 8px 0;">
                    <strong>${title}</strong> <small style="color: #999;">${timestamp}</small><br>
                    <div style="margin-top: 4px; color: #666;">${message}</div>
                </div>
            `;
            
            log.appendChild(entry);
            log.scrollTop = log.scrollHeight;
            
            // Remove first element if too many entries
            if (log.children.length > 50) {
                log.removeChild(log.children[1]); // Skip the initial placeholder
            }
        }
        
        function showStatus(message, type = 'info') {
            const statusDiv = document.getElementById('status');
            statusDiv.style.display = 'block';
            
            statusDiv.className = `status-${type === 'error' ? 'error' : (type === 'success' ? 'success' : 'processing')}`;
            statusDiv.textContent = message;
            
            // Auto-hide after 5 seconds for non-error messages
            if (type !== 'error') {
                setTimeout(() => {
                    statusDiv.style.display = 'none';
                }, 5000);
            }
        }
        
        // Batch processing (original functionality)
        async function handleBatchSubmission(e) {
            e.preventDefault();
            
            const form = e.target;
            const status = document.getElementById('status');
            const results = document.getElementById('results');
            const submitBtn = document.getElementById('submitBtn');
            
            // Show processing status
            status.className = 'status-processing';
            status.style.display = 'block';
            status.innerHTML = '<div class="spinner"></div> Processing video... This may take several minutes.';
            results.style.display = 'none';
            submitBtn.disabled = true;
            
            // Create form data
            const formData = new FormData(form);
            
            try {
                const response = await fetch('/process', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    // Show success
                    status.className = 'status-success';
                    status.innerHTML = '✅ Processing complete!';
                    
                    // Show results
                    results.style.display = 'block';
                    document.getElementById('processedVideo').src = '/video/' + data.video_filename;
                    document.getElementById('reasoning').textContent = data.reasoning;
                    document.getElementById('answer').textContent = data.answer;
                    document.getElementById('detections').textContent = data.detections;
                    
                    // Scroll to results
                    results.scrollIntoView({ behavior: 'smooth' });
                } else {
                    // Show error
                    status.className = 'status-error';
                    status.innerHTML = '❌ Error: ' + data.error;
                }
            } catch (error) {
                status.className = 'status-error';
                status.innerHTML = '❌ Error: ' + error.message;
            } finally {
                submitBtn.disabled = false;
            }
        }
        
        // Quick-access buttons for common questions
        const quickQuestions = [
            "What's your name?",
            "Do you have safety equipment?", 
            "Can you show me your ID badge?",
            "Are you ready for your next task?"
        ];
        
        const quickTasks = [
            "Move the red box to zone A",
            "Sort the items by color",
            "Check inventory in aisle 3",
            "Clean up the work area"
        ];
        
        // Add quick buttons (called after page loads)
        function addQuickButtons() {
            const questionContainer = document.querySelector('#questionInput').parentNode;
            const taskContainer = document.querySelector('#taskInput').parentNode;
            
            // Quick question buttons
            quickQuestions.forEach(q => {
                const btn = document.createElement('button');
                btn.textContent = q;
                btn.onclick = () => document.getElementById('questionInput').value = q;
                btn.style.cssText = 'margin: 2px; padding: 4px 8px; background: #e9ecef; border: 1px solid #ddd; border-radius: 4px; font-size: 0.8em; cursor: pointer;';
                questionContainer.appendChild(btn);
            });
            
            // Quick task buttons
            quickTasks.forEach(t => {
                const btn = document.createElement('button');
                btn.textContent = t;
                btn.onclick = () => document.getElementById('taskInput').value = t;
                btn.style.cssText = 'margin: 2px; padding: 4px 8px; background: #fff3cd; border: 1px solid #ffc107; border-radius: 4px; font-size: 0.8em; cursor: pointer;';
                taskContainer.appendChild(btn);
            });
        }
        
        // Initialize quick buttons after DOM loads
        setTimeout(addQuickButtons, 100);
    </script>
</body>
</html>
"""

def initialize_models(frame_interval=10, confidence=0.5):
    """Initialize models (lazy loading)"""
    global cosmos_model, video_processor
    
    if video_processor is None or video_processor.frame_interval != frame_interval:
        video_processor = VideoProcessor(
            frame_interval=frame_interval,
            confidence_threshold=confidence
        )
    
    if cosmos_model is None:
        print("Loading Cosmos model (first time only)...")
        cosmos_model = CosmosInference()
    
    return video_processor, cosmos_model


@app.route('/')
def index():
    """Render main page"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/process', methods=['POST'])
def process_video():
    """Process uploaded video"""
    try:
        # Get uploaded file
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video file uploaded'})
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'success': False, 'error': 'No video file selected'})
        
        # Get parameters
        query = request.form.get('query', '')
        frame_interval = int(request.form.get('frame_interval', 10))
        confidence = float(request.form.get('confidence', 0.5))
        max_frames = int(request.form.get('max_frames', 8))
        
        if not query:
            return jsonify({'success': False, 'error': 'Please enter a question'})
        
        # Save uploaded file
        filename = secure_filename(video_file.filename)
        temp_input = os.path.join(app.config['UPLOAD_FOLDER'], f'input_{filename}')
        temp_output = os.path.join(app.config['UPLOAD_FOLDER'], f'processed_{filename}')
        video_file.save(temp_input)
        
        print(f"Processing: {filename}")
        print(f"Query: {query}")
        
        # Initialize models
        vprocessor, cosmos = initialize_models(frame_interval, confidence)
        
        # Process video
        print("Step 1: Video processing with object detection...")
        output_video, processed_frames, all_detections = vprocessor.process_video(
            temp_input,
            output_path=temp_output,
            progress_callback=lambda msg: print(f"  {msg}")
        )
        
        # Generate detection summary
        detection_summary = vprocessor.get_detection_summary(all_detections)
        
        # Analyze with AI
        print("Step 2: AI analysis...")
        result = cosmos.analyze_video(
            processed_frames,
            query,
            max_frames=max_frames
        )
        
        # Clean up input file
        if os.path.exists(temp_input):
            os.remove(temp_input)
        
        print("Processing complete!")
        
        return jsonify({
            'success': True,
            'video_filename': os.path.basename(temp_output),
            'reasoning': result['reasoning'],
            'answer': result['answer'],
            'detections': detection_summary
        })
        
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"Error: {error_detail}")
        return jsonify({'success': False, 'error': str(e)})


@app.route('/video/<filename>')
def serve_video(filename):
    """Serve processed video"""
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(video_path):
        return send_file(video_path, mimetype='video/mp4')
    return "Video not found", 404


if __name__ == '__main__':
    print("=" * 70)
    print("🎥 INTERACTIVE AI VIDEO MONITORING SYSTEM")
    print("=" * 70)
    print()
    print("🚀 Features:")
    print("  • Real-time camera detection with AI conversations")
    print("  • Ask questions to workers and get AI responses") 
    print("  • Give task instructions and verify completion")
    print("  • Batch video processing and analysis")
    print("  • Text-to-speech for audio feedback")
    print()
    print("🌐 Starting enhanced Flask server with WebSocket support...")
    print()
    print("Open your browser and go to:")
    print("  → http://localhost:7860")
    print()
    print("📋 Usage:")
    print("  1. Click 'Start Live Mode' for real-time interaction")
    print("  2. OR upload videos for batch analysis")
    print("  3. Select workers and ask questions or give tasks")
    print("  4. AI will speak responses and track task completion")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 70)
    
    try:
        # Run with SocketIO support
        socketio.run(app, host='0.0.0.0', port=7860, debug=False, allow_unsafe_werkzeug=True)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        stop_live_detection()
        print("✅ Server stopped safely")
