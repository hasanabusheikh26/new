"""
Utility functions for video processing, frame handling, and interactive features.
"""
import cv2
import os
from typing import List, Tuple, Dict, Optional, Callable
import numpy as np
from PIL import Image
import threading
import queue
import time
from datetime import datetime

# Audio imports with fallbacks
try:
    import pyttsx3
    TTS_AVAILABLE = True
except ImportError:
    print("Warning: pyttsx3 not available. Text-to-speech will be disabled.")
    TTS_AVAILABLE = False

try:
    import speech_recognition as sr
    STT_AVAILABLE = True
except ImportError:
    print("Warning: speech_recognition not available. Speech-to-text will be disabled.")
    STT_AVAILABLE = False


def extract_frames(video_path: str, frame_interval: int = 10) -> List[np.ndarray]:
    """
    Extract frames from video at specified intervals.
    
    Args:
        video_path: Path to input video file
        frame_interval: Extract every Nth frame
        
    Returns:
        List of frames as numpy arrays
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            # Convert BGR to RGB for consistency with PIL/transformers
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            
        frame_count += 1
    
    cap.release()
    return frames


def save_video_from_frames(frames: List[np.ndarray], output_path: str, fps: int = 30):
    """
    Save frames as a video file.
    
    Args:
        frames: List of frames as numpy arrays
        output_path: Path to save output video
        fps: Frames per second for output video
    """
    if not frames:
        return
    
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame in frames:
        # Convert RGB back to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()


def numpy_to_pil(frame: np.ndarray) -> Image.Image:
    """Convert numpy array to PIL Image."""
    return Image.fromarray(frame)


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    """Convert PIL Image to numpy array."""
    return np.array(image)


def get_video_info(video_path: str) -> dict:
    """
    Get video information including FPS, frame count, duration.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video metadata
    """
    cap = cv2.VideoCapture(video_path)
    
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    
    info['duration'] = info['frame_count'] / info['fps'] if info['fps'] > 0 else 0
    
    cap.release()
    return info


class AudioManager:
    """Manages text-to-speech and speech-to-text functionality."""
    
    def __init__(self):
        self.tts_engine = None
        self.stt_recognizer = None
        self.microphone = None
        
        # Initialize TTS
        if TTS_AVAILABLE:
            try:
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', 150)  # Speaking rate
                self.tts_engine.setProperty('volume', 0.9)  # Volume level
                print("✅ Text-to-Speech initialized")
            except Exception as e:
                print(f"Warning: TTS initialization failed: {e}")
                self.tts_engine = None
        
        # Initialize STT
        if STT_AVAILABLE:
            try:
                self.stt_recognizer = sr.Recognizer()
                self.microphone = sr.Microphone()
                print("✅ Speech-to-Text initialized")
            except Exception as e:
                print(f"Warning: STT initialization failed: {e}")
                self.stt_recognizer = None
    
    def speak(self, text: str, blocking: bool = False) -> bool:
        """
        Convert text to speech.
        
        Args:
            text: Text to speak
            blocking: Whether to wait for speech to complete
            
        Returns:
            True if successful, False otherwise
        """
        if not self.tts_engine or not text.strip():
            print(f"[VOICE]: {text}")  # Fallback to console
            return False
        
        try:
            if blocking:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            else:
                # Non-blocking speech in separate thread
                def speak_async():
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                
                thread = threading.Thread(target=speak_async)
                thread.daemon = True
                thread.start()
            
            print(f"[SPEAKING]: {text}")
            return True
            
        except Exception as e:
            print(f"TTS Error: {e}")
            print(f"[VOICE]: {text}")
            return False
    
    def listen(self, timeout: int = 5, phrase_timeout: int = 1) -> Optional[str]:
        """
        Listen for speech and convert to text.
        
        Args:
            timeout: Maximum time to wait for speech
            phrase_timeout: Time to wait after speech stops
            
        Returns:
            Recognized text or None if failed
        """
        if not self.stt_recognizer or not self.microphone:
            return None
        
        try:
            with self.microphone as source:
                self.stt_recognizer.adjust_for_ambient_noise(source, duration=0.5)
                print("Listening...")
                audio = self.stt_recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_timeout)
            
            print("Processing speech...")
            text = self.stt_recognizer.recognize_google(audio)
            print(f"[HEARD]: {text}")
            return text
            
        except sr.WaitTimeoutError:
            print("No speech detected")
            return None
        except sr.UnknownValueError:
            print("Could not understand speech")
            return None
        except Exception as e:
            print(f"STT Error: {e}")
            return None


class RealTimeProcessor:
    """Manages real-time video processing and frame buffering."""
    
    def __init__(self, buffer_size: int = 900):  # 30 seconds at 30fps
        self.frame_buffer = queue.Queue(maxsize=buffer_size)
        self.detection_buffer = queue.Queue(maxsize=buffer_size)
        self.is_running = False
        self.camera = None
        
        # Event system
        self.event_callbacks: Dict[str, List[Callable]] = {
            'worker_entered': [],
            'worker_left': [],
            'object_picked_up': [],
            'safety_violation': [],
            'task_completed': [],
        }
    
    def add_event_listener(self, event_type: str, callback: Callable):
        """Add callback for specific events."""
        if event_type in self.event_callbacks:
            self.event_callbacks[event_type].append(callback)
    
    def trigger_event(self, event_type: str, data: Dict):
        """Trigger event callbacks."""
        if event_type in self.event_callbacks:
            for callback in self.event_callbacks[event_type]:
                try:
                    callback(data)
                except Exception as e:
                    print(f"Event callback error: {e}")
    
    def get_recent_frames(self, count: int = 30) -> List[np.ndarray]:
        """Get recent frames from buffer."""
        frames = []
        temp_frames = []
        
        # Extract frames without losing them
        while not self.frame_buffer.empty() and len(temp_frames) < count:
            try:
                frame = self.frame_buffer.get_nowait()
                temp_frames.append(frame)
            except queue.Empty:
                break
        
        # Put frames back and return copy
        for frame in temp_frames:
            try:
                self.frame_buffer.put_nowait(frame)
            except queue.Full:
                break
        
        return temp_frames[-count:] if temp_frames else []
    
    def add_frame(self, frame: np.ndarray, detections: List[Dict]):
        """Add frame and detections to buffers."""
        try:
            if self.frame_buffer.full():
                self.frame_buffer.get_nowait()  # Remove oldest
            self.frame_buffer.put_nowait(frame.copy())
            
            if self.detection_buffer.full():
                self.detection_buffer.get_nowait()  # Remove oldest
            self.detection_buffer.put_nowait(detections.copy())
            
        except (queue.Full, queue.Empty):
            pass  # Continue if buffers are full/empty


class InteractionLogger:
    """Logs interactions and events for analysis."""
    
    def __init__(self, log_file: str = "interactions.log"):
        self.log_file = log_file
        self.log_queue = queue.Queue()
        self.logger_thread = None
        self.is_logging = False
        
    def start_logging(self):
        """Start background logging thread."""
        self.is_logging = True
        self.logger_thread = threading.Thread(target=self._logging_worker)
        self.logger_thread.daemon = True
        self.logger_thread.start()
    
    def stop_logging(self):
        """Stop logging thread."""
        self.is_logging = False
        if self.logger_thread:
            self.logger_thread.join(timeout=1)
    
    def log_interaction(self, interaction_type: str, data: Dict):
        """Log an interaction event."""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': interaction_type,
            'data': data
        }
        
        try:
            self.log_queue.put_nowait(log_entry)
        except queue.Full:
            pass  # Skip if queue is full
    
    def _logging_worker(self):
        """Background worker to write logs to file."""
        while self.is_logging:
            try:
                log_entry = self.log_queue.get(timeout=1)
                with open(self.log_file, 'a') as f:
                    f.write(f"{log_entry}\n")
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Logging error: {e}")


# Global instances for easy access
audio_manager = AudioManager()
realtime_processor = RealTimeProcessor()
interaction_logger = InteractionLogger()

