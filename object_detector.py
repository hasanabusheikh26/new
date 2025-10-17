"""
Enhanced object detection with worker tracking, event detection, and real-time interaction.
Detects people, objects (knife, box, etc.), overlays IDs, and tracks interactions.
"""
import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict, Optional, Set
import torch
import time
from collections import defaultdict, deque
import math
from utils import realtime_processor, audio_manager, interaction_logger


class ObjectDetector:
    """Enhanced object detector with tracking, events, and real-time interaction."""
    
    def __init__(self, model_name: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the enhanced object detector.
        
        Args:
            model_name: YOLOv8 model to use (yolov8n.pt, yolov8s.pt, etc.)
            confidence_threshold: Minimum confidence for detections
        """
        print(f"Loading Enhanced YOLO model: {model_name}")
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Enhanced tracking system
        self.object_id_counter = {}  # Counter for each class
        self.active_tracks = {}  # Active object tracking: {track_id: track_info}
        self.track_history = defaultdict(deque)  # Position history for each track
        self.frame_count = 0
        self.last_detection_time = time.time()
        
        # Interaction tracking
        self.worker_interactions = defaultdict(list)  # Track worker actions
        self.object_states = {}  # Track object positions and states
        self.conversation_state = {}  # Track ongoing conversations with workers
        
        # Event detection parameters
        self.min_movement_threshold = 30  # pixels
        self.interaction_distance_threshold = 100  # pixels
        self.track_retention_frames = 30  # How long to keep lost tracks
        
        # Enhanced classes for warehouse monitoring
        self.relevant_classes = {
            0: 'person',      # Can be worker or child
            39: 'bottle',
            41: 'cup', 
            43: 'knife',
            44: 'spoon',
            45: 'bowl',
            46: 'banana',
            47: 'apple',
            73: 'laptop',
            76: 'scissors',
            # Warehouse specific additions
            32: 'suitcase',   # Could be boxes
            26: 'handbag',    # Workers carrying items
            27: 'tie',        # Worker identification
            # Add more as needed
        }
        
        # Question bank for interactive mode
        self.questions = {
            'greeting': [
                "Hello! What is your name?",
                "Good morning! Could you please state your name?", 
                "Hi there! I'm your AI assistant. What should I call you?"
            ],
            'safety_check': [
                "Do you have your safety equipment with you?",
                "Are you wearing proper protective gear?",
                "Please confirm you have your safety badge visible."
            ],
            'task_instruction': [
                "Please move the {object} to {location}.",
                "Can you relocate the {object} from {from_location} to {to_location}?",
                "Your task is to transfer the {object} to the designated {location}."
            ],
            'verification': [
                "Did you complete the task correctly?",
                "Can you confirm the {object} is now in the right position?",
                "Is the task finished to your satisfaction?"
            ]
        }
        
        # Initialize event system
        self._setup_event_system()
        
    def _setup_event_system(self):
        """Setup event listeners for interactions."""
        # Register event handlers
        realtime_processor.add_event_listener('worker_entered', self._on_worker_entered)
        realtime_processor.add_event_listener('worker_left', self._on_worker_left)
        realtime_processor.add_event_listener('object_picked_up', self._on_object_interaction)
        realtime_processor.add_event_listener('safety_violation', self._on_safety_violation)
        
    def _on_worker_entered(self, data: Dict):
        """Handle worker entering the scene."""
        worker_id = data['worker_id']
        
        # Greet the worker
        greeting = f"Hello Worker {worker_id}! Welcome to the monitoring zone."
        audio_manager.speak(greeting)
        
        # Log the interaction
        interaction_logger.log_interaction('worker_entered', data)
        
        # Ask for name if new worker
        if worker_id not in self.conversation_state:
            self.conversation_state[worker_id] = {'stage': 'greeting', 'waiting_for_response': True}
            question = "What is your name?"
            audio_manager.speak(question)
            
    def _on_worker_left(self, data: Dict):
        """Handle worker leaving the scene."""
        worker_id = data['worker_id'] 
        
        # Say goodbye
        goodbye = f"Goodbye Worker {worker_id}! Have a safe day."
        audio_manager.speak(goodbye)
        
        # Clean up conversation state
        if worker_id in self.conversation_state:
            del self.conversation_state[worker_id]
            
        interaction_logger.log_interaction('worker_left', data)
        
    def _on_object_interaction(self, data: Dict):
        """Handle worker interacting with objects."""
        worker_id = data['worker_id']
        object_type = data['object_type']
        
        # Provide feedback based on object type
        if object_type == 'knife':
            warning = f"Worker {worker_id}, please handle the knife carefully!"
            audio_manager.speak(warning)
        elif object_type in ['box', 'suitcase']:
            instruction = f"Worker {worker_id}, please move that item to the designated area."
            audio_manager.speak(instruction)
            
        interaction_logger.log_interaction('object_interaction', data)
        
    def _on_safety_violation(self, data: Dict):
        """Handle safety violations."""
        audio_manager.speak("Safety alert! Please follow proper procedures.", blocking=True)
        interaction_logger.log_interaction('safety_violation', data)
    
    def detect_and_label(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Enhanced detection with tracking, events, and real-time interaction.
        
        Args:
            frame: Input frame (RGB format)
            
        Returns:
            Tuple of (labeled_frame, detections_list)
        """
        self.frame_count += 1
        current_time = time.time()
        
        # Run YOLO detection
        results = self.model(frame, conf=self.confidence_threshold, device=self.device)
        
        labeled_frame = frame.copy()
        current_detections = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            
            for box in boxes:
                # Extract detection info
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                
                # Get class name
                class_name = self.model.names[class_id]
                
                # Enhanced person classification
                if class_name == 'person':
                    bbox_area = (x2 - x1) * (y2 - y1)
                    bbox_ratio = (y2 - y1) / (x2 - x1) if (x2 - x1) > 0 else 0
                    
                    # More sophisticated worker/child detection
                    if bbox_area < 40000 or bbox_ratio < 1.5:  # Adjust thresholds
                        class_name = 'child'
                    else:
                        class_name = 'worker'
                
                # Enhanced tracking system
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                detection_info = {
                    'class': class_name,
                    'bbox': (x1, y1, x2, y2),
                    'center': (center_x, center_y),
                    'confidence': confidence,
                    'frame': self.frame_count,
                    'timestamp': current_time
                }
                
                # Try to match with existing tracks
                track_id = self._match_to_existing_track(detection_info)
                if track_id is None:
                    track_id = self._create_new_track(detection_info)
                else:
                    self._update_existing_track(track_id, detection_info)
                
                # Create enhanced label
                label = f"{class_name}-{track_id}"
                
                # Check for interactions and events
                self._check_for_events(track_id, detection_info)
                
                # Draw enhanced visualization
                color = self._get_color_for_class(class_name)
                self._draw_enhanced_detection(labeled_frame, detection_info, label, color, track_id)
                
                # Store enhanced detection info
                enhanced_detection = {
                    'class': class_name,
                    'id': track_id,
                    'label': label,
                    'bbox': (x1, y1, x2, y2),
                    'center': (center_x, center_y),
                    'confidence': confidence,
                    'track_info': self.active_tracks.get(track_id, {}),
                    'interactions': self.worker_interactions.get(track_id, []),
                    'conversation_state': self.conversation_state.get(track_id, {})
                }
                current_detections.append(enhanced_detection)
        
        # Update tracking and cleanup old tracks
        self._cleanup_old_tracks(current_time)
        
        # Add frame to real-time processor
        realtime_processor.add_frame(frame, current_detections)
        
        return labeled_frame, current_detections
    
    def _match_to_existing_track(self, detection_info: Dict) -> Optional[int]:
        """Match detection to existing track based on position and class."""
        detection_center = detection_info['center']
        detection_class = detection_info['class']
        
        best_match_id = None
        best_distance = float('inf')
        
        for track_id, track_info in self.active_tracks.items():
            if track_info['class'] != detection_class:
                continue
                
            if track_info['last_seen_frame'] < self.frame_count - 5:  # Skip old tracks
                continue
                
            track_center = track_info['center']
            distance = math.sqrt(
                (detection_center[0] - track_center[0]) ** 2 +
                (detection_center[1] - track_center[1]) ** 2
            )
            
            if distance < 150 and distance < best_distance:  # Adjust threshold as needed
                best_distance = distance
                best_match_id = track_id
        
        return best_match_id
    
    def _create_new_track(self, detection_info: Dict) -> int:
        """Create new track for unmatched detection."""
        class_name = detection_info['class']
        
        # Generate new track ID
        if class_name not in self.object_id_counter:
            self.object_id_counter[class_name] = 0
        
        self.object_id_counter[class_name] += 1
        track_id = self.object_id_counter[class_name]
        
        # Create track info
        self.active_tracks[track_id] = {
            'class': class_name,
            'center': detection_info['center'],
            'bbox': detection_info['bbox'],
            'created_frame': self.frame_count,
            'last_seen_frame': self.frame_count,
            'created_time': detection_info['timestamp'],
            'last_seen_time': detection_info['timestamp'],
            'total_detections': 1,
            'confidence_history': [detection_info['confidence']],
        }
        
        # Initialize track history
        self.track_history[track_id] = deque(maxlen=50)
        self.track_history[track_id].append(detection_info['center'])
        
        # Trigger new worker event
        if class_name in ['worker', 'child']:
            realtime_processor.trigger_event('worker_entered', {
                'worker_id': track_id,
                'worker_type': class_name,
                'position': detection_info['center'],
                'frame': self.frame_count
            })
        
        return track_id
    
    def _update_existing_track(self, track_id: int, detection_info: Dict):
        """Update existing track with new detection."""
        track_info = self.active_tracks[track_id]
        
        # Update track info
        track_info['center'] = detection_info['center']
        track_info['bbox'] = detection_info['bbox']
        track_info['last_seen_frame'] = self.frame_count
        track_info['last_seen_time'] = detection_info['timestamp']
        track_info['total_detections'] += 1
        track_info['confidence_history'].append(detection_info['confidence'])
        
        # Keep only recent confidence values
        if len(track_info['confidence_history']) > 10:
            track_info['confidence_history'] = track_info['confidence_history'][-10:]
        
        # Update position history
        self.track_history[track_id].append(detection_info['center'])
    
    def _check_for_events(self, track_id: int, detection_info: Dict):
        """Check for interaction events and triggers."""
        track_info = self.active_tracks[track_id]
        class_name = detection_info['class']
        
        # Check for movement (task completion detection)
        if len(self.track_history[track_id]) >= 2:
            prev_pos = self.track_history[track_id][-2]
            curr_pos = detection_info['center']
            movement = math.sqrt(
                (curr_pos[0] - prev_pos[0]) ** 2 + 
                (curr_pos[1] - prev_pos[1]) ** 2
            )
            
            if movement > self.min_movement_threshold:
                self.worker_interactions[track_id].append({
                    'type': 'movement',
                    'movement_distance': movement,
                    'from_position': prev_pos,
                    'to_position': curr_pos,
                    'frame': self.frame_count,
                    'timestamp': detection_info['timestamp']
                })
        
        # Check for object interactions (proximity-based)
        if class_name in ['worker', 'child']:
            for other_track_id, other_track in self.active_tracks.items():
                if other_track_id == track_id:
                    continue
                if other_track['class'] in ['knife', 'box', 'suitcase']:
                    distance = math.sqrt(
                        (detection_info['center'][0] - other_track['center'][0]) ** 2 +
                        (detection_info['center'][1] - other_track['center'][1]) ** 2
                    )
                    
                    if distance < self.interaction_distance_threshold:
                        realtime_processor.trigger_event('object_picked_up', {
                            'worker_id': track_id,
                            'object_id': other_track_id,
                            'object_type': other_track['class'],
                            'distance': distance,
                            'frame': self.frame_count
                        })
    
    def _draw_enhanced_detection(self, frame: np.ndarray, detection_info: Dict, 
                               label: str, color: Tuple[int, int, int], track_id: int):
        """Draw enhanced visualization with tracking info."""
        x1, y1, x2, y2 = detection_info['bbox']
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Draw track trail if available
        if track_id in self.track_history and len(self.track_history[track_id]) > 1:
            points = list(self.track_history[track_id])
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], color, 2)
        
        # Draw enhanced label with additional info
        track_info = self.active_tracks.get(track_id, {})
        confidence = detection_info['confidence']
        detections_count = track_info.get('total_detections', 0)
        
        enhanced_label = f"{label} ({confidence:.2f}) #{detections_count}"
        
        # Draw label background
        label_size, _ = cv2.getTextSize(enhanced_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = max(y1, label_size[1] + 10)
        cv2.rectangle(
            frame, 
            (x1, label_y - label_size[1] - 10), 
            (x1 + label_size[0], label_y), 
            color, 
            -1
        )
        
        # Draw label text
        cv2.putText(
            frame, 
            enhanced_label, 
            (x1, label_y - 5), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.6, 
            (255, 255, 255), 
            2
        )
        
        # Draw center point
        center = detection_info['center']
        cv2.circle(frame, center, 5, color, -1)
        
        # Draw conversation status indicator
        if track_id in self.conversation_state:
            conv_state = self.conversation_state[track_id]
            if conv_state.get('waiting_for_response', False):
                cv2.circle(frame, (x2-15, y1+15), 8, (0, 255, 255), -1)  # Yellow dot for waiting
    
    def _cleanup_old_tracks(self, current_time: float):
        """Remove old inactive tracks."""
        tracks_to_remove = []
        
        for track_id, track_info in self.active_tracks.items():
            frames_since_last_seen = self.frame_count - track_info['last_seen_frame']
            
            if frames_since_last_seen > self.track_retention_frames:
                tracks_to_remove.append(track_id)
                
                # Trigger worker left event
                if track_info['class'] in ['worker', 'child']:
                    realtime_processor.trigger_event('worker_left', {
                        'worker_id': track_id,
                        'worker_type': track_info['class'],
                        'last_position': track_info['center'],
                        'total_detections': track_info['total_detections']
                    })
        
        # Remove old tracks
        for track_id in tracks_to_remove:
            del self.active_tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]
            if track_id in self.worker_interactions:
                del self.worker_interactions[track_id]
    
    def ask_question(self, worker_id: int, question_type: str = 'greeting') -> str:
        """Ask a question to a specific worker."""
        if question_type in self.questions and self.questions[question_type]:
            import random
            question = random.choice(self.questions[question_type])
            
            # Update conversation state
            self.conversation_state[worker_id] = {
                'stage': question_type,
                'question': question,
                'waiting_for_response': True,
                'asked_time': time.time()
            }
            
            # Speak the question
            audio_manager.speak(f"Worker {worker_id}, {question}")
            
            # Log the interaction
            interaction_logger.log_interaction('question_asked', {
                'worker_id': worker_id,
                'question_type': question_type,
                'question': question
            })
            
            return question
        
        return ""
    
    def give_task_instruction(self, worker_id: int, task_details: Dict) -> str:
        """Give a task instruction to a worker."""
        if 'task_instruction' in self.questions:
            import random
            instruction_template = random.choice(self.questions['task_instruction'])
            instruction = instruction_template.format(**task_details)
            
            # Update conversation state  
            self.conversation_state[worker_id] = {
                'stage': 'task_instruction',
                'instruction': instruction,
                'task_details': task_details,
                'waiting_for_completion': True,
                'instruction_time': time.time()
            }
            
            # Speak the instruction
            audio_manager.speak(f"Worker {worker_id}, {instruction}")
            
            # Log the interaction
            interaction_logger.log_interaction('task_assigned', {
                'worker_id': worker_id,
                'task_details': task_details,
                'instruction': instruction
            })
            
            return instruction
        
        return ""
    
    def _get_color_for_class(self, class_name: str) -> Tuple[int, int, int]:
        """Get consistent color for each class."""
        colors = {
            'worker': (0, 255, 0),      # Green
            'child': (255, 165, 0),     # Orange
            'knife': (255, 0, 0),       # Red
            'box': (0, 0, 255),         # Blue
            'scissors': (255, 0, 255),  # Magenta
        }
        return colors.get(class_name, (128, 128, 128))  # Gray default
    
    def reset_tracking(self):
        """Reset ID counters for new video."""
        self.object_id_counter = {}
        self.previous_detections = {}

