"""
Video processing pipeline that coordinates frame extraction, 
object detection, and ID overlay.
"""
import os
from typing import List, Tuple
import numpy as np
from utils import extract_frames, save_video_from_frames, get_video_info
from object_detector import ObjectDetector


class VideoProcessor:
    """Processes videos with object detection and ID overlay."""
    
    def __init__(self, frame_interval: int = 10, confidence_threshold: float = 0.5):
        """
        Initialize video processor.
        
        Args:
            frame_interval: Process every Nth frame
            confidence_threshold: Detection confidence threshold
        """
        self.frame_interval = frame_interval
        self.detector = ObjectDetector(confidence_threshold=confidence_threshold)
        
    def process_video(
        self, 
        video_path: str, 
        output_path: str = None,
        progress_callback=None
    ) -> Tuple[str, List[np.ndarray], List[List[dict]]]:
        """
        Process video: extract frames, detect objects, overlay IDs.
        
        Args:
            video_path: Input video file path
            output_path: Output video file path (optional)
            progress_callback: Function to call with progress updates
            
        Returns:
            Tuple of (output_video_path, processed_frames, all_detections)
        """
        # Reset tracking for new video
        self.detector.reset_tracking()
        
        # Get video info
        video_info = get_video_info(video_path)
        total_frames = video_info['frame_count']
        fps = video_info['fps']
        
        if progress_callback:
            progress_callback(f"Video info: {total_frames} frames, {fps:.2f} FPS")
        
        # Extract frames
        if progress_callback:
            progress_callback("Extracting frames...")
        frames = extract_frames(video_path, self.frame_interval)
        
        if progress_callback:
            progress_callback(f"Extracted {len(frames)} frames")
        
        # Process each frame
        processed_frames = []
        all_detections = []
        
        for i, frame in enumerate(frames):
            if progress_callback:
                progress = (i + 1) / len(frames) * 100
                progress_callback(f"Processing frame {i+1}/{len(frames)} ({progress:.1f}%)")
            
            # Detect and label objects
            labeled_frame, detections = self.detector.detect_and_label(frame)
            processed_frames.append(labeled_frame)
            all_detections.append(detections)
        
        # Save output video if path provided
        if output_path is None:
            output_path = video_path.rsplit('.', 1)[0] + '_processed.mp4'
        
        if progress_callback:
            progress_callback("Saving processed video...")
        
        # Adjust FPS based on frame interval for smooth playback
        output_fps = max(1, fps / self.frame_interval)
        save_video_from_frames(processed_frames, output_path, int(output_fps))
        
        if progress_callback:
            progress_callback(f"Saved to: {output_path}")
        
        return output_path, processed_frames, all_detections
    
    def get_detection_summary(self, all_detections: List[List[dict]]) -> str:
        """
        Generate summary of all detections across frames.
        
        Args:
            all_detections: List of detections for each frame
            
        Returns:
            Summary string
        """
        # Count unique objects
        unique_objects = {}
        
        for frame_detections in all_detections:
            for det in frame_detections:
                label = det['label']
                if label not in unique_objects:
                    unique_objects[label] = {
                        'class': det['class'],
                        'first_seen': len(unique_objects),
                        'appearances': 0
                    }
                unique_objects[label]['appearances'] += 1
        
        # Generate summary
        summary_lines = ["Detection Summary:", "=" * 50]
        
        # Group by class
        by_class = {}
        for label, info in unique_objects.items():
            class_name = info['class']
            if class_name not in by_class:
                by_class[class_name] = []
            by_class[class_name].append(label)
        
        for class_name, labels in sorted(by_class.items()):
            summary_lines.append(f"\n{class_name.upper()}:")
            for label in labels:
                appearances = unique_objects[label]['appearances']
                summary_lines.append(f"  - {label}: appeared in {appearances} frames")
        
        return "\n".join(summary_lines)

