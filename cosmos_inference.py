"""
Enhanced NVIDIA Cosmos-Reason1-7B model integration for interactive video reasoning.
Supports conversations, task verification, and real-time interaction.
"""
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from typing import List, Dict, Optional, Tuple
import numpy as np
from PIL import Image
import re
import os
import time
import threading
from collections import deque
from dotenv import load_dotenv
from utils import audio_manager, interaction_logger

# Load environment variables
load_dotenv()


class CosmosInference:
    """Enhanced Cosmos model with conversation and interactive capabilities."""
    
    # Enhanced system prompts for different modes
    SYSTEM_PROMPTS = {
        'monitoring': """You are an intelligent warehouse monitoring AI assistant. You observe workers and objects through video feeds. Each worker and object has an ID overlay. You can see, analyze, and interact with workers in real-time.

Your capabilities:
- Monitor worker safety and activities
- Answer questions about what you observe
- Provide task instructions and verify completion
- Have conversations with workers
- Detect safety violations and unusual events

Always refer to workers by their ID numbers shown in the video (e.g., "Worker-1", "Worker-2").

<think>
Your detailed reasoning and observations, referencing specific worker IDs and their actions
</think>
<answer>
Your response, which could be an answer to a question, task instruction, or conversation reply
</answer>""",

        'conversation': """You are having a conversation with a warehouse worker. You can see them in the video feed with their ID overlay. Be friendly, professional, and helpful. You can:
- Answer their questions
- Ask them questions about their work
- Give them task instructions
- Provide safety guidance

<think>
Your reasoning about what you observe and how to respond appropriately
</think>
<answer>
Your conversational response to the worker
</answer>""",

        'task_verification': """You are verifying if a worker has completed a task correctly. Compare the current state with the expected outcome. Look for:
- Object positions and movements
- Worker actions and compliance
- Task completion indicators
- Any issues or deviations

<think>
Your analysis of the task completion, noting specific observations about worker actions and object states
</think>
<answer>
Your verification result: "COMPLETED" if task is done correctly, "IN_PROGRESS" if still working, or "NEEDS_CORRECTION" with specific guidance
</answer>""",

        'safety_check': """You are conducting a safety inspection of the warehouse area. Look for:
- Proper safety equipment usage
- Hazardous situations
- Unsafe worker behaviors
- Emergency conditions
- Compliance violations

<think>
Your detailed safety analysis, identifying any concerns or violations
</think>
<answer>
Your safety assessment and any required actions or warnings
</answer>"""
    }
    
    def __init__(self, model_name: str = "nvidia/Cosmos-Reason1-7B"):
        """
        Initialize enhanced Cosmos model.
        
        Args:
            model_name: Hugging Face model identifier
        """
        print(f"Loading Enhanced Cosmos model: {model_name}")
        print("This may take a few minutes for first-time download...")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Get Hugging Face token if available
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            print("Using Hugging Face token for authentication")
        
        # Load processor and model
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            token=hf_token
        )
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            token=hf_token,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        # Conversation management
        self.conversation_history = {}  # Track conversations with each worker
        self.task_states = {}  # Track ongoing tasks
        self.analysis_queue = deque(maxlen=100)  # Queue for background analysis
        self.is_analyzing = False
        
        # Background analysis thread
        self.analysis_thread = None
        self.stop_analysis = False
        
        print("Enhanced Cosmos model loaded successfully!")
    
    def analyze_video(
        self, 
        frames: List[np.ndarray], 
        user_query: str,
        max_frames: int = 8
    ) -> Dict[str, str]:
        """
        Analyze video frames and answer query.
        
        Args:
            frames: List of video frames (numpy arrays in RGB)
            user_query: User's question about the video
            max_frames: Maximum number of frames to send (due to context limits)
            
        Returns:
            Dictionary with 'reasoning' and 'answer' keys
        """
        # Sample frames if too many
        if len(frames) > max_frames:
            # Evenly sample frames
            indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            sampled_frames = [frames[i] for i in indices]
            print(f"Sampled {max_frames} frames from {len(frames)} total frames")
        else:
            sampled_frames = frames
        
        # Convert frames to PIL Images
        images = [Image.fromarray(frame) for frame in sampled_frames]
        
        print(f"Processing {len(images)} frames with query: {user_query}")
        
        # Use first image only
        single_image = images[0]
        
        # Qwen2-VL specific: Use the special vision token format
        # Check if processor has vision start/end tokens
        if hasattr(self.processor, 'image_token') or '<|vision_start|>' in str(self.processor.tokenizer.get_vocab()):
            # Use Qwen2-VL format with vision tokens
            text_prompt = f"{self.SYSTEM_PROMPT}\n\n<|vision_start|><|image_pad|><|vision_end|>\nUser: {user_query}\n\nAssistant:"
        elif hasattr(self.processor, 'image_start_token'):
            # Alternative format
            text_prompt = f"{self.SYSTEM_PROMPT}\n\n{self.processor.image_start_token}<|image_pad|>{self.processor.image_end_token}\nUser: {user_query}\n\nAssistant:"
        else:
            # Try with generic <image> token
            text_prompt = f"<image>\n{self.SYSTEM_PROMPT}\n\nUser: {user_query}\n\nAssistant:"
        
        print(f"Prompt format: {text_prompt[:200]}...")
        
        # Process with single image
        inputs = self.processor(
            text=text_prompt,
            images=single_image,
            return_tensors="pt",
            padding=True
        ).to(self.model.device)
        
        print(f"Input keys: {list(inputs.keys())}")
        if 'input_ids' in inputs:
            print(f"Input IDs shape: {inputs['input_ids'].shape}")
            print(f"First 50 tokens: {inputs['input_ids'][0][:50].tolist()}")
        if 'pixel_values' in inputs:
            print(f"Pixel values shape: {inputs['pixel_values'].shape}")
        
        # Generate response
        print("Generating response...")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=500,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        # Decode output - get only the generated part
        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = outputs[0][input_length:]
        generated_text = self.processor.decode(
            generated_tokens,
            skip_special_tokens=True
        )
        
        print(f"Raw model output:\n{generated_text}")
        
        # Parse structured output
        result = self._parse_structured_output(generated_text)
        
        return result
    
    def start_background_analysis(self):
        """Start background analysis thread for real-time processing."""
        if not self.analysis_thread or not self.analysis_thread.is_alive():
            self.stop_analysis = False
            self.analysis_thread = threading.Thread(target=self._background_analysis_worker)
            self.analysis_thread.daemon = True
            self.analysis_thread.start()
            print("Background analysis started")
    
    def stop_background_analysis(self):
        """Stop background analysis thread."""
        self.stop_analysis = True
        if self.analysis_thread and self.analysis_thread.is_alive():
            self.analysis_thread.join(timeout=5)
            print("Background analysis stopped")
    
    def queue_analysis(self, frames: List[np.ndarray], query: str, 
                      mode: str = 'monitoring', priority: int = 1):
        """Queue analysis for background processing."""
        analysis_item = {
            'frames': frames,
            'query': query,
            'mode': mode,
            'priority': priority,
            'timestamp': time.time(),
            'id': f"{mode}_{int(time.time() * 1000)}"
        }
        
        try:
            self.analysis_queue.append(analysis_item)
            print(f"Queued {mode} analysis: {query[:50]}...")
        except Exception as e:
            print(f"Failed to queue analysis: {e}")
    
    def _background_analysis_worker(self):
        """Background worker for processing analysis queue."""
        while not self.stop_analysis:
            try:
                if self.analysis_queue:
                    # Get highest priority item
                    analysis_item = self.analysis_queue.popleft()
                    
                    # Process analysis
                    result = self.analyze_video(
                        analysis_item['frames'],
                        analysis_item['query'],
                        mode=analysis_item['mode'],
                        max_frames=4  # Smaller for background processing
                    )
                    
                    # Handle result based on mode
                    self._handle_analysis_result(analysis_item, result)
                else:
                    time.sleep(0.1)  # Brief pause if queue is empty
                    
            except Exception as e:
                print(f"Background analysis error: {e}")
                time.sleep(1)
    
    def _handle_analysis_result(self, analysis_item: Dict, result: Dict):
        """Handle the result of background analysis."""
        mode = analysis_item['mode']
        
        if mode == 'safety_check':
            if 'violation' in result['answer'].lower() or 'unsafe' in result['answer'].lower():
                # Trigger safety alert
                audio_manager.speak("Safety alert detected!", blocking=False)
                interaction_logger.log_interaction('safety_alert', {
                    'analysis_id': analysis_item['id'],
                    'reasoning': result['reasoning'],
                    'alert': result['answer']
                })
                
        elif mode == 'task_verification':
            if 'COMPLETED' in result['answer']:
                audio_manager.speak("Task completed successfully!", blocking=False)
            elif 'NEEDS_CORRECTION' in result['answer']:
                # Extract correction guidance
                guidance = result['answer'].replace('NEEDS_CORRECTION', '').strip()
                if guidance:
                    audio_manager.speak(f"Task needs correction: {guidance}", blocking=False)
        
        # Log all analyses
        interaction_logger.log_interaction(f'{mode}_result', {
            'analysis_id': analysis_item['id'],
            'query': analysis_item['query'],
            'result': result
        })
    
    def ask_worker_question(self, worker_id: int, question: str, 
                           frames: List[np.ndarray]) -> Dict[str, str]:
        """Ask a question to a specific worker and get response."""
        # Add worker context to question
        contextualized_query = f"I want to ask Worker-{worker_id}: {question}. Please provide an appropriate response based on what you can see them doing."
        
        # Analyze with conversation mode
        result = self.analyze_video(
            frames,
            contextualized_query,
            mode='conversation',
            max_frames=1  # Just need current state for questions
        )
        
        # Store in conversation history
        if worker_id not in self.conversation_history:
            self.conversation_history[worker_id] = []
        
        self.conversation_history[worker_id].append({
            'timestamp': time.time(),
            'type': 'question',
            'question': question,
            'response': result['answer'],
            'reasoning': result['reasoning']
        })
        
        # Speak the response
        audio_manager.speak(f"Worker {worker_id}: {result['answer']}")
        
        return result
    
    def give_task_instruction(self, worker_id: int, task: str, 
                             frames: List[np.ndarray]) -> Dict[str, str]:
        """Give a task instruction to a worker."""
        # Create instruction query
        instruction_query = f"Give Worker-{worker_id} the following task instruction: {task}. Provide clear, actionable guidance based on their current situation."
        
        result = self.analyze_video(
            frames,
            instruction_query,
            mode='conversation',
            max_frames=2
        )
        
        # Track task state
        self.task_states[worker_id] = {
            'task': task,
            'instruction': result['answer'],
            'assigned_time': time.time(),
            'status': 'assigned',
            'frames_snapshot': frames[-1] if frames else None
        }
        
        # Store in conversation history
        if worker_id not in self.conversation_history:
            self.conversation_history[worker_id] = []
        
        self.conversation_history[worker_id].append({
            'timestamp': time.time(),
            'type': 'task_instruction',
            'task': task,
            'instruction': result['answer'],
            'reasoning': result['reasoning']
        })
        
        # Speak the instruction
        audio_manager.speak(f"Worker {worker_id}: {result['answer']}")
        
        return result
    
    def verify_task_completion(self, worker_id: int, 
                              current_frames: List[np.ndarray]) -> Dict[str, str]:
        """Verify if a worker has completed their assigned task."""
        if worker_id not in self.task_states:
            return {
                'reasoning': 'No task assigned to this worker',
                'answer': 'NO_TASK_ASSIGNED'
            }
        
        task_info = self.task_states[worker_id]
        
        # Create verification query
        verification_query = f"Worker-{worker_id} was assigned this task: {task_info['task']}. Compare their current state with the expected outcome. Has the task been completed correctly?"
        
        result = self.analyze_video(
            current_frames,
            verification_query,
            mode='task_verification',
            max_frames=3
        )
        
        # Update task state based on result
        if 'COMPLETED' in result['answer']:
            task_info['status'] = 'completed'
            task_info['completed_time'] = time.time()
        elif 'NEEDS_CORRECTION' in result['answer']:
            task_info['status'] = 'needs_correction'
        else:
            task_info['status'] = 'in_progress'
        
        # Log verification
        interaction_logger.log_interaction('task_verification', {
            'worker_id': worker_id,
            'task': task_info['task'],
            'verification_result': result,
            'status': task_info['status']
        })
        
        return result
    
    def conduct_safety_check(self, frames: List[np.ndarray], 
                           focus_area: str = "general") -> Dict[str, str]:
        """Conduct a safety inspection of the current scene."""
        safety_query = f"Conduct a safety inspection of the warehouse area, focusing on {focus_area}. Identify any safety concerns, violations, or hazards."
        
        result = self.analyze_video(
            frames,
            safety_query,
            mode='safety_check',
            max_frames=5
        )
        
        # Check for urgent safety issues
        if any(word in result['answer'].lower() for word in ['danger', 'urgent', 'immediate', 'critical']):
            # Trigger immediate alert
            audio_manager.speak("Critical safety alert! Immediate attention required!", blocking=True)
            
        return result
    
    def get_conversation_history(self, worker_id: int) -> List[Dict]:
        """Get conversation history for a specific worker."""
        return self.conversation_history.get(worker_id, [])
    
    def get_task_status(self, worker_id: int) -> Optional[Dict]:
        """Get current task status for a worker."""
        return self.task_states.get(worker_id)
    
    def analyze_video(self, frames: List[np.ndarray], user_query: str, 
                     mode: str = 'monitoring', max_frames: int = 8) -> Dict[str, str]:
        """
        Enhanced video analysis with multiple modes.
        
        Args:
            frames: List of video frames (numpy arrays in RGB)
            user_query: User's question about the video
            mode: Analysis mode ('monitoring', 'conversation', 'task_verification', 'safety_check')
            max_frames: Maximum number of frames to send
            
        Returns:
            Dictionary with 'reasoning' and 'answer' keys
        """
        if not frames:
            return {
                'reasoning': 'No frames provided for analysis',
                'answer': 'Cannot analyze without video frames'
            }
        
        # Sample frames if too many
        if len(frames) > max_frames:
            indices = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
            sampled_frames = [frames[i] for i in indices]
            print(f"Sampled {max_frames} frames from {len(frames)} total frames")
        else:
            sampled_frames = frames
        
        # Convert frames to PIL Images
        images = [Image.fromarray(frame) for frame in sampled_frames]
        
        print(f"Processing {len(images)} frames with query: {user_query}")
        
        # Use first image only (addressing the token mismatch issue)
        single_image = images[0]
        
        # Get system prompt for mode
        system_prompt = self.SYSTEM_PROMPTS.get(mode, self.SYSTEM_PROMPTS['monitoring'])
        
        # Create enhanced prompt with mode context
        if mode == 'conversation':
            text_prompt = f"{system_prompt}\n\nUser Question: {user_query}\n\nAssistant:"
        elif mode == 'task_verification':
            text_prompt = f"{system_prompt}\n\nTask Verification Query: {user_query}\n\nAssistant:"
        elif mode == 'safety_check':
            text_prompt = f"{system_prompt}\n\nSafety Inspection Request: {user_query}\n\nAssistant:"
        else:
            text_prompt = f"{system_prompt}\n\nMonitoring Query: {user_query}\n\nAssistant:"
        
        print(f"Analysis mode: {mode}")
        
        # Process with single image
        inputs = self.processor(
            text=text_prompt,
            images=single_image,
            return_tensors="pt",
            padding=True
        ).to(self.model.device)
        
        print(f"Input keys: {list(inputs.keys())}")
        if 'input_ids' in inputs:
            print(f"Input IDs shape: {inputs['input_ids'].shape}")
        if 'pixel_values' in inputs:
            print(f"Pixel values shape: {inputs['pixel_values'].shape}")
        
        # Generate response
        print("Generating response...")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=500,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        # Decode output - get only the generated part
        input_length = inputs["input_ids"].shape[-1]
        generated_tokens = outputs[0][input_length:]
        generated_text = self.processor.decode(
            generated_tokens,
            skip_special_tokens=True
        )
        
        print(f"Raw model output:\n{generated_text}")
        
        # Parse structured output
        result = self._parse_structured_output(generated_text)
        
        return result
    
    def _parse_structured_output(self, text: str) -> Dict[str, str]:
        """
        Parse <think> and <answer> tags from model output.
        
        Args:
            text: Raw model output
            
        Returns:
            Dictionary with 'reasoning' and 'answer' keys
        """
        # Extract reasoning from <think> tags
        think_match = re.search(r'<think>(.*?)</think>', text, re.DOTALL | re.IGNORECASE)
        reasoning = think_match.group(1).strip() if think_match else ""
        
        # Extract answer from <answer> tags
        answer_match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL | re.IGNORECASE)
        answer = answer_match.group(1).strip() if answer_match else ""
        
        # Fallback if tags not found
        if not reasoning and not answer:
            # Check if model output has the tags in the text
            if '<think>' in text.lower() or '<answer>' in text.lower():
                reasoning = text
                answer = "Please see reasoning above."
            else:
                # No structured format, treat entire output as answer
                reasoning = "Model did not provide structured reasoning."
                answer = text.strip()
        
        return {
            'reasoning': reasoning or "No reasoning provided.",
            'answer': answer or "No answer provided.",
            'raw_output': text
        }

