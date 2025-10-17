"""
Simple command-line version of the Video Monitoring System.
Works with Python 3.14 - no Gradio needed!
"""
import sys
import argparse
from pathlib import Path
from video_processor import VideoProcessor
from cosmos_inference import CosmosInference


def main():
    parser = argparse.ArgumentParser(
        description='Video Monitoring System - Analyze videos with AI'
    )
    parser.add_argument('video', help='Path to video file')
    parser.add_argument('query', help='Question about the video')
    parser.add_argument('--frame-interval', type=int, default=10, 
                       help='Process every N frames (default: 10)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Detection confidence threshold (default: 0.5)')
    parser.add_argument('--max-frames', type=int, default=8,
                       help='Max frames to send to AI model (default: 8)')
    parser.add_argument('--output', help='Output video path (optional)')
    
    args = parser.parse_args()
    
    # Validate video file
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ Video file not found: {video_path}")
        sys.exit(1)
    
    print("🎥 Video Monitoring System")
    print("=" * 50)
    print(f"Video: {video_path}")
    print(f"Query: {args.query}")
    print(f"Settings: frames={args.frame_interval}, confidence={args.confidence}")
    print("=" * 50)
    
    try:
        # Step 1: Process video with object detection
        print("\n📊 Step 1: Processing video with object detection...")
        processor = VideoProcessor(
            frame_interval=args.frame_interval,
            confidence_threshold=args.confidence
        )
        
        def progress_callback(msg):
            print(f"   {msg}")
        
        output_video, processed_frames, all_detections = processor.process_video(
            str(video_path),
            output_path=args.output,
            progress_callback=progress_callback
        )
        
        # Show detection summary
        print("\n📋 Detection Summary:")
        print("-" * 30)
        summary = processor.get_detection_summary(all_detections)
        print(summary)
        
        # Step 2: Analyze with AI
        print(f"\n🧠 Step 2: Analyzing with Cosmos-Reason1-7B...")
        print("   Loading model (this may take several minutes on first run)...")
        
        cosmos = CosmosInference()
        result = cosmos.analyze_video(
            processed_frames,
            args.query,
            max_frames=args.max_frames
        )
        
        # Display results
        print("\n" + "=" * 50)
        print("🎯 RESULTS")
        print("=" * 50)
        
        print("\n💭 AI Reasoning:")
        print("-" * 20)
        print(result['reasoning'])
        
        print("\n✅ Answer:")
        print("-" * 20)
        print(result['answer'])
        
        if output_video:
            print(f"\n📼 Processed video saved: {output_video}")
        
        print("\n" + "=" * 50)
        print("✅ Analysis complete!")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
