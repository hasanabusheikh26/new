"""
Test script to validate the video monitoring system setup.
Run this before launching the full app to ensure everything works.
"""
import sys
import torch


def test_imports():
    """Test if all required packages are installed."""
    print("=" * 60)
    print("Testing Package Imports")
    print("=" * 60)
    
    packages = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("gradio", "Gradio"),
        ("cv2", "OpenCV"),
        ("ultralytics", "YOLOv8"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
    ]
    
    failed = []
    for package, name in packages:
        try:
            __import__(package)
            print(f"✅ {name}: OK")
        except ImportError:
            print(f"❌ {name}: FAILED")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Missing packages: {', '.join(failed)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All packages installed successfully!\n")
    return True


def test_cuda():
    """Test CUDA availability."""
    print("=" * 60)
    print("Testing CUDA Support")
    print("=" * 60)
    
    cuda_available = torch.cuda.is_available()
    
    if cuda_available:
        print(f"✅ CUDA is available!")
        print(f"   Device: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️  CUDA not available - will use CPU (slower)")
        print("   This is okay, but processing will be slower")
    
    print()
    return True


def test_yolo():
    """Test YOLO model loading."""
    print("=" * 60)
    print("Testing YOLOv8 Model")
    print("=" * 60)
    
    try:
        from ultralytics import YOLO
        print("Loading YOLOv8 model (will download if first time)...")
        model = YOLO("yolov8n.pt")
        print("✅ YOLOv8 model loaded successfully!\n")
        return True
    except Exception as e:
        print(f"❌ Failed to load YOLO: {e}\n")
        return False


def test_modules():
    """Test custom modules."""
    print("=" * 60)
    print("Testing Custom Modules")
    print("=" * 60)
    
    modules = [
        ("utils", "Utilities"),
        ("object_detector", "Object Detector"),
        ("video_processor", "Video Processor"),
        ("cosmos_inference", "Cosmos Inference"),
    ]
    
    failed = []
    for module, name in modules:
        try:
            __import__(module)
            print(f"✅ {name}: OK")
        except Exception as e:
            print(f"❌ {name}: FAILED - {e}")
            failed.append(name)
    
    if failed:
        print(f"\n❌ Failed modules: {', '.join(failed)}")
        return False
    
    print("\n✅ All custom modules loaded successfully!\n")
    return True


def test_cosmos_model():
    """Test Cosmos model (optional - takes time)."""
    print("=" * 60)
    print("Testing Cosmos Model (Optional)")
    print("=" * 60)
    print("⚠️  This will download ~14GB on first run")
    
    response = input("Do you want to test Cosmos model now? (y/n): ")
    
    if response.lower() != 'y':
        print("⏭️  Skipping Cosmos model test")
        print("   Model will be downloaded on first use\n")
        return True
    
    try:
        print("Loading Cosmos model (this may take several minutes)...")
        from cosmos_inference import CosmosInference
        cosmos = CosmosInference()
        print("✅ Cosmos model loaded successfully!\n")
        return True
    except Exception as e:
        print(f"❌ Failed to load Cosmos: {e}\n")
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Video Monitoring System - Setup Test")
    print("=" * 60 + "\n")
    
    results = []
    
    # Run tests
    results.append(("Package Imports", test_imports()))
    results.append(("CUDA Support", test_cuda()))
    results.append(("YOLOv8 Model", test_yolo()))
    results.append(("Custom Modules", test_modules()))
    results.append(("Cosmos Model", test_cosmos_model()))
    
    # Summary
    print("=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {name}")
    
    all_passed = all(passed for _, passed in results)
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ All tests passed! System is ready.")
        print("\nRun the application with: python app.py")
    else:
        print("⚠️  Some tests failed. Please fix issues before running.")
        print("\nCommon fixes:")
        print("  - Install packages: pip install -r requirements.txt")
        print("  - Check Python version: python --version (need 3.8+)")
        print("  - Install CUDA for GPU support (optional)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

