#!/usr/bin/env python3
"""
Phase 1: Live Camera → English OCR → English TTS (Windows version)
Usage: 
  python ocr_to_speech.py              # Single capture
  python ocr_to_speech.py --continuous  # Continuous mode
"""

import cv2
import easyocr
import subprocess
import time
import argparse
from pathlib import Path
import os

class LiveOCRtoSpeech:
    def __init__(self, piper_path="piper\\piper\\piper.exe", 
                 model_path="piper\\en_US-amy-medium.onnx"):
        """Initialize OCR and TTS engines"""
        print("Initializing EasyOCR (English)...")
        print("(First run downloads ~200MB models, please wait...)")
        
        # Initialize EasyOCR with English only
        self.reader = easyocr.Reader(['en'], gpu=False)  # Set gpu=True if you have CUDA
        
        # Set up Piper paths
        self.piper_path = Path(piper_path)
        self.model_path = Path(model_path)
        
        if not self.piper_path.exists():
            raise FileNotFoundError(f"Piper not found: {self.piper_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        self.last_text = ""
        self.temp_audio = Path("temp_speech.wav")
        
        print("✓ Ready!\n")
    
    def capture_frame(self, camera_index=0):
        """Capture a single frame from camera"""
        print("📷 Opening camera...")
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise RuntimeError("❌ Cannot open camera. Check if it's connected.")
        
        # Let camera warm up
        time.sleep(0.5)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise RuntimeError("❌ Failed to capture frame")
        
        print("✓ Frame captured")
        return frame
    
    def detect_and_recognize(self, frame):
        """Run OCR on frame and return detected text"""
        print("🔍 Detecting text...")
        start = time.time()
        
        # EasyOCR returns: [(bbox, text, confidence), ...]
        results = self.reader.readtext(frame)
        
        latency = (time.time() - start) * 1000
        print(f"✓ OCR completed in {latency:.0f}ms")
        
        # Extract text, filter by confidence > 50%
        texts = []
        for (bbox, text, conf) in results:
            if conf > 0.5:
                texts.append(text)
                print(f"  Found: '{text}' (confidence: {conf:.2f})")
        
        combined_text = " ".join(texts)
        return self.normalize_text(combined_text), results
    
    def normalize_text(self, text):
        """Basic text cleanup"""
        # Remove extra whitespace
        text = " ".join(text.split())
        
        # Add period if missing (helps TTS pacing)
        if text and text[-1] not in '.!?':
            text += "."
        
        return text
    
    def speak(self, text):
        """Convert text to speech using Piper"""
        if not text:
            print("⚠ No text to speak")
            return
        
        if text == self.last_text:
            print("ℹ Same text as before, skipping speech")
            return
        
        print(f"\n🔊 Speaking: '{text}'")
        start = time.time()
        
        try:
            # Run Piper: echo text | piper.exe -m model -f output.wav
            process = subprocess.Popen(
                [str(self.piper_path), "-m", str(self.model_path), 
                 "-f", str(self.temp_audio)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            # Send text to Piper
            stdout, stderr = process.communicate(input=text)
            
            if process.returncode != 0:
                print(f"❌ Piper error: {stderr}")
                return
            
            latency = (time.time() - start) * 1000
            print(f"✓ TTS generated in {latency:.0f}ms")
            
            # Play audio using Windows Media Player
            subprocess.run(["powershell", "-c", f"Invoke-Item '{self.temp_audio}'"], 
                          check=True)
            
            # Wait for audio to finish (approximate)
            time.sleep(len(text) * 0.05)  # ~50ms per character
            
        except Exception as e:
            print(f"❌ Speech error: {e}")
        
        self.last_text = text
    
    def run_once(self):
        """Single frame capture → OCR → speak"""
        print("\n" + "="*50)
        print("MODE: Single Capture")
        print("="*50)
        
        try:
            frame = self.capture_frame()
            text, detections = self.detect_and_recognize(frame)
            
            if text:
                print(f"\n📝 Final text: '{text}'")
                self.speak(text)
            else:
                print("\n⚠ No text detected in frame")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    def run_continuous(self, fps=1.0):
        """Continuous capture mode with live preview"""
        print("\n" + "="*50)
        print(f"MODE: Continuous ({fps} FPS)")
        print("Press 'q' to quit | 's' to skip speech")
        print("="*50 + "\n")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("❌ Cannot open camera")
        
        interval = 1.0 / fps
        last_capture = 0
        skip_speech = False
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Display preview
                cv2.imshow("OCR Preview (q=quit, s=skip speech)", frame)
                
                # Process at throttled rate
                if time.time() - last_capture >= interval:
                    print(f"\n[{time.strftime('%H:%M:%S')}] Processing frame...")
                    
                    text, detections = self.detect_and_recognize(frame)
                    
                    if text:
                        print(f"📝 Detected: '{text}'")
                        if not skip_speech:
                            self.speak(text)
                    else:
                        print("⚠ No text found")
                    
                    last_capture = time.time()
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n👋 Quitting...")
                    break
                elif key == ord('s'):
                    skip_speech = not skip_speech
                    status = "MUTED" if skip_speech else "UNMUTED"
                    print(f"\n🔇 Speech {status}")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Live OCR to Speech (English)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python ocr_to_speech.py                    # Capture once and speak
  python ocr_to_speech.py --continuous       # Continuous mode at 1 FPS
  python ocr_to_speech.py --continuous --fps 0.5   # Slower (every 2 seconds)
        """
    )
    
    parser.add_argument('--continuous', action='store_true', 
                       help='Continuous capture mode')
    parser.add_argument('--fps', type=float, default=1.0, 
                       help='Frames per second in continuous mode (default: 1.0)')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index (default: 0)')
    
    args = parser.parse_args()
    
    try:
        ocr_tts = LiveOCRtoSpeech()
        
        if args.continuous:
            ocr_tts.run_continuous(fps=args.fps)
        else:
            ocr_tts.run_once()
    
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
