#!/usr/bin/env python3
"""
Multilingual OCR-to-Speech with Tesseract, NLLB translation, Piper TTS, and ML Braille (Tensorflow/Keras) OCR
"""

import cv2
import pytesseract
from PIL import Image
import subprocess
import time
import argparse
import numpy as np
from pathlib import Path
from transformers import pipeline

import braille_ocr  # For classic vision-based Braille (still importable if fallback needed)

# ======== ML Braille Additions ========
from inference import Inference
from process_images import ProcessImage
from spell_checker import TextCorrection
try:
    from TTS import TTS
except ImportError:
    TTS = None
# ========== Translation via NLLB ==========

def get_nllb_translator(target_lang):
    lang_map = {"hi": "hin_Deva", "mr": "mar_Deva"}
    nllb_code = lang_map.get(target_lang, "hin_Deva")
    translator = pipeline("translation", model="facebook/nllb-200-distilled-600M",
                         src_lang="eng_Latn", tgt_lang=nllb_code, max_length=512)
    return translator

def translate_with_nllb(text, target_lang):
    nllb_translator = get_nllb_translator(target_lang)
    chunks = [text[i:i+400] for i in range(0, len(text), 400)]
    out_text = ""
    for chunk in chunks:
        translated = nllb_translator(chunk)
        out_text += translated[0]['translation_text'] + " "
    return out_text.strip()

# ========== OCR-to-Speech Pipeline ==========

class TesseractOCRtoSpeech:
    def __init__(self, piper_path="piper\\piper.exe", model_path="en_US-amy-medium.onnx"):
        self.piper_path = Path(piper_path)
        self.model_path = Path(model_path)
        if not self.piper_path.exists():
            raise FileNotFoundError(f"Piper not found: {self.piper_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        self.last_text = ""
        self.temp_audio = Path("temp_speech.wav")
        print("✓ Ready! Tesseract OCR will be used.\n")

    def preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        contrast = clahe.apply(gray)
        denoised = cv2.GaussianBlur(contrast, (3, 3), 0)
        kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        return sharpened

    def tesseract_ocr(self, frame):
        pil_img = Image.fromarray(frame)
        text = pytesseract.image_to_string(pil_img, lang='eng')
        text = " ".join(text.split())
        return text

    def detect_and_recognize(self, frame, show_preprocessing=False):
        processed = self.preprocess_image(frame)
        if show_preprocessing:
            cv2.imshow("Original", frame)
            cv2.imshow("Processed (for Tesseract)", processed)
            print("Press any key to continue...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        print("🔍 Running Tesseract OCR...")
        start = time.time()
        text = self.tesseract_ocr(processed)
        latency = (time.time() - start) * 1000
        print(f"✓ OCR completed in {latency:.0f}ms")
        detections = [(None, text, 1.0)] if text else []
        return self.normalize_text(text), detections, processed

    def normalize_text(self, text):
        text = " ".join(text.split())
        if text and text[-1] not in '.!?':
            text += "."
        return text

    def speak(self, text, lang='en', model_hi="hi_IN-pratham-medium", model_mr="mr_IN-shreyas-medium.onnx"):
        if not text:
            print("⚠ No text to speak")
            return
        if text == self.last_text:
            print("ℹ Same text as before, skipping speech")
            return
        model_path = str(self.model_path)
        text_to_speak = text
        if lang == 'hi':
            model_path = model_hi
            print("Translating English to Hindi (NLLB)...")
            text_to_speak = translate_with_nllb(text, 'hi')
            print(f"→ [translate:{text_to_speak}]")
        elif lang == 'mr':
            model_path = model_mr
            print("Translating English to Marathi (NLLB)...")
            text_to_speak = translate_with_nllb(text, 'mr')
            print(f"→ [translate:{text_to_speak}]")
        else:
            print("English text—speaking directly.")

        print(f"\n🔊 Speaking ({lang}): '{text_to_speak}'")
        start = time.time()
        try:
            process = subprocess.Popen(
                [str(self.piper_path), "-m", model_path, "-f", str(self.temp_audio)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            stdout, stderr = process.communicate(input=text_to_speak.encode('utf-8'))
            if process.returncode != 0:
                print(f"❌ Piper error: {stderr}")
                return
            latency = (time.time() - start) * 1000
            print(f"✓ TTS generated in {latency:.0f}ms")
            subprocess.run(["powershell", "-c", f"Invoke-Item '{self.temp_audio}'"], check=True)
            time.sleep(len(text_to_speak) * 0.05)
        except Exception as e:
            print(f"❌ Speech error: {e}")
        self.last_text = text

# ========== ML BRAILLE PIPELINE ==========
def ml_braille_ocr_pipeline(braille_image_path, ml_model_path, lang='en', enable_tts=True, enable_spellcheck=True):
    print(f"🐍 ML Braille OCR on '{braille_image_path}' using '{ml_model_path}'")
    oInference = Inference(ml_model_path)
    oCorrect = TextCorrection() if enable_spellcheck else None
    oVoice = TTS() if (enable_tts and TTS is not None) else None

    oImage = ProcessImage(braille_image_path)
    print("...Segmenting cells...")
    cells = oImage.divide_the_image_return_array_of_images()
    print("...Preprocessing images for model...")
    processed = oInference.preprocess(cells)
    print("...Predicting cell classes...")
    preds = [oInference.predict(cell) for cell in processed]
    raw_text = oInference.decode(preds)
    print(f"\n📝 RAW MODEL OUTPUT: {raw_text}")

    if oCorrect is not None and raw_text.strip():
        corrected = oCorrect.correction(raw_text)
        print(f"\n📝 SPELL-CHECKED OUTPUT: {corrected}")
    else:
        corrected = raw_text
    if oVoice:
        print("🔊 Speaking output (TTS)...")
        oVoice.say(corrected)
    return corrected

# ========== CLI and Main Loop ==========
def main():
    parser = argparse.ArgumentParser(
        description="OCR-to-speech with image or webcam, Tesseract + NLLB + Piper + ML Braille OCR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Examples:
          python tessaract.py --image test.jpg                               # Use image as input (Tesseract)
          python tessaract.py --image test.jpg --speak_lang hi               # Speak Hindi
          python tessaract.py --braille_image braille.jpg --ml_model model.h5 # ML Braille OCR pipeline
        """
    )
    parser.add_argument('--image', type=str, help='Path to input image (bypasses camera)')
    parser.add_argument('--continuous', action='store_true', help='Continuous capture mode (webcam only)')
    parser.add_argument('--fps', type=float, default=0.5, help='Frames per second (webcam mode)')
    parser.add_argument('--show-preprocessing', action='store_true', help='Show image preprocessing window')
    parser.add_argument('--speak_lang', type=str, default='en',
                        help='Language for spoken output: en (English), hi (Hindi), mr (Marathi)')
    parser.add_argument('--model_hi', type=str, default="hi_IN-pratham-medium.onnx",
                        help='Path to Hindi TTS model for Piper')
    parser.add_argument('--model_mr', type=str, default="piper\\mr_IN-shreyas-medium.onnx",
                        help='Path to Marathi TTS model for Piper')
    parser.add_argument('--model_en', type=str, default="en_US-amy-medium.onnx",
                        help='Path to English TTS model for Piper')
    parser.add_argument('--piper_path', type=str, default="piper\\piper.exe", help='Path to Piper executable')
    parser.add_argument('--braille_image', type=str, help='Path to Braille image (for Braille OCR)')
    parser.add_argument('--ml_model', type=str, help='Path to ML model (.h5) for Braille OCR')
    parser.add_argument('--no_tts', action='store_true', help='Disable Text-to-Speech for Braille pipeline')
    parser.add_argument('--no_spellcheck', action='store_true', help='Disable spell check for ML Braille pipeline')

    args = parser.parse_args()
    ocr_tts = TesseractOCRtoSpeech(piper_path=args.piper_path, model_path=args.model_en)

    # === ML Braille OCR branch ===
    if args.braille_image and args.ml_model:
        if not Path(args.braille_image).exists():
            print(f"❌ Braille image file '{args.braille_image}' does not exist.")
            return
        if not Path(args.ml_model).exists():
            print(f"❌ ML model file '{args.ml_model}' does not exist.")
            return
        text = ml_braille_ocr_pipeline(
            braille_image_path=args.braille_image,
            ml_model_path=args.ml_model,
            lang=args.speak_lang,
            enable_tts=not args.no_tts,
            enable_spellcheck=not args.no_spellcheck
        )
        ocr_tts.speak(text, lang='en', model_hi=args.model_hi, model_mr=args.model_mr)
        return

    # === Classic Braille OCR branch (optional fallback, if you want classic logic) ===
    elif args.braille_image:  # Only braille_image given
        if not Path(args.braille_image).exists():
            print(f"❌ Braille image file '{args.braille_image}' does not exist.")
            return
        print(f"🟢 Running Braille OCR on '{args.braille_image}' (classic logic)")
        braille_english = braille_ocr.braille_image_to_english(args.braille_image)
        print(f"\n📝 BRAILLE-TO-ENGLISH RESULT: '{braille_english}'")
        lang = args.speak_lang
        ocr_tts.speak(braille_english, lang=lang, model_hi=args.model_hi, model_mr=args.model_mr)
        return

    # === Tesseract OCR branch ===
    if args.image:
        if not Path(args.image).exists():
            print(f"❌ Image file '{args.image}' does not exist.")
            return
        print(f"🖼️  Processing image: {args.image}")
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"❌ Failed to load image '{args.image}'")
            return
        text, detections, processed = ocr_tts.detect_and_recognize(frame, show_preprocessing=args.show_preprocessing)
        if text:
            print(f"\n📝 FINAL TEXT: '{text}'")
            lang = args.speak_lang
            ocr_tts.speak(text, lang=lang, model_hi=args.model_hi, model_mr=args.model_mr)
        else:
            print("\n❌ No text detected")
        return

    if args.continuous:
        cap = cv2.VideoCapture(0)
        interval = 1.0 / args.fps
        last_capture = 0
        print("Webcam mode: q=quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            cv2.imshow("Webcam OCR Preview (press q to quit)", frame)
            if time.time() - last_capture >= interval:
                text, detections, processed = ocr_tts.detect_and_recognize(frame, show_preprocessing=args.show_preprocessing)
                if text:
                    print(f"\n📝 FINAL TEXT: '{text}'")
                    lang = args.speak_lang
                    ocr_tts.speak(text, lang=lang, model_hi=args.model_hi, model_mr=args.model_mr)
                last_capture = time.time()
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        cap = cv2.VideoCapture(0)
        print("Press any key to capture a frame from webcam...")
        while True:
            ret, frame = cap.read()
            cv2.imshow("Webcam OCR Capture (press any key)", frame)
            if cv2.waitKey(1) != -1:
                break
        cap.release()
        cv2.destroyAllWindows()
        text, detections, processed = ocr_tts.detect_and_recognize(frame, show_preprocessing=args.show_preprocessing)
        if text:
            print(f"\n📝 FINAL TEXT: '{text}'")
            lang = args.speak_lang
            ocr_tts.speak(text, lang=lang, model_hi=args.model_hi, model_mr=args.model_mr)
        else:
            print("\n❌ No text detected")

if __name__ == "__main__":
    main()
