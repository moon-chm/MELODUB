import os
import io
import base64
import random
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from scipy.io import wavfile

app = FastAPI(title="MELODUB XTTS Mock Server")

class SynthesisRequest(BaseModel):
    text: str
    speaker_wav: str  # base64 encoded reference
    language: str = "hi"

class SynthesisResponse(BaseModel):
    audio_wav: str   # base64 encoded synthesized audio
    duration: float

@app.post("/synthesize", response_model=SynthesisResponse)
async def synthesize(request: SynthesisRequest):
    try:
        # Simulate text processing
        word_count = len(request.text.split())
        # 1 word approx 0.3 - 0.5s + some random variance
        duration = word_count * random.uniform(0.35, 0.45)
        
        # Hard limit for simulation sanity
        duration = max(0.5, min(duration, 30.0))
        
        # Avoid direct print of unicode characters on Windows console to prevent encoding errors
        safe_text = request.text[:30].encode('ascii', 'ignore').decode('ascii')
        print(f"[*] Processing: '{safe_text}...' | Targeted duration: {duration:.2f}s")
        
        # Generate procedural audio (Sine wave with noise)
        sample_rate = 24000
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Base frequency 440Hz + slight modulation to simulate voice "energy"
        freq = 200 + 100 * np.sin(2 * np.pi * 0.5 * t)
        audio = 0.5 * np.sin(2 * np.pi * freq * t)
        
        # Add some "texture" (noise)
        noise = 0.05 * np.random.normal(0, 1, len(t))
        audio = audio + noise
        
        # Normalize to 16-bit PCM
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Write to byte buffer
        byte_io = io.BytesIO()
        wavfile.write(byte_io, sample_rate, audio_int16)
        audio_bytes = byte_io.getvalue()
        
        # Encode to base64
        audio_b64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        return SynthesisResponse(
            audio_wav=audio_b64,
            duration=float(duration)
        )
        
    except Exception as e:
        print(f"[!] Error in mock synthesis: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
