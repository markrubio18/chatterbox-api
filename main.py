import os
import io
import time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import torch
import torchaudio
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

# --- Configuration ---
# The model will be loaded once at startup.
# Due to sandbox memory constraints, we will assume this works on the deployment environment.
# We will use "cpu" as a fallback device.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "resemble-ai/chatterbox-multilingual"

# --- Global State ---
# This will hold the loaded TTS model and the current reference voice path.
class AppState:
    def __init__(self):
        self.tts_model: ChatterboxMultilingualTTS = None
        self.reference_voice_path: str = None
        self.model_loaded: bool = False

app_state = AppState()
app = FastAPI(
    title="Chatterbox AI TTS and Voice Cloning API",
    description="A FastAPI application exposing Text-to-Speech and Zero-Shot Voice Cloning using the Chatterbox Multilingual model.",
    version="1.0.0"
)

# --- Startup Event: Load Model ---
@app.on_event("startup")
async def load_model():
    """Load the Chatterbox Multilingual model on startup."""
    try:
        print(f"Loading Chatterbox Multilingual model to {DEVICE}...")
        app_state.tts_model = ChatterboxMultilingualTTS.from_pretrained(
            model_path=MODEL_PATH,
            device=DEVICE
        )
        app_state.model_loaded = True
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        # In a real-world scenario, you might want to exit or set a flag to disable endpoints.
        # For this exercise, we will proceed with a warning.
        pass

# --- Data Models ---
class TTSRequest(BaseModel):
    text: str
    language_id: str = "en" # 'en' for English, 'ar' for Arabic, etc. (ISO 639-1 codes)
    exaggeration: float = 0.5
    cfg_weight: float = 0.5

# --- Utility Functions ---
def generate_audio(text: str, language_id: str, exaggeration: float, cfg_weight: float) -> io.BytesIO:
    """Generates audio using the loaded model and current reference voice."""
    if not app_state.model_loaded:
        raise HTTPException(status_code=503, detail="TTS model is not loaded or failed to initialize.")

    try:
        # Determine the audio prompt path, using the cloned voice if available
        audio_prompt_path = app_state.reference_voice_path

        # Generate the audio
        wav = app_state.tts_model.generate(
            text=text,
            language_id=language_id,
            audio_prompt_path=audio_prompt_path,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight
        )

        # Save the generated audio to a BytesIO buffer
        buffer = io.BytesIO()
        torchaudio.save(buffer, wav.cpu(), app_state.tts_model.sr, format="wav")
        buffer.seek(0)
        return buffer

    except Exception as e:
        print(f"Error during audio generation: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error during TTS generation: {e}")

# --- Endpoints ---

@app.get("/")
async def root():
    return {"message": "Chatterbox TTS API is running. See /docs for endpoints."}

@app.post("/tts", summary="Text-to-Speech with optional Voice Cloning")
async def tts_endpoint(request: TTSRequest):
    """
    Endpoint 1: Receives text and returns an audio file.
    The audio will be in the voice of the last successfully cloned speaker, if any.
    """
    audio_buffer = generate_audio(
        text=request.text,
        language_id=request.language_id,
        exaggeration=request.exaggeration,
        cfg_weight=request.cfg_weight
    )

    # Return the audio file as a streaming response
    return StreamingResponse(
        audio_buffer,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=speech.wav"}
    )

@app.post("/clone_voice", summary="Clone a new reference speaker from an audio file")
async def clone_voice_endpoint(
    audio_file: UploadFile = File(..., description="Audio file of the speaker to clone (e.g., WAV, MP3)."),
    language_id: str = Form(..., description="Language of the audio file (e.g., 'en', 'ar').")
):
    """
    Endpoint 2: Receives an audio file and sets it as the new reference speaker.
    The next TTS request will use this cloned voice.
    """
    if not app_state.model_loaded:
        raise HTTPException(status_code=503, detail="TTS model is not loaded or failed to initialize.")

    # 1. Save the uploaded file temporarily
    temp_file_path = f"temp_reference_{int(time.time())}_{audio_file.filename}"
    try:
        with open(temp_file_path, "wb") as f:
            f.write(await audio_file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    # 2. Validate the audio file as a reference voice
    # In a full implementation, you would check file format, duration, and quality.
    # For Chatterbox, the path is simply passed to the generate function.
    # The model handles the zero-shot voice cloning internally during the next generation.
    
    # 3. Update the global state with the new reference voice path
    app_state.reference_voice_path = temp_file_path
    
    # 4. Clean up old reference file if it exists and is different
    # This is a basic cleanup. A more robust solution would manage a pool of reference voices.
    # We will skip the cleanup for simplicity in this example and rely on the temp file path.

    return {
        "message": "Reference voice successfully set for future TTS generations.",
        "language_id": language_id,
        "reference_file": temp_file_path
    }

