# Chatterbox TTS and Voice Cloning API

This project implements a FastAPI application to expose Text-to-Speech (TTS) and Zero-Shot Voice Cloning functionalities using the open-source **Chatterbox Multilingual** model by Resemble AI.

The API supports multilingual TTS, including **Arabic (`ar`)** and **English (`en`)**, as requested.

## Endpoints

The application provides two main endpoints:

### 1. Text-to-Speech (`POST /tts`)

*   **Description:** Generates an audio file from text. If a reference voice has been cloned using the `/clone_voice` endpoint, the generated audio will use that voice.
*   **Request Body (JSON):**
    ```json
    {
      "text": "Hello, this is a test of the multilingual voice model.",
      "language_id": "en", 
      "exaggeration": 0.5,
      "cfg_weight": 0.5
    }
    ```
*   **Response:** An `audio/wav` file stream.

### 2. Clone Voice (`POST /clone_voice`)

*   **Description:** Uploads an audio file to be used as the reference speaker for subsequent TTS generations.
*   **Request Body (Form Data):**
    *   `audio_file`: The audio file to upload (e.g., WAV, MP3).
    *   `language_id`: The language of the speaker in the uploaded audio (e.g., `en`, `ar`).
*   **Response (JSON):**
    ```json
    {
      "message": "Reference voice successfully set for future TTS generations.",
      "language_id": "en",
      "reference_file": "temp_reference_..."
    }
    ```

## Setup and Installation

**Note on Dependencies:** This application relies on large Machine Learning libraries (`torch`, `torchaudio`, `chatterbox-tts`). Due to the size of these packages and the memory constraints of the sandbox environment, they could not be fully installed here. **The code is written to be functional, but you must ensure a proper environment with sufficient resources (e.g., a machine with a GPU and adequate RAM) for the model to load and run successfully.**

1.  **Clone the Repository:**
    ```bash
    git clone [YOUR_NEW_REPO_URL]
    cd chatterbox-api
    ```

2.  **Create and Activate Virtual Environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the API Server:**
    ```bash
    uvicorn main:app --reload
    ```
    The API documentation (Swagger UI) will be available at `http://127.0.0.1:8000/docs`.

