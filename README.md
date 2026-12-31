# cartoon-identifier

A small Flask web application called **Cartoon Picture Identifier** that uses Pillow for in-memory image processing, Pydantic for structured JSON output, and Google Gemini (`gemini-3.5-flash-lite`) to identify and describe cartoon, anime, and illustrated pictures.

## Features

- Upload `JPG`, `JPEG`, `PNG`, and `WEBP` images (max **12 MB**) with drag-and-drop and live preview.
- In-memory Pillow validation, orientation fix, resize (max 1024 px), JPEG conversion, and metadata stripping.
- Structured JSON identification with visual clues, cartoon check, description, possible alternatives, confidence level (`High`, `Medium`, `Low`), appearance, clothing, colours, setting, art style, and a friendly greeting.
- Friendly error handling for invalid files, oversized images, network issues, and API rate limits (`429`).

## Setup (Windows CMD)

1. Create a virtual environment:
   ```cmd
   python -m venv .venv
   ```
2. Activate it:
   ```cmd
   .venv\Scripts\activate
   ```
3. Install requirements:
   ```cmd
   pip install -r requirements.txt
   ```
4. Add your API key to a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_actual_api_key
   ```
5. Run the Flask application:
   ```cmd
   python app.py
   ```
6. Open `http://127.0.0.1:5000` in your browser.
