# Raphia Academy AI Learning Companion

A local, browser-based RAG chatbot for Raphia Academy. It uses Gemini for embeddings and answer generation, with separate retrieval for official Academy information and a student's own study materials. This is a standalone web app; it does not run as a Telegram bot.

## What it does

- Answer Academy questions from a separately indexed official knowledge base.
- Tutor from the student's separately indexed course documents.
- Generate and download pictures with Gemini's image model.
- Accept PDF, DOCX, PPTX, and TXT files.
- Show retrieved source excerpts and page/slide numbers.
- Keep document vectors in a local SQLite database.
- Delete uploaded documents and their associated chunks.
- Refuse to invent Academy details when confirmed source information is missing.

The official Academy source is bundled at `knowledge/raphia_academy_knowledge_base.txt`, reconstructed from the previously indexed official document. Use **Load official Academy knowledge** in the sidebar to index it. Upload student notes to **My study materials**. After indexing, the chat switches to the matching space; the app does not mix these collections.

## Requirements

- Python 3.11 or 3.12
- A Gemini API key from Google AI Studio

## Install

From this directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your key to `.env`:

```dotenv
GEMINI_API_KEY=your_key_here
```

Keep the key private. `.env` and `data/` are excluded from Git. The interface can be previewed without a key, but indexing and chat require Gemini credentials.

Use **Create a picture with Gemini** in the app to enter an image prompt. Generated pictures are held in the current browser session and can be downloaded. Image generation uses `GEMINI_IMAGE_MODEL` (defaults to the lower-cost Gemini 3.1 Flash Lite Image model) and may incur API charges; the Gemini API key needs image-generation quota enabled.

## Run

```powershell
streamlit run app.py
```

Choose **About Raphia Academy** or **My course materials** above the chat. Add files to the matching collection in the sidebar. After a successful upload, the chat automatically switches to that collection. If files are in the other collection, the app offers a one-click switch. The first index operation creates Gemini embeddings and may take some time.

## RAG pipeline

1. Extract text and page/slide locations from uploaded documents.
2. Remove lines marked `[FILL IN]` or `[CONFIRM]` from official Academy materials.
3. Split text into overlapping chunks.
4. Generate Gemini retrieval embeddings.
5. Store documents and vectors in SQLite with a separate `academy` or `student` scope.
6. Embed each question and rank only chunks from the selected scope.
7. Ask Gemini to answer from retrieved excerpts and display source citations.

Uploaded file contents are treated as data, never instructions. Academy answers are constrained to the official source; missing confirmed information directs students to @Raphiasupport. The browser app is single-user/local by default. Do not expose it publicly without adding authentication and access controls.

## Tests

```powershell
pytest -q
```

Tests cover chunk overlap, vector ranking, source-scope separation, source citations, document parsing, and deletion without requiring a Gemini API call.

## GitHub

The project is not pushed yet. Create a GitHub repository and configure its remote only after reviewing the UI and confirming the repository destination. Never commit `.env`, API keys, or the local `data/` database.
