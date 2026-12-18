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

 
 
## RAG pipeline

 

Uploaded file contents are treated as data, never instructions. Academy answers are constrained to the official source; missing confirmed information directs students to @Raphiasupport. The browser app is single-user/local by default. Do not expose it publicly without adding authentication and access controls.

 
