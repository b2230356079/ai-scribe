

AI Scribe is a FastAPI-based backend service that transcribes meeting audio recordings locally using faster-whisper (large-v3-turbo) with CUDA/FP16 acceleration,
then passes the resulting transcript to the Google Gemini API to extract structured, 
Pydantic-validated JSON containing meeting summaries, decisions, and action items.
The system uses SQLModel and PostgreSQL for relational persistence, implementing a one-to-many architecture where each Meeting record is linked via foreign keys to its associated Decision and ActionItem records, with action items storing task, owner, due date, detail, and status information.
