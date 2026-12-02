"""Settings, read from the project's .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

RTSP_URL = os.getenv("RTSP_URL", "rtsp://127.0.0.1:8554/cam")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://wol:wol@127.0.0.1:5433/wol")

# Where kept frames are written (JPEG files; metadata lives in the database).
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
FRAMES_DIR = DATA_DIR / "frames"
MODELS_DIR = ROOT / "tools" / "models"

# Privacy: frames older than this are deleted automatically (unless pinned as evidence).
RETENTION_MINUTES = int(os.getenv("RETENTION_MINUTES", "30"))

# Frame selection
ANALYSIS_FPS = float(os.getenv("ANALYSIS_FPS", "5"))         # frames examined per second
BURST_SECONDS = float(os.getenv("BURST_SECONDS", "1.0"))      # keep at most the sharpest frame per burst
HEARTBEAT_SECONDS = float(os.getenv("HEARTBEAT_SECONDS", "15"))  # keep one frame this often even if nothing changes
ANSWERS_DIR = DATA_DIR / "answers"   # Part 3: answer audio + the live frame shown to the model
QA_RETENTION_MINUTES = int(os.getenv("QA_RETENTION_MINUTES", "1440"))  # question/answer TEXT (no media)
