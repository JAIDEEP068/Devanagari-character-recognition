from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
TRAIN_DIR = RAW_DATA_DIR / "DevanagariHandwrittenCharacterDataset" / "Train"
TEST_DIR = RAW_DATA_DIR / "DevanagariHandwrittenCharacterDataset" / "Test"

MODEL_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

IMG_SIZE = (32, 32)
NUM_CHANNELS = 1
NUM_CLASSES = 46
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.15
SEED = 42

CNN_MODEL_PATH = MODEL_DIR / "devanagari_cnn.keras"
BASELINE_MODEL_PATH = MODEL_DIR / "devanagari_dense_baseline.keras"
HISTORY_PATH = MODEL_DIR / "history.json"
BASELINE_HISTORY_PATH = MODEL_DIR / "history_baseline.json"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

INVERT_DEMO_INPUT = False
