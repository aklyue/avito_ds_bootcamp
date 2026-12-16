from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / 'data'
OUTPUTS_DIR = ROOT_DIR / 'outputs'

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NONE_LABEL = 'NONE'
DEFAULT_THRESHOLD = 0.3
MODEL_PATH = OUTPUTS_DIR / 'model.pkl'
ANSWER_PATH = OUTPUTS_DIR / 'answer.csv'
