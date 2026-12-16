from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / 'data'
OUTPUTS_DIR = ROOT_DIR / 'outputs'

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NONE_LABEL = 'NONE'
DEFAULT_THRESHOLD = 0.5
MODEL_PATH = OUTPUTS_DIR / 'model.pkl'
TRANSFORMER_PATH = OUTPUTS_DIR / 'transformer.pt'
ANSWER_PATH = OUTPUTS_DIR / 'answer.csv'
TRANSFORMER_NAME = 'cointegrated/rubert-tiny2'
