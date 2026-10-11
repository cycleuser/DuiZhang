"""Application constants for DuiZhang."""

APP_NAME = "DuiZhang"
APP_VERSION = "0.1.0"
DEFAULT_LANGUAGE = "zh"

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_CHAT_MODEL = "huihui_ai/qwen3.5-abliterated:0.8B"
DEFAULT_EMBED_MODEL = "huihui_ai/lfm2.5-abliterated:latest"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_RETRIEVER_K = 5
DEFAULT_MAX_SAMPLES = 1000
DEFAULT_EVAL_SAMPLES = 10
DEFAULT_GEN_TEMPERATURE = 0.7
DEFAULT_EVAL_TEMPERATURE = 0.1

DEFAULT_MAX_RETRIES = 3
DEFAULT_REQUEST_DELAY = 1.0
DEFAULT_MAX_PATH_LENGTH = 200

COUPLET_DATA_FILES = {"first_line": "in.txt", "second_line": "out.txt"}

EVALUATION_METRICS = [
    "pos_match", "structure_match", "rhythm_match",
    "tone_match", "content_relevance", "imagery_correspondence",
]

BASE_METRICS = ["length_match", "no_duplicate"]

LLM_EVAL_DIMENSIONS = [
    "pos_match", "structure_match", "rhythm_match",
    "tone_match", "content_relevance", "imagery_correspondence",
]

DIRECTIONS = ["first_to_second", "second_to_first", "mixed"]

CHINESE_PUNCTUATION = "，。、；：？！"
ENGLISH_PUNCTUATION = ",.;:?!"
ALL_PUNCTUATION = CHINESE_PUNCTUATION + ENGLISH_PUNCTUATION
