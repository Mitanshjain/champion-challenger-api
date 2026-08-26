import random
from app.core.config import CHALLENGER_TRAFFIC_PERCENT


def choose_model() -> str:
    """
    Returns 'challenger' with probability CHALLENGER_TRAFFIC_PERCENT,
    otherwise 'champion'.
    """
    return "challenger" if random.random() < CHALLENGER_TRAFFIC_PERCENT else "champion"