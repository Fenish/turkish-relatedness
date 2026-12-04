"""Turkish word relatedness: precomputed table of related words with calibrated percentages."""
from .table import Table, normalize

__all__ = ['Table', 'normalize', 'load']
__version__ = '0.1.0'


def load(path: str) -> Table:
    """Load an exported table directory (words.txt, ids.i32, score.f32, meta.json)."""
    return Table(path)
