"""Local browser interface, served from the canonical HTML asset."""
from pathlib import Path

_WEB_PAGE = Path(__file__).resolve().parent / 'web' / 'index.html'
PAGE = _WEB_PAGE.read_text(encoding='utf-8')
