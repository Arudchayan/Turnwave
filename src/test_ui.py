"""Field-test console, served from the canonical HTML asset."""
from pathlib import Path

_WEB_TEST_PAGE = Path(__file__).resolve().parent / 'web' / 'testing.html'
TEST_PAGE = _WEB_TEST_PAGE.read_text(encoding='utf-8')
