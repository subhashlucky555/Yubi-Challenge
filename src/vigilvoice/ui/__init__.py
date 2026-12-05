"""FastAPI Compliance Command Center and self-contained HTML audit report generator."""

from vigilvoice.ui.app import create_app
from vigilvoice.ui.report_html import generate_html_report

__all__ = ["create_app", "generate_html_report"]
