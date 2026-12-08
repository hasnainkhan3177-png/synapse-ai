"""Vercel serverless WSGI entrypoint for SYNAPSE AI."""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Vercel's deployment directory is read-only; use /tmp for ephemeral SQLite and uploads.
if os.environ.get("VERCEL") and not os.environ.get("SYNAPSE_DATA_DIR"):
    os.environ["SYNAPSE_DATA_DIR"] = "/tmp/synapse"

from app import app  # noqa: E402, F401
