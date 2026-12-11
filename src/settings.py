"""Central configuration, read from environment variables or a local .env file.

Copy .env.example to .env and fill in your own values. The .env file is
git-ignored, so credentials never end up in the repository.
"""
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("NEO4J_PASSWORD", "")

# OpenAI-compatible chat endpoint (LM Studio by default)
LM_SERVER = os.getenv("LM_SERVER", "http://localhost:1234/v1/chat/completions")
