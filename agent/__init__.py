"""Role 2 AI agent.

An Ollama-powered assistant that understands natural-language questions about
Iris flowers and, when the user asks for a prediction, calls the team's
existing ``POST /predict`` API (``app_s2``) as a real tool.

The agent never loads or retrains the ML model. The prediction API is the only
source of predictions, and Role 1's Pydantic schemas in ``app_s2.schemas`` are
the source of truth for the tool's input and output contract.
"""

__version__ = "1.0.0"
