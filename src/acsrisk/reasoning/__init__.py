"""Evidence-aware reasoning layer (docs/02 §7): local LLM, guideline KB, JSON-schema output, verifier.

The LLM never produces or changes the risk number: it receives the calibrated risk and the agents'
evidence and may only explain it, citing evidence IDs and knowledge-base IDs.
"""
