"""startup engine.

Each month has three owners. Management writes intent (`actions`), the world
model writes judgments (`judgments`), and the engine owns all arithmetic
(`finance`, `capital`). `market` applies the opening's exogenous tape, `../validation.py`
rejects what the engine cannot apply or what would fabricate an outcome, `prompt`
tells the world model what happened this month, and `staged_dynamics` runs the
execution, commercial, and capital judgment stages.
"""
