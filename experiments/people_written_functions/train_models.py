"""Train one model per function of a batch. usage: train_models.py FUNCTIONS_FILE KEPT_JSON ROUND OUT_DIR

Prints accuracies only; which function each model learned goes to OUT_DIR/programs.json, which nobody opens before the round is judged.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import generate_programs as g
import train_program_hosts as t
from prepare import load

MODELS, STEPS = 40, 8000

if __name__ == "__main__":
    functions, number = load(sys.argv[1]), int(sys.argv[3])
    batch = json.loads(Path(sys.argv[2]).read_text())[MODELS * (number - 1):MODELS * number]
    assert len(batch) == MODELS
    g.apply = lambda op, s, x: functions.apply(op[1], s)
    t.programs = lambda *_: [[("list function", name)] for name in batch]
    sys.argv = ["", "3", str(960 + number), sys.argv[4], str(MODELS), str(STEPS)]
    t.main()
