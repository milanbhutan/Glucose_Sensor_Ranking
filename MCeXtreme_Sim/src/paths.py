from pathlib import Path

MCX_DIR = Path(__file__).resolve().parents[1]
SRC = MCX_DIR / "src"
validation_DIR = SRC / "model_validation"
hardware_DIR = SRC / "hardware_model"
analysis_DIR = SRC / "analysis"