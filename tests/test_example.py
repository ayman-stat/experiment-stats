import importlib.util
from pathlib import Path


def test_hillstrom_readout_runs():
    path = Path(__file__).resolve().parents[1] / "examples" / "hillstrom_readout.py"
    spec = importlib.util.spec_from_file_location("readout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = mod.main()
    assert "no sign of a broken split" in text
    assert text.count("| Mens offer |") == 3
