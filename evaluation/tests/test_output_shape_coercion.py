import numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.evaluate import _coerce_output_shape

def test_n1_vs_n_coerced():
    y, f = _coerce_output_shape(np.zeros((5, 1)), np.zeros(5)); assert y.shape == (5,) and f
def test_n_vs_n1_coerced():
    y, f = _coerce_output_shape(np.zeros(5), np.zeros((5, 1))); assert y.shape == (5, 1) and f
def test_equal_untouched():
    y, f = _coerce_output_shape(np.zeros((5, 3)), np.zeros((5, 3))); assert y.shape == (5, 3) and not f
def test_real_mismatch_not_coerced():
    y, f = _coerce_output_shape(np.zeros((5, 190, 1024)), np.zeros((5, 191, 1024))); assert y.shape == (5, 190, 1024) and not f
def test_field_vs_flat_not_coerced():
    y, f = _coerce_output_shape(np.zeros((5, 4)), np.zeros(20)); assert not f
