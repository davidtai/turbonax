"""The numpy float64 reference rounders: the checks' and the parity tests' reference, never a pack builder's.

Every rounding that writes a pack runs on the GPU through formats.gpu_lut.round_tensor. These are the CPU copies the
GPU paths are compared against (tests/gpu_rounding_parity.py, quantize_hint4l.py --oracle, the box checks). A pack
builder that imports this package is a defect: tests/round_tensor_test.py checks that no builder loads it."""
