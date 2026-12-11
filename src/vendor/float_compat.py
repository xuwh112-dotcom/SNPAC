import numpy as np

def _supported_float_type(dtype):
    d = np.dtype(dtype)
    if d.kind == "c":
        raise ValueError("Complex images are not supported")
    return np.float32 if d in (np.dtype("float16"), np.dtype("float32")) else np.float64
