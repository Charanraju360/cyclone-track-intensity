"""
load_model_compat.py
The .h5 files were saved with Keras 3 (new format with DTypePolicy, module fields).
tf_keras (Keras 2) can't deserialize that config at all.
Solution: rebuild the exact same architecture from scratch, then load weights by name.
Architecture is taken directly from the notebook Cell 37.
"""

import h5py
import numpy as np
import tensorflow as tf


def _build_cnn_lstm(input_shape=(13, 1)):
    """
    Exact architecture from notebook Cell 37:
      Conv1D(64, 3, relu) → MaxPool(2)
      Conv1D(32, 3, relu) → MaxPool(2)
      LSTM(64, return_sequences=True)
      LSTM(32, return_sequences=True)
      LSTM(16, return_sequences=True)
      LSTM(8)
      Dense(1)
    """
    from tensorflow import keras

    model = keras.Sequential([
        keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu',
                            input_shape=input_shape),
        keras.layers.MaxPooling1D(pool_size=2),
        keras.layers.Conv1D(filters=32, kernel_size=3, activation='relu'),
        keras.layers.MaxPooling1D(pool_size=2),
        keras.layers.LSTM(64, activation='relu', return_sequences=True),
        keras.layers.LSTM(32, activation='relu', return_sequences=True),
        keras.layers.LSTM(16, activation='relu', return_sequences=True),
        keras.layers.LSTM(8,  activation='relu'),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def load_h5_model_compat(path: str):
    """
    Load a CNN-LSTM model saved with Keras 3 into TF 2.20.
    Rebuilds architecture then copies weights layer by layer from h5.
    """
    model = _build_cnn_lstm(input_shape=(13, 1))

    # Run a dummy forward pass to build all weight tensors
    dummy = np.zeros((1, 13, 1), dtype=np.float32)
    model.predict(dummy, verbose=0)

    # Load weights from h5 file
    with h5py.File(path, 'r') as f:
        _load_weights_from_h5(model, f)

    return model


def _load_weights_from_h5(model, h5file):
    """
    Walk the h5 file and copy weight arrays into the model.
    Handles both Keras 2 and Keras 3 h5 layouts.
    """
    # Try Keras 3 layout first: /model_weights/<layer>/<layer>/<weights>
    if 'model_weights' in h5file:
        weight_group = h5file['model_weights']
    elif '_layer_checkpoint_dependencies' in h5file:
        weight_group = h5file
    else:
        weight_group = h5file

    # Collect all weight arrays from h5 into a flat name→array dict
    all_weights = {}
    _collect_weights(weight_group, all_weights, prefix='')

    if not all_weights:
        raise ValueError(f"No weights found in h5 file. Keys: {list(h5file.keys())}")

    # Try direct load first (fastest path)
    try:
        model.load_weights(h5file.filename)
        return
    except Exception:
        pass

    # Manual assignment: match model weights to h5 arrays by shape
    model_weights = model.weights
    h5_arrays = sorted(all_weights.items())  # list of (name, array)

    # Filter h5 arrays that match model weight shapes
    matched = _match_by_shape(model_weights, [v for _, v in h5_arrays])

    if matched:
        for w, arr in zip(model_weights, matched):
            w.assign(arr)
    else:
        raise ValueError(
            f"Could not match weights. Model expects {[w.shape for w in model_weights]}\n"
            f"H5 has shapes: {[v.shape for _, v in h5_arrays]}"
        )


def _collect_weights(group, result, prefix):
    """Recursively collect all numpy arrays from an h5 group."""
    import h5py
    for key in group.keys():
        item = group[key]
        full_key = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Dataset):
            result[full_key] = item[()]
        elif isinstance(item, h5py.Group):
            _collect_weights(item, result, full_key)


def _match_by_shape(model_weights, h5_arrays):
    """
    Match model weight tensors to h5 arrays purely by shape.
    Returns a list aligned with model_weights, or None if it fails.
    """
    # Filter to only arrays that could be weights (exclude scalars/metadata)
    candidates = [a for a in h5_arrays if hasattr(a, 'shape') and len(a.shape) > 0]

    if len(candidates) < len(model_weights):
        return None

    # Try to find a contiguous subsequence of candidates matching all model shapes
    model_shapes = [tuple(w.shape) for w in model_weights]
    cand_shapes  = [tuple(a.shape) for a in candidates]

    # Exact match in order
    if len(candidates) == len(model_weights):
        if all(ms == cs for ms, cs in zip(model_shapes, cand_shapes)):
            return candidates

    # Search for matching window
    n = len(model_shapes)
    for start in range(len(candidates) - n + 1):
        window = candidates[start:start+n]
        if all(tuple(w.shape) == tuple(a.shape)
               for w, a in zip(model_weights, window)):
            return window

    return None


if __name__ == '__main__':
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else 'models/cnn_lstm_latitude_model.h5'
    print(f"Testing compat load: {path}")
    try:
        m = load_h5_model_compat(path)
        print(f"✅ Model loaded: {m.input_shape} → {m.output_shape}")
        test = np.random.rand(1, 13, 1).astype(np.float32)
        pred = m.predict(test, verbose=0)
        print(f"✅ Prediction: {pred.flatten()[0]:.4f}")
        print("🟢 OK")
    except Exception:
        import traceback
        traceback.print_exc()
