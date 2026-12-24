"""MLServer runtime for Keras 3 model archives."""
from __future__ import annotations

import numpy as np
from mlserver import MLModel
from mlserver.codecs import decode_args
from mlserver.utils import get_model_uri


class KerasModel(MLModel):
    async def load(self) -> bool:
        import keras

        self._model = keras.saving.load_model(await get_model_uri(self._settings), compile=False)
        return True

    @decode_args
    async def predict(self, predict: np.ndarray) -> np.ndarray:
        probabilities = self._model.predict(np.asarray(predict, dtype=np.float32), verbose=0)
        return np.asarray(np.argmax(probabilities, axis=1), dtype=np.int64)
