"""Tests for the runtime-checkable `Decoder` protocol."""

from __future__ import annotations

import numpy as np

from qec_atom.data.data_classes import InputData
from qec_atom.evaluation.protocol import Decoder


class _ValidDecoder:
    def predict(self, input: InputData) -> np.ndarray:
        return np.zeros((len(input), 2), dtype=bool)


class _NoPredict:
    pass


class _WrongName:
    def decode(self, input: InputData) -> np.ndarray:
        return np.zeros((len(input), 2), dtype=bool)


def test_decoder_protocol_is_runtime_checkable():
    assert isinstance(_ValidDecoder(), Decoder)


def test_class_without_predict_is_not_decoder():
    assert not isinstance(_NoPredict(), Decoder)


def test_class_with_wrong_method_name_is_not_decoder():
    assert not isinstance(_WrongName(), Decoder)
