import abc
import numpy.typing as npt
from abc import ABC, abstractmethod
from collections.abc import Mapping
from onnx import GraphProto as GraphProto
from onnx import NodeProto as NodeProto
from onnx import TensorProto as TensorProto
from qonnx.core.modelwrapper import ModelWrapper as ModelWrapper
from qonnx.util.basic import get_by_name as get_by_name
from qonnx.util.basic import get_preferred_qonnx_opset as get_preferred_qonnx_opset
from typing import Any, Sequence

class CustomOp(ABC, metaclass=abc.ABCMeta):
    onnx_node: NodeProto
    onnx_opset_version: int
    def __init__(self, onnx_node: NodeProto, onnx_opset_version: int = ...) -> None: ...
    def get_nodeattr_def(
        self, name: str
    ) -> tuple[
        str,
        bool,
        int | float | str | bool | npt.NDArray | list[str | int | float],
        set[str | int | float] | None,
    ]: ...
    def get_nodeattr_allowed_values(
        self, name: str
    ) -> (
        str
        | bool
        | int
        | float
        | npt.NDArray
        | list[str | int | float]
        | set[str | int | float]
        | None
    ): ...
    def get_nodeattr(self, name: str) -> Any: ...
    def set_nodeattr(
        self,
        name: str,
        value: int | float | str | bool | npt.NDArray | list[str | int | float] | None,
    ) -> None: ...
    def make_const_shape_op(self, shape: Sequence[int] | npt.NDArray) -> NodeProto: ...
    @abstractmethod
    def get_nodeattr_types(
        self,
    ) -> Mapping[
        str,
        tuple[str, bool, int | float | str | bool | npt.NDArray | list[str | int | float]]
        | tuple[
            str,
            bool,
            int | float | str | bool | npt.NDArray | list[str | int | float],
            set[str | int | float] | None,
        ],
    ]: ...
    @abstractmethod
    def make_shape_compatible_op(self, model: ModelWrapper) -> NodeProto: ...
    @abstractmethod
    def infer_node_datatype(self, model: ModelWrapper) -> None: ...
    @abstractmethod
    def execute_node(self, context: dict[str, npt.NDArray], graph: GraphProto) -> None: ...
    @abstractmethod
    # qonnx ops return their check messages (FINN reports them); the base returns nothing
    def verify_node(self) -> list[str] | None: ...
