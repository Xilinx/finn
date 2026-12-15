import abc
from abc import ABC, abstractmethod
from onnx import NodeProto as NodeProto
from qonnx.core.modelwrapper import ModelWrapper as ModelWrapper
from qonnx.util.basic import get_num_default_workers as get_num_default_workers

class Transformation(ABC, metaclass=abc.ABCMeta):
    def __init__(self) -> None: ...
    @abstractmethod
    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]: ...

class NodeLocalTransformation(Transformation, metaclass=abc.ABCMeta):
    def __init__(self, num_workers: int | None = None) -> None: ...
    @abstractmethod
    def applyNodeLocal(self, node: NodeProto) -> tuple[NodeProto, bool]: ...
    ref_input_model: ModelWrapper
    def apply(self, model: ModelWrapper) -> tuple[ModelWrapper, bool]: ...
