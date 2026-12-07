"""TensorRT runtime for the selected fusion checkpoint."""

import torch


class Engine:
    def __init__(self, engine_path):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError("TensorRT could not load engine")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT could not create execution context")
        self.inputs = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
            == trt.TensorIOMode.INPUT
        ]
        if (
            set(self.inputs) != {"rgb", "nir"}
            or self.engine.get_tensor_dtype("fused") != trt.float32
        ):
            raise ValueError("Unexpected fusion engine interface")
        self.out = torch.empty(
            tuple(self.engine.get_tensor_shape("fused")),
            device="cuda",
            dtype=torch.float32,
        )

    def __call__(self, r, n):
        for name, value in [("rgb", r), ("nir", n), ("fused", self.out)]:
            if (
                tuple(self.engine.get_tensor_shape(name)) != tuple(value.shape)
                or value.dtype != torch.float32
            ):
                raise ValueError(
                    "Inputs must match engine fixed shape and FP32 boundary"
                )
            if not self.context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError("Could not bind engine data")
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self.out
