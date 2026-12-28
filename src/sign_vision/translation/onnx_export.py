"""Zero-dependency ONNX (opset 13) graph exporter for temporal sign sequence models.

Compiles the complete SignVision Temporal Kinematic Pyramid + StandardScaler + MLP
pipeline directly into a portable binary `model.onnx` file that accepts `(batch, T, F)`
float32 sequences and emits `(batch, num_classes)` float32 logits with zero Python
preprocessing required at runtime (compatible with ONNXRuntime CPU, CoreML, CUDA,
and C++/ROS2 edge robot deployments).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np

# ONNX TensorProto.DataType constants
_ONNX_FLOAT = 1
_ONNX_INT64 = 7

# ONNX AttributeProto.AttributeType constants
_ATTR_INT = 2
_ATTR_INTS = 7


def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_number: int, wire_type: int) -> bytes:
    return _varint((field_number << 3) | wire_type)


def _field_varint(field_number: int, val: int) -> bytes:
    return _tag(field_number, 0) + _varint(val)


def _field_bytes(field_number: int, data: bytes) -> bytes:
    return _tag(field_number, 2) + _varint(len(data)) + data


def _field_str(field_number: int, text: str) -> bytes:
    return _field_bytes(field_number, text.encode("utf-8"))


def _packed_int64(field_number: int, values: Sequence[int]) -> bytes:
    payload = b"".join(_varint(int(v)) for v in values)
    return _field_bytes(field_number, payload)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr)
    if a.dtype == np.float32:
        dtype_code = _ONNX_FLOAT
    elif a.dtype == np.int64:
        dtype_code = _ONNX_INT64
    else:
        a = np.ascontiguousarray(a, dtype=np.float32)
        dtype_code = _ONNX_FLOAT

    parts = bytearray()
    if a.ndim > 0:
        parts += _packed_int64(1, [int(d) for d in a.shape])
    parts += _field_varint(2, dtype_code)
    parts += _field_str(8, name)
    parts += _field_bytes(9, a.tobytes())
    return bytes(parts)


def _attr_int(name: str, value: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, int(value)) + _field_varint(20, _ATTR_INT)


def _attr_ints(name: str, values: Sequence[int]) -> bytes:
    parts = bytearray()
    parts += _field_str(1, name)
    for v in values:
        parts += _field_varint(8, int(v))  # AttributeProto.ints = field 8
    parts += _field_varint(20, _ATTR_INTS)
    return bytes(parts)


def _node_proto(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    parts = bytearray()
    for inp in inputs:
        parts += _field_str(1, inp)
    for out in outputs:
        parts += _field_str(2, out)
    parts += _field_str(3, name)
    parts += _field_str(4, op_type)
    for attr in attrs:
        parts += _field_bytes(5, attr)
    return bytes(parts)


def _value_info_proto(name: str, elem_type: int, dims: Sequence[Union[int, str]]) -> bytes:
    shape_parts = bytearray()
    for d in dims:
        if isinstance(d, int):
            dim_msg = _field_varint(1, d)
        else:
            dim_msg = _field_str(2, str(d))
        shape_parts += _field_bytes(1, dim_msg)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, bytes(shape_parts))
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def export_temporal_pyramid_mlp_onnx(
    *,
    output_path: Union[str, Path],
    seq_len: int,
    feature_dim: int,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    layer_weights: Sequence[np.ndarray],
    layer_biases: Sequence[np.ndarray],
    activation: str = "relu",
) -> Path:
    """Writes a self-contained ONNX opset-13 model for `(batch, seq_len, feature_dim) -> (batch, C)`.

    Graph structure:
      1. Temporal Kinematic Pyramid (8 * feature_dim):
         - seg0 = ReduceMean(X[:, 0 : t1, :], axis=1)
         - seg1 = ReduceMean(X[:, t1 : t2, :], axis=1)
         - seg2 = ReduceMean(X[:, t2 : T, :], axis=1)
         - g_mean = ReduceMean(X, axis=1)
         - net_delta = seg2 - seg0
         - vel = X[:, 1:T, :] - X[:, 0:T-1, :]
         - vel_mean = ReduceMean(vel, axis=1)
         - vel_abs = Abs(vel)
         - vel_abs_mean = ReduceMean(vel_abs, axis=1)
         - vel_abs_max = ReduceMax(vel_abs, axis=1)
         - feat = Concat([seg0, seg1, seg2, g_mean, net_delta, vel_mean, vel_abs_mean, vel_abs_max], axis=1)
      2. StandardScaler: z = (feat - mean) / scale
      3. Dense MLP stack: (MatMul + Add + Activation)* + final linear logits
    """
    t = int(seq_len)
    f = int(feature_dim)
    if t < 3:
        raise ValueError(f"seq_len must be >= 3 for temporal pyramid export, got {t}")
    if len(layer_weights) == 0 or len(layer_weights) != len(layer_biases):
        raise ValueError("layer_weights and layer_biases must be non-empty and equal length.")

    t1 = max(1, t // 3)
    t2 = max(t1 + 1, (2 * t) // 3)
    num_classes = int(layer_weights[-1].shape[1])

    inits: List[bytes] = []
    nodes: List[bytes] = []

    def add_i64(name: str, vals: Sequence[int]) -> str:
        inits.append(_tensor_proto(name, np.asarray(vals, dtype=np.int64)))
        return name

    def add_f32(name: str, arr: np.ndarray) -> str:
        inits.append(_tensor_proto(name, np.asarray(arr, dtype=np.float32)))
        return name

    ax1 = add_i64("c_axis_1", [1])
    s_0 = add_i64("c_0", [0])
    s_1 = add_i64("c_1", [1])
    s_t1 = add_i64("c_t1", [t1])
    s_t2 = add_i64("c_t2", [t2])
    s_tm1 = add_i64("c_tm1", [t - 1])
    s_t = add_i64("c_t", [t])

    # 3 temporal segments
    nodes.append(_node_proto("Slice", ["sequence", s_0, s_t1, ax1], ["x_seg0"], "slice_seg0"))
    nodes.append(_node_proto("Slice", ["sequence", s_t1, s_t2, ax1], ["x_seg1"], "slice_seg1"))
    nodes.append(_node_proto("Slice", ["sequence", s_t2, s_t, ax1], ["x_seg2"], "slice_seg2"))

    rm_attrs = [_attr_ints("axes", [1]), _attr_int("keepdims", 0)]
    nodes.append(_node_proto("ReduceMean", ["x_seg0"], ["seg0"], "mean_seg0", rm_attrs))
    nodes.append(_node_proto("ReduceMean", ["x_seg1"], ["seg1"], "mean_seg1", rm_attrs))
    nodes.append(_node_proto("ReduceMean", ["x_seg2"], ["seg2"], "mean_seg2", rm_attrs))
    nodes.append(_node_proto("ReduceMean", ["sequence"], ["g_mean"], "mean_global", rm_attrs))
    nodes.append(_node_proto("Sub", ["seg2", "seg0"], ["net_delta"], "sub_net_delta"))

    # Velocity & motion energy
    nodes.append(_node_proto("Slice", ["sequence", s_1, s_t, ax1], ["x_next"], "slice_next"))
    nodes.append(_node_proto("Slice", ["sequence", s_0, s_tm1, ax1], ["x_prev"], "slice_prev"))
    nodes.append(_node_proto("Sub", ["x_next", "x_prev"], ["vel"], "sub_vel"))
    nodes.append(_node_proto("ReduceMean", ["vel"], ["vel_mean"], "mean_vel", rm_attrs))
    nodes.append(_node_proto("Abs", ["vel"], ["vel_abs"], "abs_vel"))
    nodes.append(_node_proto("ReduceMean", ["vel_abs"], ["vel_abs_mean"], "mean_vel_abs", rm_attrs))
    nodes.append(_node_proto("ReduceMax", ["vel_abs"], ["vel_abs_max"], "max_vel_abs", rm_attrs))

    nodes.append(
        _node_proto(
            "Concat",
            ["seg0", "seg1", "seg2", "g_mean", "net_delta", "vel_mean", "vel_abs_mean", "vel_abs_max"],
            ["pyramid_feat"],
            "concat_pyramid",
            [_attr_int("axis", 1)],
        )
    )

    # StandardScaler normalization
    safe_scale = np.where(np.abs(scaler_scale) < 1e-8, 1.0, scaler_scale).astype(np.float32)
    mean_name = add_f32("scaler_mean", scaler_mean.astype(np.float32).reshape(1, -1))
    scale_name = add_f32("scaler_scale", safe_scale.reshape(1, -1))
    nodes.append(_node_proto("Sub", ["pyramid_feat", mean_name], ["centered"], "scaler_sub"))
    nodes.append(_node_proto("Div", ["centered", scale_name], ["scaled"], "scaler_div"))

    # Dense MLP stack
    act_op = "Tanh" if activation.lower() == "tanh" else "Relu"
    prev_tensor = "scaled"
    n_layers = len(layer_weights)
    for idx, (w_mat, b_vec) in enumerate(zip(layer_weights, layer_biases)):
        w_name = add_f32(f"mlp_w_{idx}", np.asarray(w_mat, dtype=np.float32))
        b_name = add_f32(f"mlp_b_{idx}", np.asarray(b_vec, dtype=np.float32).reshape(1, -1))
        mm_out = f"mlp_mm_{idx}"
        is_last = idx == (n_layers - 1)
        add_out = "logits" if is_last else f"mlp_pre_{idx}"
        nodes.append(_node_proto("MatMul", [prev_tensor, w_name], [mm_out], f"matmul_{idx}"))
        nodes.append(_node_proto("Add", [mm_out, b_name], [add_out], f"bias_add_{idx}"))
        if not is_last:
            act_out = f"mlp_act_{idx}"
            nodes.append(_node_proto(act_op, [add_out], [act_out], f"act_{idx}"))
            prev_tensor = act_out

    graph_parts = bytearray()
    for n in nodes:
        graph_parts += _field_bytes(1, n)
    graph_parts += _field_str(2, "sign_vision_temporal_pyramid_mlp")
    for init in inits:
        graph_parts += _field_bytes(5, init)
    graph_parts += _field_bytes(11, _value_info_proto("sequence", _ONNX_FLOAT, ["batch", t, f]))
    graph_parts += _field_bytes(12, _value_info_proto("logits", _ONNX_FLOAT, ["batch", num_classes]))

    opset_proto = _field_str(1, "") + _field_varint(2, 13)

    model_parts = bytearray()
    model_parts += _field_varint(1, 7)  # ir_version = 7
    model_parts += _field_str(2, "sign_vision")
    model_parts += _field_str(3, "0.5.0")
    model_parts += _field_bytes(7, bytes(graph_parts))
    model_parts += _field_bytes(8, opset_proto)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_bytes(bytes(model_parts))
    return out_file
