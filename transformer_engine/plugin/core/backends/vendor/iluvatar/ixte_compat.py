"""IXTE compatibility layer for TE-FL's Iluvatar vendor backend.

Map TE-FL v2.17 vendor API names/signatures onto the legacy pybind API
exposed by the IXTE native extension (``rms_forward_affine``,
``ln_forward_affine``, ``cublas_gemm_2d`` ...).  Ops that IXTE does not
provide are intentionally left undeclared so TE-FL's normal policy
fallback (flagos/reference) applies.

Supports both the legacy package layout (``pytorch/_ixte_torch*.so``) and
the official repacked ixte 5.0.0 layout (``pytorch/ixte_torch*.so``).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import sys
import types

import torch

_PACKAGE = "transformer_engine_iluvatar"
_DTYPE_TO_TORCH = {
    0: torch.uint8,
    2: torch.int32,
    4: torch.float32,
    5: torch.float16,
    6: torch.bfloat16,
    7: torch.float8_e4m3fn,
    8: torch.float8_e5m2,
}
_LEGACY_TENSOR_MODULES = (
    "transformer_engine.pytorch.tensor._internal",
    "transformer_engine.pytorch.tensor._internal.float8_blockwise_tensor_base",
    "transformer_engine.pytorch.tensor._internal.float8_tensor_base",
    "transformer_engine.pytorch.tensor._internal.gpfp8_tensor_base",
    "transformer_engine.pytorch.tensor.gpfp8_tensor",
)


def _to_torch_dtype(dtype):
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    try:
        return _DTYPE_TO_TORCH.get(int(dtype))
    except Exception:
        return None


def _contig(t):
    return t.contiguous() if isinstance(t, torch.Tensor) else t


def _legacy_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    try:
        return _DTYPE_TO_TORCH.get(int(dtype), dtype)
    except Exception:
        return dtype


def _install_legacy_tensor_stubs():
    """Old TE tensor modules are imported by some IXTE activation paths."""
    for name in _LEGACY_TENSOR_MODULES:
        try:
            importlib.import_module(name)
            continue
        except Exception:
            pass

        def _missing_attr(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (), {})

        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__getattr__ = _missing_attr
        sys.modules[name] = mod


def _load_raw_extension():
    spec = importlib.util.find_spec(_PACKAGE)
    if spec is None:
        raise ImportError(f"package '{_PACKAGE}' is not installed")
    if spec.origin and spec.origin not in ("namespace", "built-in", "frozen"):
        root = os.path.dirname(os.path.abspath(spec.origin))
    elif spec.submodule_search_locations:
        root = os.path.abspath(list(spec.submodule_search_locations)[0])
    else:
        raise ImportError(f"cannot locate package '{_PACKAGE}'")

    # Preload libixte_common (the native extension depends on it).
    libs = []
    for d in (root, os.path.join(root, "libs")):
        if os.path.isdir(d):
            for n in sorted(os.listdir(d)):
                if n.startswith("libixte_common") and ".so" in n:
                    try:
                        ctypes.CDLL(os.path.join(d, n), mode=ctypes.RTLD_GLOBAL)
                        libs.append(n)
                    except OSError:
                        pass
                    break
    if not libs:
        raise ImportError(f"libixte_common*.so not found under {root}")

    _install_legacy_tensor_stubs()

    pydir = os.path.join(root, "pytorch")
    files = sorted(os.listdir(pydir)) if os.path.isdir(pydir) else []
    path = None
    for prefix in ("_ixte_torch", "ixte_torch"):
        cands = [f for f in files if f.startswith(prefix) and ".so" in f]
        if cands:
            path = os.path.join(pydir, sorted(cands)[0])
            break
    if path is None:
        # Fall back to the importable module (e.g. an existing Python wrapper).
        mod = importlib.import_module(f"{_PACKAGE}.pytorch.ixte_torch")
        if hasattr(mod, "_raw"):
            return mod._raw
        if hasattr(mod, "rms_forward_affine"):
            return mod
        raise ImportError("IXTE native extension not found")

    alias = "_te_iluvatar_raw.ixte_torch"
    if alias in sys.modules:
        return sys.modules[alias]
    if "_te_iluvatar_raw" not in sys.modules:
        parent = types.ModuleType("_te_iluvatar_raw")
        parent.__path__ = []
        sys.modules["_te_iluvatar_raw"] = parent
    spec = importlib.util.spec_from_file_location(alias, path)
    raw = importlib.util.module_from_spec(spec)
    sys.modules[alias] = raw
    spec.loader.exec_module(raw)
    return raw


class IxteCompat:
    """TE-FL v2.17 vendor API over the legacy IXTE pybind extension."""

    def __init__(self, raw):
        self._raw = raw
        # Enum aliases expected by IluvatarBackend.
        self.NVTE_QKV_Format = getattr(raw, "TE_QKV_Format", None)
        self.NVTE_Mask_Type = getattr(raw, "TE_Mask_Type", None)

    def __getattr__(self, name):
        raw = object.__getattribute__(self, "_raw")
        return getattr(raw, name)

    # -------------------------------------------------------- normalization
    def rmsnorm_fwd(self, input, weight, eps, ln_out=None, quantizer=None, otype=None,
                    sm_margin=0, zero_centered_gamma=False):
        w = weight + 1 if zero_centered_gamma else weight
        out, invvar = self._raw.rms_forward_affine(
            _contig(input), tuple(weight.shape), _contig(w), float(eps), quantizer
        )
        od = _to_torch_dtype(otype)
        if od is not None and out.dtype != od:
            out = out.to(od)
        return out, None, invvar

    def rmsnorm_bwd(self, dz, x, rsigma, gamma, sm_margin=0, zero_centered_gamma=False):
        w = gamma + 1 if zero_centered_gamma else gamma
        dx, dw = self._raw.rms_backward_affine(
            _contig(dz), _contig(rsigma), _contig(x),
            tuple(gamma.shape), _contig(w), False, None, 0.0, False
        )
        return dx, dw

    def layernorm_fwd(self, input, weight, bias, eps, ln_out=None, quantizer=None,
                      otype=None, sm_margin=0, zero_centered_gamma=False):
        w = weight + 1 if zero_centered_gamma else weight
        if bias is None:
            bias = torch.zeros_like(weight)
        out, mean, rsigma = self._raw.ln_forward_affine(
            _contig(input), tuple(weight.shape), _contig(w), _contig(bias),
            float(eps), quantizer
        )
        od = _to_torch_dtype(otype)
        if od is not None and out.dtype != od:
            out = out.to(od)
        return out, mean, rsigma

    def layernorm_bwd(self, dz, x, mu, rsigma, gamma, sm_margin=0,
                      zero_centered_gamma=False):
        w = gamma + 1 if zero_centered_gamma else gamma
        dx, dw, db = self._raw.ln_backward_affine(
            _contig(dz), _contig(mu), _contig(rsigma), _contig(x),
            tuple(gamma.shape), _contig(w), torch.zeros_like(gamma),
            False, None, None, 0.0, False
        )
        return dx, dw, db

    # ---------------------------------------------------------------- GEMM
    def generic_gemm(self, A, transA, B, transB, D, quantizer, output_dtype, bias,
                     bias_type, gelu, gelu_in, grad, workspace, workspace_size,
                     accumulate, use_split_accumulator, comm_overlap=None,
                     comm_type=None, extra_output=None, bulk_overlap=False,
                     alpha=1.0, beta=None):
        import torch.nn.functional as F

        if quantizer is not None:
            raise NotImplementedError("generic_gemm quantized path is not mapped")
        if comm_overlap is not None or bulk_overlap:
            raise NotImplementedError("generic_gemm comm overlap path is not mapped")

        target_device = B.device
        if A.device != target_device:
            A = A.to(target_device)
        original_B_shape = None
        if B.ndim == 3:
            original_B_shape = B.shape
            B = B.reshape(-1, B.shape[-1])
        if A.ndim == 3:
            A = A.reshape(-1, A.shape[-1])
        A, B = A.contiguous(), B.contiguous()
        out_rows = B.shape[1 if transB else 0]
        out_cols = A.shape[0 if transA else 1]
        od = _to_torch_dtype(output_dtype) or A.dtype
        out = torch.empty((out_rows, out_cols), dtype=od, device=target_device)
        invalid = self._raw.TEScalingMode.TE_INVALID_SCALING
        self._raw.cublas_gemm_2d(
            A, None, bool(transA), invalid, None,
            B, None, bool(transB), invalid, None,
            out, None, None, None, invalid,
            None, None, False, False,
        )
        if alpha != 1.0:
            out.mul_(alpha)
        if original_B_shape is not None and not transB:
            out = out.view(original_B_shape[0], original_B_shape[1], -1)
        if bias is not None and not grad:
            if bias.device != target_device:
                bias = bias.to(target_device)
            out = out + bias

        gelu_input_ret = None
        if gelu:
            if grad:
                if gelu_in is None:
                    raise ValueError("gelu_in must be provided for a backward GELU GEMM")
                xg = gelu_in.detach().requires_grad_(True)
                with torch.enable_grad():
                    F.gelu(xg, approximate="tanh").backward(out)
                out = xg.grad
            else:
                if gelu_in is not None:
                    gelu_in.copy_(out)
                    gelu_input_ret = gelu_in
                else:
                    gelu_input_ret = out.clone()
                out = F.gelu(out, approximate="tanh")

        if D is not None:
            if D.device != target_device:
                D = D.to(target_device)
            if accumulate:
                D.mul_(beta if beta is not None else 1.0).add_(out)
            else:
                D.copy_(out)
            out = D

        bias_grad = None
        if grad and bias is not None:
            bias_grad = B.sum(dim=0).to(dtype=out.dtype)
        return out, bias_grad, gelu_input_ret, None

    # --------------------------------------------------------------- Softmax
    @staticmethod
    def _to4d(t):
        orig = t.shape
        while t.dim() < 4:
            t = t.unsqueeze(0)
        return t, orig

    @staticmethod
    def _causal_mask_for(x):
        s = x.size(-1)
        mask = torch.triu(torch.ones((s, s), dtype=torch.uint8, device=x.device), diagonal=1)
        return mask.view(1, 1, s, s).expand(x.size(0), 1, s, s).contiguous()

    # scaled_softmax_{forward,backward} and scaled_masked_softmax_{forward,backward}
    # share TE-FL's names/signatures with IXTE, so they are passed through by
    # __getattr__ below without wrappers.

    def scaled_upper_triang_masked_softmax_forward(self, input, scale_factor):
        x, shape = self._to4d(input)
        return self._raw.scaled_masked_softmax_forward(
            x.contiguous(), self._causal_mask_for(x), scale_factor
        ).reshape(shape)

    def scaled_upper_triang_masked_softmax_backward(self, output_grads_, softmax_results_,
                                                    scale_factor):
        og, shape = self._to4d(output_grads_)
        sr, _ = self._to4d(softmax_results_)
        return self._raw.scaled_masked_softmax_backward(
            og.clone(), sr.clone(), scale_factor
        ).reshape(shape)

    def scaled_aligned_causal_masked_softmax_forward(self, input, scale_factor):
        return self.scaled_upper_triang_masked_softmax_forward(input, scale_factor)

    def scaled_aligned_causal_masked_softmax_backward(self, output_grad_, softmax_results_,
                                                      scale_factor):
        return self.scaled_upper_triang_masked_softmax_backward(
            output_grad_, softmax_results_, scale_factor
        )

    # ------------------------------------------------------------------ RoPE
    @staticmethod
    def _norm_freqs(freqs):
        if freqs.dtype != torch.float32:
            freqs = freqs.float()
        return freqs.contiguous()

    def fused_rope_forward(self, input, freqs, start_positions=None, qkv_format=None,
                           interleaved=False, cu_seqlens=None, cp_size=1, cp_rank=0):
        fmt = int(qkv_format) if qkv_format is not None else 0
        f = self._norm_freqs(freqs)
        if fmt == 2:  # THD
            if cu_seqlens is None:
                raise ValueError("cu_seqlens is required for THD format")
            return self._raw.fused_rope_forward_thd(
                input.contiguous(), f, start_positions, bool(interleaved),
                cu_seqlens, int(cp_size), int(cp_rank)
            )
        if start_positions is not None or int(cp_size) != 1 or int(cp_rank) != 0 or interleaved:
            raise NotImplementedError("legacy fused_rope only maps non-CP/non-interleaved SBHD/BSHD")
        if fmt == 0:  # SBHD
            return self._raw.fused_rope_forward(input.contiguous(), f, False, False, 1.0)
        if fmt == 1:  # BSHD -> SBHD -> back
            out = self._raw.fused_rope_forward(
                input.transpose(0, 1).contiguous(), f, False, False, 1.0
            )
            return out.transpose(0, 1).contiguous()
        raise NotImplementedError(f"unsupported qkv_format {qkv_format!r}")

    def fused_rope_backward(self, output_grads, freqs, start_positions=None, qkv_format=None,
                            interleaved=False, cu_seqlens=None, cp_size=1, cp_rank=0):
        fmt = int(qkv_format) if qkv_format is not None else 0
        f = self._norm_freqs(freqs)
        if fmt == 2:  # THD
            if cu_seqlens is None:
                raise ValueError("cu_seqlens is required for THD format")
            return self._raw.fused_rope_backward_thd(
                output_grads.contiguous(), f, bool(interleaved),
                cu_seqlens, int(cp_size), int(cp_rank)
            )
        if start_positions is not None or int(cp_size) != 1 or int(cp_rank) != 0 or interleaved:
            raise NotImplementedError("legacy fused_rope only maps non-CP/non-interleaved SBHD/BSHD")
        if fmt == 0:
            return self._raw.fused_rope_backward(output_grads.contiguous(), f, False, False, 1.0)
        if fmt == 1:
            out = self._raw.fused_rope_backward(
                output_grads.transpose(0, 1).contiguous(), f, False, False, 1.0
            )
            return out.transpose(0, 1).contiguous()
        raise NotImplementedError(f"unsupported qkv_format {qkv_format!r}")

    @staticmethod
    def _qkv_rope_params(qkv_split_arg_list):
        a0, a1, a2 = [int(x) for x in qkv_split_arg_list[:3]]
        if a1 != a2 or a1 <= 0 or a0 % a1:
            raise NotImplementedError("legacy fused_split_rope needs equal q/k/v head dims")
        return a0 // a1, a1

    def fused_qkv_rope_forward(self, qkv_input, q_freqs, k_freqs, start_positions,
                               qkv_split_arg_list, qkv_format=None, interleaved=False,
                               cp_size=1, cp_rank=0):
        fmt = int(qkv_format) if qkv_format is not None else 0
        if start_positions is not None or int(cp_size) != 1 or int(cp_rank) != 0 or interleaved:
            raise NotImplementedError("legacy fused_split_rope only maps non-CP/non-interleaved SBHD/BSHD")
        nq, d = self._qkv_rope_params(qkv_split_arg_list)
        qf, kf = self._norm_freqs(q_freqs), self._norm_freqs(k_freqs)
        if qf.shape != kf.shape or not torch.equal(qf, kf):
            raise NotImplementedError("legacy fused_split_rope uses one shared freqs tensor")
        x = qkv_input.contiguous()
        if fmt == 1:
            x = x.transpose(0, 1).contiguous()
        s, b, ng, total_d = x.shape
        if total_d != (nq + 2) * d:
            raise ValueError("qkv_input last dim does not match qkv_split_arg_list")
        out = self._raw.fused_split_rope_forward(x.view(s, b, ng, nq + 2, d), qf, nq, False)
        q, k, v = out[0], out[1], out[2]
        if fmt == 1:
            q = q.transpose(0, 1).contiguous()
            k = k.transpose(0, 1).contiguous()
            v = v.transpose(0, 1).contiguous()
        return q, k, v

    def fused_qkv_rope_backward(self, q_grad_out, k_grad_out, v_grad_out, q_freqs, k_freqs,
                                qkv_split_arg_list, qkv_format=None, interleaved=False,
                                cp_size=1, cp_rank=0):
        fmt = int(qkv_format) if qkv_format is not None else 0
        if int(cp_size) != 1 or int(cp_rank) != 0 or interleaved:
            raise NotImplementedError("legacy fused_split_rope only maps non-CP/non-interleaved SBHD/BSHD")
        nq, d = self._qkv_rope_params(qkv_split_arg_list)
        qf, kf = self._norm_freqs(q_freqs), self._norm_freqs(k_freqs)
        if qf.shape != kf.shape or not torch.equal(qf, kf):
            raise NotImplementedError("legacy fused_split_rope uses one shared freqs tensor")
        qg, kg, vg = q_grad_out.contiguous(), k_grad_out.contiguous(), v_grad_out.contiguous()
        if fmt == 1:
            qg = qg.transpose(0, 1).contiguous()
            kg = kg.transpose(0, 1).contiguous()
            vg = vg.transpose(0, 1).contiguous()
        gi = self._raw.fused_split_rope_backward(qg, kg, vg, qf, nq, False)
        s, b, ng, nq2, d2 = gi.shape
        gi = gi.reshape(s, b, ng, nq2 * d2)
        if fmt == 1:
            gi = gi.transpose(0, 1).contiguous()
        return gi

    # ------------------------------------------------------------------- MoE
    def moe_permute_fwd(self, input, dtype, indices, num_out_tokens, workspace,
                        max_expanded_token_num):
        return self._raw._moe_permute_fwd(
            input, _legacy_dtype(dtype), indices, num_out_tokens, workspace,
            max_expanded_token_num
        )

    def moe_permute_bwd(self, input, dtype, row_id_map, prob, num_tokens, topK):
        return self._raw._moe_permute_bwd(
            input, _legacy_dtype(dtype), row_id_map, prob, num_tokens, topK
        )

    def moe_unpermute_fwd(self, input, dtype, row_id_map, prob, num_tokens, topK):
        return self._raw._moe_unpermute_fwd(
            input, _legacy_dtype(dtype), row_id_map, prob, num_tokens, topK
        )

    def moe_unpermute_bwd(self, input_bwd, input_fwd, dtype, row_id_map, prob):
        return self._raw._moe_unpermute_bwd(
            input_bwd, input_fwd, _legacy_dtype(dtype), row_id_map, prob
        )


_api = None


def get_ixte_api():
    """Return the cached IXTE compatibility API object."""
    global _api
    if _api is None:
        _api = IxteCompat(_load_raw_extension())
    return _api


def clear_cache():
    global _api
    _api = None
