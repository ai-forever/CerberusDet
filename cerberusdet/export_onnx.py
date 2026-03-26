import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from cerberusdet.models.experimental import attempt_load

LOGGER = logging.getLogger(__name__)


class CerberusONNXWrapper(nn.Module):
    """ONNX-exportable wrapper for CerberusDet.

    Resolves all ONNX-incompatible operations:
    1. Dict return         → fixed-order tuple output
    2. Dynamic exec plan   → pre-computed static block order
    3. isinstance routing  → pre-computed wiring instructions
    4. Mutable state dicts → flat tensor cache
    5. Detect head branch  → export mode (returns decoded ``y`` only)
    """

    # Wiring instruction types
    _PASSTHROUGH = 0  # input is previous block output
    _BRANCH = 1  # input from branching point (cached)
    _BACKBONE_MID = 2  # input from backbone intermediate output (list index)
    _NECK_MID = 3  # input from saved neck layer (cached)

    def __init__(self, model):
        super().__init__()
        self.blocks = model.blocks
        self.controllers = model.controllers
        self.neck_head_save = set(model.neck_head_save)

        self.task_order = list(model.heads.keys())
        self.head_block_indices = [model.heads[tid] for tid in self.task_order]

        self.exec_order, self.branching_ids = model.execution_plan(self.task_order)
        self.wiring = self._precompute_wiring()

        for head_idx in self.head_block_indices:
            head = self.blocks[head_idx]
            head.export = True
            head.dynamic = True  # recompute anchors on first warmup pass

    def _precompute_wiring(self) -> List[Tuple[int, list]]:
        """Pre-compute input wiring for each block in execution order.

        Each entry maps a block index to a list of ``(wire_type, source_index,
        sub_index)`` tuples that describe where the block's input comes from.
        This replaces the dynamic routing logic in ``CerberusDet.forward``
        (``cerberus.py``) with a static, ONNX-traceable lookup.
        """
        wiring = []
        for idx in self.exec_order:
            ctrl = self.controllers[idx]
            block = self.blocks[idx]
            parent_index = ctrl.parent_index

            if parent_index is None:
                # Root block (backbone entry) — receives raw image tensor.
                # Matches cerberus.py where [x] is unwrapped to x for single input.
                specs = [(self._PASSTHROUGH, -1, -1)]
            elif isinstance(parent_index, int):
                if parent_index in self.branching_ids:
                    specs = [(self._BRANCH, parent_index, -1)]
                else:
                    f_list = block.f
                    if len(f_list) == 1 and isinstance(f_list[0], tuple):
                        specs = [(self._BACKBONE_MID, parent_index, f_list[0][1])]
                    elif len(f_list) == 1 and isinstance(f_list[0], int) and f_list[0] != -1:
                        specs = [(self._NECK_MID, f_list[0], -1)]
                    else:
                        specs = [(self._PASSTHROUGH, parent_index, -1)]
            else:
                # Multiple parents (Concat or Detect head)
                specs = []
                f_list = block.f
                for input_idx, p_idx in zip(f_list, parent_index):
                    if isinstance(input_idx, tuple):
                        specs.append((self._BACKBONE_MID, p_idx, input_idx[1]))
                    elif isinstance(input_idx, int) and input_idx == -1:
                        if p_idx in self.branching_ids:
                            specs.append((self._BRANCH, p_idx, -1))
                        else:
                            specs.append((self._PASSTHROUGH, p_idx, -1))
                    elif isinstance(input_idx, int) and input_idx != -1 and input_idx in self.neck_head_save:
                        if p_idx in self.branching_ids:
                            specs.append((self._BRANCH, p_idx, -1))
                        else:
                            specs.append((self._NECK_MID, p_idx, -1))
                    else:
                        specs.append((self._PASSTHROUGH, p_idx, -1))
            wiring.append((idx, specs))
        return wiring

    def forward(self, x: torch.Tensor) -> tuple:
        """Static forward pass with pre-computed wiring (no dicts, no dynamic routing).

        Args:
            x: Input image tensor of shape ``[B, 3, H, W]``.

        Returns:
            Tuple of per-task detection tensors in ``self.task_order``.
        """
        cache: dict = {}
        prev_out = None

        for block_idx, specs in self.wiring:
            block = self.blocks[block_idx]

            if len(specs) == 1:
                wire_type, src_idx, sub_idx = specs[0]
                if wire_type == self._PASSTHROUGH and src_idx == -1:
                    inp = x
                elif wire_type == self._PASSTHROUGH:
                    inp = prev_out
                elif wire_type == self._BRANCH:
                    inp = cache[src_idx]
                elif wire_type == self._BACKBONE_MID:
                    inp = cache[src_idx][sub_idx]
                elif wire_type == self._NECK_MID:
                    inp = cache[src_idx]
                else:
                    inp = prev_out
            else:
                inp = []
                for wire_type, src_idx, sub_idx in specs:
                    if wire_type == self._PASSTHROUGH:
                        inp.append(prev_out)
                    elif wire_type == self._BRANCH:
                        inp.append(cache[src_idx])
                    elif wire_type == self._BACKBONE_MID:
                        inp.append(cache[src_idx][sub_idx])
                    elif wire_type == self._NECK_MID:
                        inp.append(cache[src_idx])

            prev_out = block(inp)

            ctrl = self.controllers[block_idx]
            if block_idx in self.branching_ids or block_idx in self.neck_head_save or block_idx == 0:
                cache[block_idx] = prev_out
            if ctrl.task_id is not None:
                cache[block_idx] = prev_out

        return tuple(cache[hi] for hi in self.head_block_indices)


def _freeze_anchors(wrapper, imgsz, device):
    """Run a warmup forward pass to populate anchors, then freeze them.

    The warmup triggers ``Detect.forward`` which sets ``head.shape`` to the
    correct feature map shape and populates ``head.anchors``. After that we
    set ``head.dynamic = False`` so the ONNX trace uses pre-computed anchors
    as constants instead of re-running ``make_anchors``.
    """
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        wrapper(dummy)

    # head.shape is already set correctly by Detect.forward during warmup.
    # Only set dynamic=False to prevent anchor recomputation during tracing.
    for head_idx in wrapper.head_block_indices:
        head = wrapper.blocks[head_idx]
        if hasattr(head, "anchors") and head.anchors.numel() > 0:
            head.dynamic = False


def export_onnx(
    weights: str,
    output: str = "",
    imgsz: int = 640,
    dynamic: bool = False,
    fp16: bool = False,
    opset: int = 13,
    device: str = "cpu",
) -> str:
    """Export a CerberusDet checkpoint to ONNX.

    Args:
        weights: Path to the ``.pt`` checkpoint.
        output: Destination path for the ``.onnx`` file.
            Defaults to ``<weights_dir>/<weights_stem>.onnx``.
        imgsz: Input image size (square).
        dynamic: Enable dynamic batch dimension.
        fp16: Export model weights in float16.
        opset: ONNX opset version.
        device: Torch device string for export (``"cpu"`` recommended).

    Returns:
        Path to the exported ONNX file.
    """
    dev = torch.device(device)

    LOGGER.info("Loading model from %s ...", weights)
    model = attempt_load(weights, map_location=dev)
    model.eval()

    # Ensure rep_tensors is initialized for clean verification
    if not hasattr(model, "rep_tensors") or model.rep_tensors is None:
        model.rep_tensors = {}

    task_names = list(model.heads.keys())
    LOGGER.info("Tasks (%d): %s", len(task_names), task_names)
    for tid in task_names:
        head = model.blocks[model.heads[tid]]
        LOGGER.info("  %s: nc=%d, nl=%d", tid, head.nc, head.nl)

    # Build wrapper
    LOGGER.info("Creating ONNX wrapper ...")
    wrapper = CerberusONNXWrapper(model)
    wrapper.to(dev)
    wrapper.eval()

    # Warmup + freeze anchors
    LOGGER.info("Warming up (imgsz=%d) ...", imgsz)
    _freeze_anchors(wrapper, imgsz, dev)

    # Verify wrapper matches original
    LOGGER.info("Verifying wrapper output ...")
    dummy = torch.randn(1, 3, imgsz, imgsz, device=dev)
    with torch.no_grad():
        wrapper_out = wrapper(dummy)
        original_out = model(dummy)

    for i, tid in enumerate(wrapper.task_order):
        orig_y = original_out[tid][0] if isinstance(original_out[tid], tuple) else original_out[tid]
        wrap_y = wrapper_out[i]
        max_diff = (orig_y - wrap_y).abs().max().item()
        LOGGER.info("  %s: shape=%s, max_diff=%.6f", tid, list(wrap_y.shape), max_diff)
        if max_diff >= 1e-4:
            raise RuntimeError(f"Output mismatch for {tid}: max_diff={max_diff}")

    LOGGER.info("Wrapper verification passed!")

    # FP16
    if fp16:
        wrapper = wrapper.half()
        dummy = dummy.half()
        LOGGER.info("Converted to FP16")

    # Resolve output path
    if output:
        output_path = Path(output)
    else:
        weights_path = Path(weights)
        output_path = weights_path.parent / f"{weights_path.stem}.onnx"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Dynamic axes
    dynamic_axes = None
    if dynamic:
        dynamic_axes = {"images": {0: "batch"}}
        for tid in wrapper.task_order:
            dynamic_axes[tid] = {0: "batch"}

    # Export
    LOGGER.info("Exporting to %s ...", output_path)
    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        input_names=["images"],
        output_names=list(wrapper.task_order),
        opset_version=opset,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )

    # Validate
    try:
        import onnx
    except ImportError:
        LOGGER.warning("onnx package not installed — skipping validation")
        onnx = None  # type: ignore[assignment]

    if onnx is not None:
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        LOGGER.info("ONNX model validation passed!")

    # Summary
    file_mb = output_path.stat().st_size / (1024 * 1024)
    LOGGER.info("Export complete!")
    LOGGER.info("  Output : %s", output_path)
    LOGGER.info("  Size   : %.1f MB", file_mb)
    LOGGER.info("  Input  : images [1, 3, %d, %d]", imgsz, imgsz)
    for i, tid in enumerate(wrapper.task_order):
        LOGGER.info("  Output : %s %s", tid, list(wrapper_out[i].shape))
    LOGGER.info("  Opset  : %d", opset)
    LOGGER.info("  Dynamic: %s", dynamic)
    LOGGER.info("  FP16   : %s", fp16)

    return str(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Export a CerberusDet multi-task model to ONNX",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--weights", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--output", default="", help="Destination .onnx path (default: alongside weights)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch dimension")
    parser.add_argument("--fp16", action="store_true", help="Export in FP16")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version")
    parser.add_argument("--device", default="cpu", help="Export device")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    export_onnx(
        weights=args.weights,
        output=args.output,
        imgsz=args.imgsz,
        dynamic=args.dynamic,
        fp16=args.fp16,
        opset=args.opset,
        device=args.device,
    )


if __name__ == "__main__":
    main()
