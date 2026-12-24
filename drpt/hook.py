"""
Hook manager with monkey-patching and custom autograd Functions.

The hook supports three curation methods via the selection module:
- LayerWiseSubset: Per-layer curation, single-pass (LayerWiseSubsetLinearBackward)
- GlobalSubset: Global curation, two-pass (GlobalSubsetLinearBackward)
- GroupWiseSubset: Per-group curation (any partition of the hooked layers, e.g.
  per transformer block), single-pass (GlobalSubsetLinearBackward + GroupWiseSubsetState)

Compression is configured independently for two purposes:
- Score compression: compresses gradients for influence score computation
- Update compression: compresses gradients for MeSO optimizer updates

See CompressionMode for the full mode matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from typing import Any, Dict, List, Optional, Tuple
    import torch
    from torch import Tensor
    from .compressor import Compressor

import torch.nn as nn
import functools
import logging

# Compression mode configuration
from .compression_mode import CompressionMode

# Validation gradient cache
from .validation_cache import ValidationCache

# Loss-reduction convention (what counts as one item in the batch loss)
from .losses import item_counts_from_labels, validate_loss_reduction

# Curation module
from .selection.state import SelectionState, LayerWiseSubsetState, GlobalSubsetState, GroupWiseSubsetState
from .selection.backward import (
    CompressedLinearBackward,
    LayerWiseSubsetLinearBackward,
    GlobalSubsetLinearBackward,
    TrainOnlyRMSNormBackward,
    GlobalSubsetEmbeddingBackward,
    LayerWiseSubsetEmbeddingBackward,
)

logger = logging.getLogger(__name__)


class GradientHook:
    """
    Hook manager for custom gradient computation.

    This class manages:
    1. Monkey-patching Linear layers for custom backward passes
    2. Compression configuration (via CompressionMode)
    3. Curation state management (LayerWiseSubset/GlobalSubset)
    4. Validation gradient caching (for separate-batch strategies)
    5. Item count tracking for gradient scaling. An "item" is whatever the
       batch loss averages over (see ``loss_reduction`` and ``drpt.losses``):
       one sample under ``"sample_mean"``, one supervised token under
       ``"token_mean"``. The score correction and the curated-update
       scale are exact for either convention as long as the loss the trainer
       backpropagates matches ``loss_reduction``.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_names: List[str],
        device: str = 'cpu',
        layer_groups: Optional[List[Any]] = None,
        loss_reduction: str = "sample_mean",
    ) -> None:
        """
        Initialize the hook manager.

        Args:
            model: The model to hook
            layer_names: Names of layers to hook (only Linear layers supported)
            device: Device for synchronization
            layer_groups: Optional group key per hooked layer (same order as
                layer_names) for GroupWiseSubset curation. See
                drpt.selection.grouping.build_layer_groups. Can also be set
                later via set_layer_groups().
            loss_reduction: Convention of the batch loss the trainer backpropagates
                through the hooked model (``drpt.losses.LOSS_REDUCTIONS``):
                ``"sample_mean"`` (default) — mean over examples of per-example
                token-mean losses; every example is one item, per-sample gradients
                are gradients of per-example losses and curated updates are plain
                means over the selected samples, as in the paper.
                ``"token_mean"`` — Hugging Face's token mean over the batch; an
                item is a supervised token.
        """
        self.model: nn.Module = model
        self.layer_names: List[str] = layer_names
        self.device: str = device
        self.loss_reduction: str = validate_loss_reduction(loss_reduction)

        # Group key per hooked layer (GroupWiseSubset only)
        self.layer_groups: Optional[List[Any]] = None
        if layer_groups is not None:
            self.set_layer_groups(layer_groups)

        # Create mapping from layer name to index
        self.layer_name_to_idx: Dict[str, int] = {name: idx for idx, name in enumerate(layer_names)}

        # Create mapping from layer name to module
        self.layer_name_to_module: Dict[str, nn.Module] = {}

        # Centralized storage arrays
        self.forward_hooks: List[Optional[Any]] = [None] * len(layer_names)

        # Separate compressor lists for score computation and optimizer updates.
        # When both use the same config, they share the same Compressor objects.
        self.score_compressors: List[Optional[Compressor]] = [None] * len(layer_names)
        self.update_compressors: List[Optional[Compressor]] = [None] * len(layer_names)

        # Track hook registration status
        self.hooks_registered: bool = False
        self.hooks_enabled: bool = True

        # Curation state (set by trainer before forward/backward)
        self.selection_state: Optional[SelectionState] = None

        # Validation gradient cache (consolidated from three separate buffers)
        self._val_cache: ValidationCache = ValidationCache(len(layer_names))

        # Item count tracking for gradient scaling (samples or tokens, see
        # loss_reduction). Attribute names say "tokens" but hold item counts.
        # Kept as Tensors to avoid D2H memory copies during backward
        self.total_tokens: Optional[Tensor] = None
        self.tokens_per_sample: Optional[Tensor] = None

        # Retained layer data for one-pass subset descent (Algorithm 4.2)
        # During backward, GlobalSubsetLinearBackward stores (grad_output, input) per layer
        # so we can assemble gradients post-hoc after global selection
        self._retained_data: Dict[int, Tuple[Tensor, Tensor]] = {}

        # Track which layer indices are Embedding (vs Linear)
        self._embedding_layer_indices: set = set()

        # Non-linear layer wrapping for merged-batch one-pass mode.
        # When active, RMSNorm layers compute grad_weight from train slice only,
        # preventing validation gradient leakage.
        self._nonlinear_wrapped: bool = False
        self._nonlinear_modules: Dict[str, nn.Module] = {}

        # Register hooks
        self._register_hooks()

        logger.info(
            f"Initialized GradientHook with {len(layer_names)} layers "
            f"(loss_reduction={self.loss_reduction})"
        )

    # =========================================================================
    # Compression Mode Configuration
    # =========================================================================

    @property
    def compression_mode(self) -> CompressionMode:
        """Derive compression mode from which compressor lists are populated."""
        has_score = any(c is not None for c in self.score_compressors)
        has_update = any(c is not None for c in self.update_compressors)
        if has_score and has_update:
            return CompressionMode.FULL
        elif has_score:
            return CompressionMode.SCORE_ONLY
        elif has_update:
            return CompressionMode.UPDATE_ONLY
        else:
            return CompressionMode.NONE

    # =========================================================================
    # Hook Registration
    # =========================================================================

    def _register_hooks(self):
        """Monkey-patch Linear and Embedding layers to use custom Functions."""
        if self.hooks_registered:
            logger.warning("Hooks already registered, skipping")
            return

        n_linear = 0
        n_embedding = 0

        for name, module in self.model.named_modules():
            if name in self.layer_names:
                idx = self.layer_name_to_idx[name]

                # Cache the module
                self.layer_name_to_module[name] = module

                # Save original forward method
                module._original_forward = module.forward

                if isinstance(module, nn.Linear):
                    module.forward = functools.partial(
                        self._custom_linear_forward, module, idx
                    )
                    n_linear += 1
                elif isinstance(module, nn.Embedding):
                    self._embedding_layer_indices.add(idx)
                    module.forward = functools.partial(
                        self._custom_embedding_forward, module, idx
                    )
                    n_embedding += 1
                else:
                    logger.warning(f"Layer {name} is neither nn.Linear nor nn.Embedding, skipping")
                    continue

        self.hooks_registered = True
        logger.info(f"Successfully wrapped {len(self.layer_names)} layers ({n_linear} Linear, {n_embedding} Embedding)")

    def _custom_linear_forward(self, module: nn.Linear, idx: int, input: Tensor) -> Tensor:
        """
        Replacement forward method that uses our custom autograd Function.

        Routing logic:
        1. If hooks disabled -> call original forward method
        2. If GlobalSubset state -> GlobalSubsetLinearBackward (score accumulation)
        3. If LayerWiseSubset state -> LayerWiseSubsetLinearBackward (per-layer curation)
        4. If capture_val_mode -> LayerWiseSubsetLinearBackward (val gradient capture)
        5. If compressor present -> CompressedLinearBackward (compression only)
        6. Otherwise -> call original forward method
        """
        if not self.hooks_enabled:
            # Use original forward method to preserve any layer-specific behavior
            # This is important for LoRA layers where we hook lora_A/lora_B Linear modules
            return module._original_forward(input)

        # Route based on selection state type
        state = self.selection_state

        if isinstance(state, GlobalSubsetState):
            return GlobalSubsetLinearBackward.apply(
                input, module.weight, module.bias, self, idx
            )
        elif isinstance(state, LayerWiseSubsetState):
            return LayerWiseSubsetLinearBackward.apply(
                input, module.weight, module.bias, self, idx
            )
        elif self.capture_val_mode:
            # Val capture mode: use LayerWiseSubsetLinearBackward
            return LayerWiseSubsetLinearBackward.apply(
                input, module.weight, module.bias, self, idx
            )
        elif self.update_compressors[idx] is not None:
            # Update compression only, no data curation (MeSO without curation)
            return CompressedLinearBackward.apply(
                input, module.weight, module.bias, self, idx
            )
        else:
            # No curation and no compression: use original forward
            return module._original_forward(input)

    def _custom_embedding_forward(self, module: nn.Embedding, idx: int, input_ids: Tensor) -> Tensor:
        """
        Replacement forward method for Embedding layers.

        Routing logic:
        1. If hooks disabled -> call original forward
        2. If GlobalSubset state -> GlobalSubsetEmbeddingBackward (score accumulation)
        3. If LayerWiseSubset state -> LayerWiseSubsetEmbeddingBackward (per-layer curation)
        4. If capture_val_mode -> LayerWiseSubsetEmbeddingBackward (val gradient capture)
        5. Otherwise -> call original forward
        """
        if not self.hooks_enabled:
            return module._original_forward(input_ids)

        padding_idx = module.padding_idx if module.padding_idx is not None else -1
        state = self.selection_state

        if isinstance(state, GlobalSubsetState):
            return GlobalSubsetEmbeddingBackward.apply(
                input_ids, module.weight, self, idx, padding_idx
            )
        elif isinstance(state, LayerWiseSubsetState):
            return LayerWiseSubsetEmbeddingBackward.apply(
                input_ids, module.weight, self, idx, padding_idx
            )
        elif self.capture_val_mode:
            return LayerWiseSubsetEmbeddingBackward.apply(
                input_ids, module.weight, self, idx, padding_idx
            )
        else:
            return module._original_forward(input_ids)

    def set_score_compressors(self, compressors: List[Optional[Compressor]]) -> None:
        """Set compressors for influence score computation."""
        self.score_compressors = compressors

    def set_update_compressors(self, compressors: List[Optional[Compressor]]) -> None:
        """Set compressors for MeSO optimizer updates."""
        self.update_compressors = compressors

    def set_compressors(self, compressors: List[Optional[Compressor]]) -> None:
        """Set same compressors for both scoring and updates (shared objects)."""
        self.score_compressors = compressors
        self.update_compressors = compressors

    def set_layer_groups(self, layer_groups: List[Any]) -> None:
        """Set the group key of every hooked layer (for GroupWiseSubset curation)."""
        if len(layer_groups) != len(self.layer_names):
            raise ValueError(
                f"layer_groups has {len(layer_groups)} entries but the hook has "
                f"{len(self.layer_names)} layers"
            )
        self.layer_groups = list(layer_groups)

    def enable_hooks(self) -> None:
        """Enable hooks to compute custom gradients."""
        self.hooks_enabled = True

    def disable_hooks(self) -> None:
        """Disable hooks to allow standard gradient computation."""
        self.hooks_enabled = False

    # =========================================================================
    # Curation State Management
    # =========================================================================

    def setup_selection(
        self,
        train_batch_size: int,
        selection_method: str,
        frac: float,
        lr: float,
        compute_scores_only: bool = False,
        use_second_order: bool = False,
        selection_mode: str = "topk",
        scoring_method: str = "pip",
        one_pass: bool = False,
        direct_batch_size: int = 0,
        random_generator: Optional[torch.Generator] = None,
        score_normalization: str = "none",
    ) -> None:
        """
        Set up curation state for Dr. Post-Training.

        Args:
            train_batch_size: Number of training samples
            selection_method: Curation method ("LayerWiseSubset", "GlobalSubset",
                              "GroupWiseSubset", or "Regular")
            frac: Curation fraction (topk) or filter fraction (filtering)
            lr: Learning rate for score scaling
            compute_scores_only: If True, only compute scores (GlobalSubset pass 1)
            use_second_order: If True, use greedy curation with similarity matrix
            selection_mode: "topk" (select top frac), "filtering" (drop bottom frac of negative), "random" (Random Subset
                            control) or "projection" (exact Eq. 2 projection by enumerating the k-subsets)
            scoring_method: "pip" (per-token inner product, default), "gip" (ghost inner
                           product), "direct" (explicit per-sample gradient materialization), or
                           "compress"
            direct_batch_size: Chunk size for batched direct scoring. 0 = all at once.
                              Set to 1 for minimal memory at long sequences.

        GroupWiseSubset requires layer_groups to have been set (see set_layer_groups).
        """
        if selection_method == "Regular":
            self.selection_state = None
            logger.debug("Set up baseline mode (no curation)")
            return

        # Validate scoring_method vs compressor state
        has_score_comp = any(c is not None for c in self.score_compressors)
        if scoring_method == "compress" and not has_score_comp:
            raise ValueError(
                "scoring_method='compress' requires score compressors to be configured. "
                "Set score_compression in your config or call set_score_compressors()."
            )
        if has_score_comp and scoring_method != "compress":
            logger.warning(
                f"Score compressors are configured but scoring_method='{scoring_method}'. "
                f"Compressors will be ignored for scoring. "
                f"Set scoring_method='compress' to use compressed scoring."
            )

        dtype = next(self.model.parameters()).dtype
        num_layers = len(self.layer_names)

        if selection_method == "GlobalSubset":
            self.selection_state = GlobalSubsetState(
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                scoring_method=scoring_method,
                one_pass=one_pass,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        elif selection_method == "LayerWiseSubset":
            self.selection_state = LayerWiseSubsetState(
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                scoring_method=scoring_method,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        elif selection_method == "GroupWiseSubset":
            self.selection_state = GroupWiseSubsetState(
                layer_groups=self._require_layer_groups(),
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                scoring_method=scoring_method,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        else:
            raise ValueError(
                f"Unknown selection_method: {selection_method}. "
                f"Use 'LayerWiseSubset', 'GlobalSubset', 'GroupWiseSubset', or 'Regular'."
            )

        logger.debug(
            f"Set up {selection_method} state: {train_batch_size} train, "
            f"scores_only={compute_scores_only}, use_second_order={use_second_order}, "
            f"selection_mode={selection_mode}, frac={frac}"
        )

    def clear_selection(self) -> None:
        """Clear curation state after forward/backward."""
        self.selection_state = None

    def _require_layer_groups(self) -> List[Any]:
        if self.layer_groups is None:
            raise RuntimeError(
                "GroupWiseSubset requires layer groups. Call set_layer_groups() with "
                "drpt.selection.grouping.build_layer_groups(layer_names, granularity) first."
            )
        return self.layer_groups

    # =========================================================================
    # Item Count Tracking
    # =========================================================================

    def set_token_counts(
        self,
        labels: Tensor,
        train_batch_size: Optional[int] = None,
    ) -> None:
        """
        Set per-sample item counts for gradient scaling and score correction.

        The counts follow ``self.loss_reduction`` (see ``drpt.losses.item_counts_from_labels``):
        under ``"sample_mean"`` every row with at least one supervised position is one
        item (a vector of ones), under ``"token_mean"`` a row counts its supervised tokens.
        Despite the name, ``tokens_per_sample`` / ``total_tokens``
        hold item counts.

        Args:
            labels: Label tensor [batch_size, seq_length] with -100 for ignored positions.
            train_batch_size: If provided, the first train_batch_size rows are the training
                samples and the rest are validation samples (merged-batch mode).
        """
        tokens_per_sample = item_counts_from_labels(labels, self.loss_reduction)

        # Keep as Tensor to avoid D2H memory copy
        self.total_tokens = tokens_per_sample.sum()
        self.tokens_per_sample = tokens_per_sample

        if train_batch_size is not None and self.selection_state is not None:
            train_tokens = tokens_per_sample[:train_batch_size]
            total_train_tokens = train_tokens.sum()
            # Under "sample_mean" every supervised row is one item; when all rows are
            # supervised the per-layer assembly scale is a constant per selection size.
            # One device->host read per step replaces an index/sum/divide chain per layer.
            uniform = (self.loss_reduction == "sample_mean"
                       and bool((train_tokens == 1).all().item()))
            self.selection_state.set_token_counts(
                train_tokens, total_train_tokens, self.total_tokens, uniform_items=uniform
            )

        logger.debug(f"Set item counts ({self.loss_reduction}): total={self.total_tokens}")

    def clear_token_counts(self) -> None:
        """Clear item counts after forward/backward."""
        self.total_tokens = None
        self.tokens_per_sample = None

    # =========================================================================
    # Validation Gradient Management
    # =========================================================================

    @property
    def val_cache(self) -> ValidationCache:
        """Get the validation gradient cache."""
        return self._val_cache

    @property
    def capture_val_mode(self) -> bool:
        """Check if in validation gradient capture mode."""
        return self._val_cache.capturing

    @property
    def use_factorized_val(self) -> bool:
        """Check if using factorized validation gradient storage."""
        return self._val_cache.is_factorized

    @property
    def val_total_tokens(self) -> Optional[int]:
        """Get total tokens in validation batch."""
        return self._val_cache.total_tokens

    def start_val_capture(self, scoring_method: str = "pip") -> None:
        """
        Start capturing validation gradients.

        The storage mode is derived from the scoring method:
        - compress      → compressed storage [k] per layer
        - gip    → factorized storage (val_go, val_inp) per layer
                          (needed for pairwise dot products across val samples)
        - pip/direct → full storage G_val [O, I] per layer
                          (only the summed gradient is needed)

        Args:
            scoring_method: Scoring method for upcoming training.
        """
        if scoring_method == "compress" and self.compression_mode.uses_compressed_scoring:
            mode = "compressed"
        elif scoring_method == "gip":
            mode = "factorized"
        else:
            # pip, direct: only need the summed val gradient
            mode = "full"

        self._val_cache.start_capture(mode=mode)
        logger.debug(f"Started validation gradient capture mode (mode={mode}, scoring={scoring_method})")

    def end_val_capture(self, val_total_tokens: Optional[int] = None) -> None:
        """
        End validation gradient capture mode.

        Args:
            val_total_tokens: Total valid tokens in validation batch.
        """
        if val_total_tokens is None:
            val_total_tokens = self.total_tokens

        self._val_cache.end_capture(total_tokens=val_total_tokens)

        num_captured = self._val_cache.get_num_captured()
        logger.debug(
            f"Ended validation gradient capture, captured {num_captured} layers, "
            f"val_tokens={self._val_cache.total_tokens}"
        )

    def clear_val_buffer(self) -> None:
        """Clear all validation gradient buffers."""
        self._val_cache.clear()

    def setup_selection_with_stored_val(
        self,
        train_batch_size: int,
        selection_method: str,
        frac: float,
        lr: float,
        compute_scores_only: bool = False,
        use_second_order: bool = False,
        selection_mode: str = "topk",
        record_selections: bool = False,
        scoring_method: str = "pip",
        one_pass: bool = False,
        direct_batch_size: int = 0,
        random_generator: Optional[torch.Generator] = None,
        score_normalization: str = "none",
    ) -> None:
        """
        Set up curation state using pre-captured validation gradients.

        Args:
            train_batch_size: Number of training samples
            selection_method: Curation method ("LayerWiseSubset", "GlobalSubset" or "GroupWiseSubset")
            frac: Curation/filter fraction
            lr: Learning rate for score scaling
            compute_scores_only: If True, only compute scores (GlobalSubset pass 1)
            use_second_order: If True, use greedy curation
            selection_mode: "topk", "filtering", "random" or "projection" (see create_merged_batch_strategy)
            record_selections: If True, record selected indices/scores for case study
            scoring_method: Scoring method ("pip", "gip", "direct", "compress")
            one_pass: If True, enable one-pass subset mode (retain layer data for post-hoc assembly)
            direct_batch_size: Chunk size for batched direct scoring. 0 = all at once.
            random_generator: CPU torch.Generator for selection_mode="random" (None = default RNG)
            score_normalization: per-layer score rescaling before the global sum ("none", "layer_meanabs", "layer_std")
        """
        num_captured = self._val_cache.get_num_captured()
        if num_captured == 0:
            raise RuntimeError(
                "No validation gradients captured. Call start_val_capture(), "
                "run forward/backward on validation data, then end_val_capture() first."
            )

        # Validate scoring_method vs compressor state
        has_score_comp = any(c is not None for c in self.score_compressors)
        if scoring_method == "compress" and not has_score_comp:
            raise ValueError(
                "scoring_method='compress' requires score compressors to be configured."
            )
        if has_score_comp and scoring_method != "compress":
            logger.warning(
                f"Score compressors are configured but scoring_method='{scoring_method}'. "
                f"Compressors will be ignored for scoring."
            )

        dtype = next(self.model.parameters()).dtype
        num_layers = len(self.layer_names)

        if selection_method == "GlobalSubset":
            self.selection_state = GlobalSubsetState(
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                record_selections=record_selections,
                scoring_method=scoring_method,
                one_pass=one_pass,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        elif selection_method == "LayerWiseSubset":
            self.selection_state = LayerWiseSubsetState(
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                record_selections=record_selections,
                scoring_method=scoring_method,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        elif selection_method == "GroupWiseSubset":
            self.selection_state = GroupWiseSubsetState(
                layer_groups=self._require_layer_groups(),
                train_batch_size=train_batch_size,
                num_layers=num_layers,
                frac=frac,
                lr=lr,
                device=self.device,
                dtype=dtype,
                use_second_order=use_second_order,
                selection_mode=selection_mode,
                record_selections=record_selections,
                scoring_method=scoring_method,
                direct_batch_size=direct_batch_size,
                random_generator=random_generator,
                score_normalization=score_normalization,
            )
        else:
            raise ValueError(
                f"Unknown selection_method: {selection_method}. "
                f"Use 'LayerWiseSubset', 'GlobalSubset' or 'GroupWiseSubset'."
            )

        # Mark that we're using stored validation gradients
        self.selection_state._use_stored_val = True

        logger.debug(
            f"Set up curation with stored val gradients: {train_batch_size} train samples, "
            f"{num_captured} layers with val gradients, selection_mode={selection_mode}, frac={frac}"
        )

    # =========================================================================
    # Compressed Gradient Storage (for MeSO optimizer)
    # =========================================================================

    def _get_layer_name_from_idx(self, layer_idx: int) -> str:
        """Get layer name from layer index."""
        return self.layer_names[layer_idx]

    def _get_module_from_idx(self, layer_idx: int) -> nn.Module:
        """Get module from layer index."""
        layer_name = self._get_layer_name_from_idx(layer_idx)
        return self.layer_name_to_module[layer_name]

    def _store_compressed_grad(self, layer_idx: int, compressed_grad: Tensor) -> None:
        """Store compressed gradient on the weight parameter."""
        module = self._get_module_from_idx(layer_idx)
        module.weight._compressed_grad = compressed_grad

    def _get_compressed_grad(self, layer_idx: int) -> Optional[Tensor]:
        """Get compressed gradient from the weight parameter."""
        module = self._get_module_from_idx(layer_idx)
        return getattr(module.weight, '_compressed_grad', None)

    def _clear_compressed_grad(self, layer_idx: int) -> None:
        """Clear compressed gradient from the weight parameter."""
        module = self._get_module_from_idx(layer_idx)
        if hasattr(module.weight, '_compressed_grad'):
            module.weight._compressed_grad = None

    def clear_all_compressed_grads(self) -> None:
        """Clear all compressed gradients from all layer weight parameters."""
        for layer_idx in range(len(self.layer_names)):
            self._clear_compressed_grad(layer_idx)

    def get_compressed_grads(self) -> List[Optional[Tensor]]:
        """Get all captured compressed gradients."""
        return [self._get_compressed_grad(idx) for idx in range(len(self.layer_names))]

    # =========================================================================
    # Retained Layer Data (One-Pass GlobalSubset Descent)
    # =========================================================================

    def retain_layer_data(self, layer_idx: int, grad_output: Tensor, input: Tensor) -> None:
        """Store grad_output and input for post-hoc gradient assembly (one-pass subset)."""
        self._retained_data[layer_idx] = (grad_output.detach(), input.detach())

    def clear_retained_data(self) -> None:
        """Release all retained layer data."""
        self._retained_data.clear()

    def has_retained_data(self) -> bool:
        """Check if any retained data is stored."""
        return len(self._retained_data) > 0

    def assemble_gradients_from_retained(
        self,
        selected_indices: Tensor,
        scale_factor: Tensor,
        layer_indices: Optional[List[int]] = None,
    ) -> None:
        """
        Assemble weight gradients for selected samples using retained layer data.

        This is the post-hoc gradient assembly step in one-pass subset descent
        (Algorithm 4.2). For each layer, computes:
            g_l = scale_factor * Σ_{i∈S} grad_output_i ⊗ input_i
        and assigns to param.grad (adding if .grad already exists, e.g. for
        tied embedding / lm_head weights).

        grad_output carries the batch loss's 1/batch_total_items, so with
        scale_factor = batch_total_items / selected_items the result is the
        gradient of the loss restricted to the selected samples — under
        "sample_mean" the plain mean (1/k) Σ_{i∈S} grad lbar_i.

        For MeSO (update compression), compresses selected gradients instead.

        Retained data is released as each layer is assembled.

        Args:
            selected_indices: Selected sample indices [K]
            scale_factor: Scaling factor (batch_total_items / selected_items)
            layer_indices: Restrict assembly to these hooked layer indices
                (GroupWiseSubset: the layers of one group). None = all layers.
        """
        from .selection.utils import (
            compute_selected_gradients,
            compute_embedding_selected_gradients,
            augment_input_for_bias,
        )

        if layer_indices is None:
            layer_indices = range(len(self.layer_names))

        for layer_idx in layer_indices:
            retained = self._retained_data.pop(layer_idx, None)
            if retained is None:
                continue
            grad_output, input_tensor = retained
            module = self._get_module_from_idx(layer_idx)

            is_embedding = layer_idx in self._embedding_layer_indices

            if is_embedding:
                # Embedding layer: scatter selected gradients
                padding_idx = module.padding_idx if module.padding_idx is not None else -1
                V, D = module.weight.shape
                grad_weight = compute_embedding_selected_gradients(
                    grad_output, input_tensor, selected_indices, scale_factor,
                    V, D, padding_idx,
                )
                grad_weight = grad_weight.to(module.weight.dtype)
                if module.weight.grad is None:
                    module.weight.grad = grad_weight
                else:
                    module.weight.grad.add_(grad_weight)
            else:
                # Linear layer
                has_bias = module.bias is not None
                update_compressor = self.update_compressors[layer_idx]
                if update_compressor is not None:
                    # MeSO mode: compress selected gradients and store for optimizer
                    sel_go = grad_output[selected_indices]
                    sel_inp = augment_input_for_bias(input_tensor[selected_indices], has_bias)
                    compressed = update_compressor.forward((sel_go, sel_inp))
                    reduced = compressed.mean(dim=0, keepdim=True) * scale_factor
                    self._store_compressed_grad(layer_idx, reduced)
                else:
                    # Standard mode: compute full weight gradient
                    grad_weight, grad_bias = compute_selected_gradients(
                        grad_output, input_tensor,
                        selected_indices, has_bias, scale_factor
                    )
                    if grad_weight is not None:
                        grad_weight = grad_weight.to(module.weight.dtype)
                        if module.weight.grad is None:
                            module.weight.grad = grad_weight
                        else:
                            module.weight.grad.add_(grad_weight)
                    if grad_bias is not None and module.bias is not None:
                        grad_bias = grad_bias.to(module.bias.dtype)
                        if module.bias.grad is None:
                            module.bias.grad = grad_bias
                        else:
                            module.bias.grad.add_(grad_bias)

    # =========================================================================
    # Compressor Management
    # =========================================================================

    def refresh_compressors(self, step: int) -> Tuple[int, List[Optional[Any]]]:
        """
        Refresh all compressors if needed.

        Refreshes update_compressors (used by MeSO optimizer for state transformation).
        Score compressors that share the same objects are refreshed implicitly.
        Score-only compressors (not shared with update) are refreshed separately.

        Args:
            step: Current training step

        Returns:
            Tuple of (num_refreshed, old_update_compressors) for optimizer state transform
        """
        num_refreshed = 0
        old_update_compressors = []

        # Refresh update compressors (MeSO optimizer needs old state for transform)
        for idx, compressor in enumerate(self.update_compressors):
            if compressor is not None:
                old_container = compressor.refresh(step)
                old_update_compressors.append(old_container)
                if old_container is not None:
                    num_refreshed += 1
            else:
                old_update_compressors.append(None)

        # Refresh score-only compressors (those not shared with update)
        for idx, compressor in enumerate(self.score_compressors):
            if compressor is not None and compressor is not self.update_compressors[idx]:
                compressor.refresh(step)

        return num_refreshed, old_update_compressors

    def remove_hooks(self) -> None:
        """Restore original forward methods for all wrapped layers."""
        for name, module in self.layer_name_to_module.items():
            if hasattr(module, '_original_forward'):
                module.forward = module._original_forward
                delattr(module, '_original_forward')

        self.forward_hooks = [None] * len(self.layer_names)
        self.hooks_registered = False

        # Also unwrap non-linear layers if wrapped
        self.unwrap_nonlinear_layers()

        logger.info("Restored original forward methods for all layers")

    # =========================================================================
    # Non-linear layer wrapping (merged-batch one-pass)
    # =========================================================================

    @staticmethod
    def _is_rmsnorm(module: nn.Module) -> bool:
        """Check if module is an RMSNorm variant (HuggingFace or PyTorch)."""
        cls_name = type(module).__name__
        return 'RMSNorm' in cls_name and hasattr(module, 'weight')

    def wrap_nonlinear_layers(self) -> None:
        """
        Wrap trainable non-linear layers for train-only grad_weight.

        Supported layer types:
        - RMSNorm (LlamaRMSNorm, Qwen2RMSNorm, etc.) -> TrainOnlyRMSNormBackward

        Note: Embedding layers are NOT wrapped here — they are registered as
        hooked layers (like Linear) and participate in scoring/selection directly.

        Call once at setup (not per-step). The wrapped forward reads
        train_batch_size from self.selection_state during backward, so it
        adapts per-step automatically.

        Also checks for trainable parameters that are neither hooked
        nor wrapped, and warns about them.
        """
        if self._nonlinear_wrapped:
            return

        n_rmsnorm = 0

        for name, module in self.model.named_modules():
            # Skip hooked layers (Linear and Embedding)
            if name in self.layer_name_to_idx:
                continue

            if self._is_rmsnorm(module):
                if not module.weight.requires_grad:
                    continue
                self._nonlinear_modules[name] = module
                module._original_forward = module.forward

                eps = getattr(module, 'variance_epsilon', None) or getattr(module, 'eps', 1e-6)

                def make_rmsnorm_wrapped(mod, mod_eps):
                    def wrapped_forward(hidden_states):
                        return TrainOnlyRMSNormBackward.apply(
                            hidden_states, mod.weight, mod_eps, self
                        )
                    return wrapped_forward

                module.forward = make_rmsnorm_wrapped(module, eps)
                n_rmsnorm += 1

        self._nonlinear_wrapped = True
        if self._nonlinear_modules:
            logger.info(
                f"Wrapped {n_rmsnorm} RMSNorm layers for train-only grad_weight"
            )

        # Safety check: warn about trainable params not covered by any hook
        self.check_unhooked_trainable_params()

    def unwrap_nonlinear_layers(self) -> None:
        """Restore original forward methods for wrapped non-linear layers."""
        if not self._nonlinear_wrapped:
            return

        for name, module in self._nonlinear_modules.items():
            if hasattr(module, '_original_forward'):
                module.forward = module._original_forward
                delattr(module, '_original_forward')

        self._nonlinear_modules.clear()
        self._nonlinear_wrapped = False

    def check_unhooked_trainable_params(self) -> None:
        """
        Check that all trainable parameters belong to either a hooked Linear
        layer or a wrapped non-linear layer.

        Logs warnings for any trainable parameters that fall through the cracks.
        In one-pass mode, such parameters would get incorrect gradients:
        - Merged batch: grad from full merged batch (val + train) instead of train-only
        - Separate batch: full-batch train grad instead of curated subset grad
          (same approximation as non-linear layers, but worth flagging if unexpected)
        """
        hooked_names = set(self.layer_names)
        wrapped_names = set(self._nonlinear_modules.keys())

        uncovered = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue

            # Check if this param belongs to a hooked or wrapped module.
            # param name is like "model.layers.0.self_attn.q_proj.weight"
            # module name is like "model.layers.0.self_attn.q_proj"
            # Strip the param suffix (.weight, .bias) to get the module name.
            parts = name.rsplit('.', 1)
            if len(parts) < 2:
                continue
            module_name = parts[0]

            # Check all ancestor modules too (e.g. param "model.layers.0.input_layernorm.weight"
            # has module_name "model.layers.0.input_layernorm")
            covered = False
            candidate = module_name
            while candidate:
                if candidate in hooked_names or candidate in wrapped_names:
                    covered = True
                    break
                # Go up one level
                if '.' in candidate:
                    candidate = candidate.rsplit('.', 1)[0]
                else:
                    break

            if not covered:
                uncovered.append(name)

        if uncovered:
            logger.warning(
                f"Found {len(uncovered)} trainable parameter(s) not covered by "
                f"any hook or non-linear wrapper. In one-pass mode, these will "
                f"receive full-batch gradients (not curated):"
            )
            for name in uncovered[:10]:
                logger.warning(f"  - {name}")
            if len(uncovered) > 10:
                logger.warning(f"  ... and {len(uncovered) - 10} more")
