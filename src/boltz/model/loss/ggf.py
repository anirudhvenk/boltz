"""Harmonic score matching for protein Cα chains."""

import math
from collections.abc import Mapping
from numbers import Real

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class HarmonicGGFLoss(nn.Module):
    """Match the paired harmonic score at bandwidth h on centered coordinates."""

    num_residues = 20
    spring_strength = 3 / 3.8**2

    def __init__(
        self,
        h: float,
        sigma_min: float | None = None,
        sigma_max: float | None = None,
        conditioning_sigma: float | None = None,
        *,
        proposal: str = "ve",
        proposal_time_min: float | None = None,
        proposal_time_max: float | None = None,
        proposal_time_max_by_length: Mapping[int | str, float] | None = None,
    ) -> None:
        """Set the target bandwidth, proposal range, and fixed Boltz noise level."""
        super().__init__()
        if not math.isfinite(h) or h <= 0:
            msg = "h must be positive and finite."
            raise ValueError(msg)
        if proposal == "ve":
            lower, upper = sigma_min, sigma_max
            bounds = "sigma_min <= sigma_max"
        elif proposal == "harmonic":
            lower, upper = proposal_time_min, proposal_time_max
            bounds = "proposal_time_min <= proposal_time_max"
        else:
            msg = f"Unknown GGF proposal {proposal!r}. Expected 've' or 'harmonic'."
            raise ValueError(msg)
        if conditioning_sigma is None or not (0 < conditioning_sigma < math.inf):
            msg = "conditioning_sigma must be positive and finite."
            raise ValueError(msg)
        self.proposal = proposal
        self.conditioning_sigma = conditioning_sigma
        self.variable_length = proposal_time_max_by_length is not None

        if proposal_time_max_by_length is not None:
            if proposal != "harmonic" or proposal_time_max is not None:
                msg = "Length-specific bounds require a harmonic proposal without a scalar maximum."
                raise ValueError(msg)
            if lower is None or not 0 < lower < math.inf:
                msg = "proposal_time_min must be positive and finite."
                raise ValueError(msg)
            self.log_proposal_min = math.log(lower)
            self._init_variable_harmonics(h, lower, proposal_time_max_by_length)
            return

        if lower is None or upper is None or not (0 < lower <= upper < math.inf):
            msg = f"Expected 0 < {bounds} < infinity."
            raise ValueError(msg)
        self.log_proposal_min = math.log(lower)
        self.log_proposal_max = math.log(upper)

        # An open Cα chain with an RMS bond length of 3.8 Å.
        identity = torch.eye(self.num_residues, dtype=torch.float64)
        bonds = identity[1:] - identity[:-1]
        rates, modes = torch.linalg.eigh(self.spring_strength * (bonds.T @ bonds))
        # Omit the zero-eigenvalue mode for global translation.
        rates = rates[1:]
        decay = torch.exp(-0.5 * h * rates)
        variance = -torch.expm1(-h * rates) / rates
        precision = variance.reciprocal()
        score_norm = (precision.sum() / self.num_residues).sqrt()
        self.register_buffer("modes", modes[:, 1:].contiguous(), persistent=False)
        self.register_buffer("rates", rates[:, None], persistent=False)
        self.register_buffer("target_decay", decay[:, None], persistent=False)
        self.register_buffer("target_precision", precision[:, None], persistent=False)
        self.register_buffer("score_norm", score_norm, persistent=False)

    def _init_variable_harmonics(
        self, h: float, proposal_time_min: float, upper_by_length: Mapping[int | str, float],
    ) -> None:
        if not isinstance(upper_by_length, Mapping) or not upper_by_length:
            msg = "Provide a nonempty mapping of chain lengths to proposal time maxima."
            raise ValueError(msg)
        limits: dict[int, float] = {}
        for key, upper in upper_by_length.items():
            length = int(key) if isinstance(key, str) and key.isascii() and key.isdecimal() else key
            if type(length) is not int or length < 2 or length in limits:
                msg = f"Expected unique integer chain lengths of at least two, got {key!r}."
                raise ValueError(msg)
            if isinstance(upper, bool) or not isinstance(upper, Real) or not (
                proposal_time_min <= upper < math.inf
            ):
                msg = f"Invalid proposal time maximum at chain length {length}: {upper!r}."
                raise ValueError(msg)
            limits[length] = math.log(upper)
        self._h = h
        self._log_upper_by_length = limits
        self._harmonic_cache: dict[tuple[int, torch.device, torch.dtype], tuple[Tensor, ...]] = {}
        norms = torch.full((max(limits) + 1,), math.nan, dtype=torch.float64)
        for length in limits:
            modes = torch.arange(1, length, dtype=torch.float64)
            rates = self._open_chain_rates(length, modes)
            precision = rates / -torch.expm1(-h * rates)
            norms[length] = (precision.sum() / length).sqrt()
        self.register_buffer("score_norm_by_length", norms, persistent=False)

    def _open_chain_rates(self, length: int, mode_indices: Tensor) -> Tensor:
        return 4 * self.spring_strength * torch.sin((math.pi / (2 * length)) * mode_indices).square()

    def _harmonics(self, length: int, like: Tensor) -> tuple[Tensor, ...]:
        key = (length, like.device, like.dtype)
        if key in self._harmonic_cache:
            return self._harmonic_cache[key]

        # The positive eigenmodes of the open-chain Laplacian are the
        # nonconstant DCT basis vectors. Construct them once per length/device.
        indices = torch.arange(1, length, dtype=torch.float64, device=like.device)
        positions = torch.arange(length, dtype=torch.float64, device=like.device) + 0.5
        modes = math.sqrt(2 / length) * torch.cos((math.pi / length) * positions[:, None] * indices)
        rates = self._open_chain_rates(length, indices)[:, None]
        decay = torch.exp(-0.5 * self._h * rates)
        precision = rates / -torch.expm1(-self._h * rates)
        parameters = tuple(value.to(like) for value in (modes, rates, decay, precision))
        self._harmonic_cache[key] = parameters
        return parameters

    @staticmethod
    def _token_mask(coordinates: Tensor, mask: Tensor | None) -> Tensor:
        if coordinates.ndim != 3 or coordinates.shape[2] != 3:
            msg = "Expected Cα coordinates with shape (batch, tokens, 3)."
            raise ValueError(msg)
        if mask is None:
            return torch.ones_like(coordinates[..., 0], dtype=torch.bool)
        if mask.shape != coordinates.shape[:2]:
            msg = "Expected a token mask with shape (batch, tokens)."
            raise ValueError(msg)
        return mask.bool()

    @torch.no_grad()
    def noising_and_target(
        self, clean_ca: Tensor, token_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Draw proposal queries and return their paired fixed-h target scores."""
        if self.variable_length:
            mask = self._token_mask(clean_ca, token_mask)
            lengths = mask.sum(dim=1)
            if not (mask == (torch.arange(mask.shape[1], device=mask.device) < lengths[:, None])).all():
                msg = "Variable-length GGF requires contiguous tokens followed by right padding."
                raise ValueError(msg)

            query, target = torch.zeros_like(clean_ca), torch.zeros_like(clean_ca)
            for length in lengths.unique().tolist():
                if length not in self._log_upper_by_length:
                    msg = f"No GGF proposal time maximum configured for chain length {length}."
                    raise ValueError(msg)
                group = lengths == length
                query[group, :length], target[group, :length] = self._draw_query_and_target(
                    clean_ca[group, :length],
                    self._log_upper_by_length[length],
                    *self._harmonics(length, clean_ca),
                )
            return query, target

        if clean_ca.ndim != 3 or clean_ca.shape[1:] != (self.num_residues, 3):
            msg = f"Expected Cα coordinates with shape (batch, {self.num_residues}, 3)."
            raise ValueError(msg)

        return self._draw_query_and_target(
            clean_ca,
            self.log_proposal_max,
            self.modes.to(clean_ca),
            self.rates.to(clean_ca),
            self.target_decay.to(clean_ca),
            self.target_precision.to(clean_ca),
        )

    def _draw_query_and_target(
        self, clean_ca: Tensor, log_proposal_max: float, modes: Tensor,
        rates: Tensor, decay: Tensor, precision: Tensor,
    ) -> tuple[Tensor, Tensor]:
        clean_ca = clean_ca - clean_ca.mean(dim=1, keepdim=True)
        level = (
            clean_ca.new_empty((len(clean_ca), 1, 1))
            .uniform_(self.log_proposal_min, log_proposal_max)
            .exp()
        )
        clean_modes = modes.T @ clean_ca
        if self.proposal == "harmonic":
            exponent = -level * rates
            proposal_decay = torch.exp(0.5 * exponent)
            proposal_std = (-torch.expm1(exponent) / rates).sqrt()
            noise = torch.randn_like(clean_modes)
            query_modes = proposal_decay * clean_modes + proposal_std * noise
            noisy_ca = modes @ query_modes
        else:
            noise = torch.randn_like(clean_ca)
            noisy_ca = clean_ca + level * (noise - noise.mean(dim=1, keepdim=True))
            query_modes = modes.T @ noisy_ca

        target_score = modes @ ((decay * clean_modes - query_modes) * precision)
        return noisy_ca, target_score

    def forward(self, score: Tensor, target: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Return MSE in units of the harmonic score norm."""
        if self.variable_length:
            mask = self._token_mask(score, token_mask)
            lengths = mask.sum(dim=1)
            maximum = len(self.score_norm_by_length) - 1
            norms = self.score_norm_by_length[lengths.clamp(max=maximum)].to(score)
            if not ((lengths <= maximum) & norms.isfinite()).all():
                msg = "Every GGF chain length must have a configured proposal time maximum."
                raise ValueError(msg)
            # Equal weight per protein, regardless of its length or the padding.
            difference = (score - target).masked_fill(~mask[..., None], 0)
            per_chain = difference.square().sum(dim=(1, 2)) / (3 * lengths * norms.square())
            return per_chain.mean()

        score_norm = self.score_norm.to(score)
        return F.mse_loss(score / score_norm, target / score_norm)
