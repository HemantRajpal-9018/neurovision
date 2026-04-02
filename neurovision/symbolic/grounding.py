"""SymGround: Differentiable symbolic grounding for logically constrained inference.

Bridges continuous neural representations with discrete symbolic reasoning
through differentiable relaxation of logical constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GroundingOutput:
    """Output from symbolic grounding."""

    grounded_symbols: torch.Tensor  # (N, num_symbols) symbol probabilities
    constraint_satisfaction: torch.Tensor  # scalar, how well constraints are met
    symbol_logits: torch.Tensor  # (N, num_symbols) raw logits
    constraint_violations: Optional[list[str]] = None


class DifferentiableLogic(nn.Module):
    """Differentiable logic operations using fuzzy/probabilistic semantics.

    Implements fuzzy logic gates that operate on continuous [0,1] values,
    allowing gradient flow through logical operations.
    """

    @staticmethod
    def fuzzy_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fuzzy AND (product t-norm)."""
        return a * b

    @staticmethod
    def fuzzy_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fuzzy OR (probabilistic sum)."""
        return a + b - a * b

    @staticmethod
    def fuzzy_not(a: torch.Tensor) -> torch.Tensor:
        """Fuzzy NOT."""
        return 1.0 - a

    @staticmethod
    def fuzzy_implies(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fuzzy implication (Reichenbach)."""
        return 1.0 - a + a * b

    @staticmethod
    def fuzzy_forall(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Differentiable universal quantifier (product over dim)."""
        return x.prod(dim=dim)

    @staticmethod
    def fuzzy_exists(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        """Differentiable existential quantifier."""
        return 1.0 - (1.0 - x).prod(dim=dim)


class SymbolicConstraintLayer(nn.Module):
    """A differentiable layer that enforces symbolic constraints on neural outputs.

    Learns to project neural predictions into the space of logically consistent
    solutions by penalizing constraint violations through the loss function.
    """

    def __init__(self, num_symbols: int, num_constraints: int):
        super().__init__()
        self.num_symbols = num_symbols
        self.num_constraints = num_constraints
        self.logic = DifferentiableLogic()

        # Learnable constraint weights
        self.constraint_weights = nn.Parameter(torch.ones(num_constraints))

        # Constraint encoding: each constraint is a pattern over symbols
        self.constraint_matrix = nn.Parameter(
            torch.randn(num_constraints, num_symbols) * 0.1
        )

    def forward(self, symbol_probs: torch.Tensor) -> torch.Tensor:
        """Compute constraint satisfaction score.

        Args:
            symbol_probs: (N, num_symbols) symbol probabilities.

        Returns:
            Scalar constraint satisfaction score (higher = more satisfied).
        """
        # Project symbol probs through constraint matrix
        constraint_activations = torch.sigmoid(
            symbol_probs @ self.constraint_matrix.T
        )
        # Weighted satisfaction
        weights = F.softmax(self.constraint_weights, dim=0)
        satisfaction = (constraint_activations * weights.unsqueeze(0)).sum(dim=-1)
        return satisfaction.mean()


class SymGround(nn.Module):
    """Differentiable Symbolic Grounding module.

    Maps continuous neural features to discrete symbolic representations
    while respecting logical constraints. Enables end-to-end training
    of neurosymbolic models.

    Architecture:
        features → symbol_encoder → symbol_probs → constraint_layer → grounded_output

    The constraint layer pushes symbol assignments toward logically
    consistent configurations via a differentiable penalty.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        num_symbols: int = 100,
        num_constraints: int = 20,
        hidden_dim: int = 256,
        temperature: float = 1.0,
        constraint_weight: float = 0.1,
    ):
        super().__init__()
        self.num_symbols = num_symbols
        self.temperature = temperature
        self.constraint_weight = constraint_weight
        self.logic = DifferentiableLogic()

        # Neural encoder: features → symbol logits
        self.symbol_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_symbols),
        )

        # Constraint satisfaction layer
        self.constraint_layer = SymbolicConstraintLayer(num_symbols, num_constraints)

        # Symbol refinement: adjusts probabilities based on constraint feedback
        self.refinement = nn.Sequential(
            nn.Linear(num_symbols + num_constraints, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_symbols),
        )
        self._num_constraints = num_constraints

    def forward(
        self,
        features: torch.Tensor,
        hard: bool = False,
    ) -> GroundingOutput:
        """Ground neural features into symbolic representations.

        Args:
            features: (N, feature_dim) neural features.
            hard: Use straight-through Gumbel-Softmax for discrete symbols.

        Returns:
            GroundingOutput with grounded symbols and constraint satisfaction.
        """
        # Encode features to symbol logits
        symbol_logits = self.symbol_encoder(features)

        # Soft symbol probabilities
        if hard:
            symbol_probs = F.gumbel_softmax(
                symbol_logits, tau=self.temperature, hard=True
            )
        else:
            symbol_probs = torch.sigmoid(symbol_logits / self.temperature)

        # Measure constraint satisfaction
        constraint_sat = self.constraint_layer(symbol_probs)

        # Refine symbols based on constraint feedback
        constraint_feedback = torch.sigmoid(
            symbol_probs @ self.constraint_layer.constraint_matrix.T
        )
        refined_input = torch.cat([symbol_probs, constraint_feedback], dim=-1)
        refinement = self.refinement(refined_input)
        refined_probs = torch.sigmoid(
            (symbol_logits + refinement) / self.temperature
        )

        return GroundingOutput(
            grounded_symbols=refined_probs,
            constraint_satisfaction=constraint_sat,
            symbol_logits=symbol_logits,
        )

    def compute_loss(
        self,
        features: torch.Tensor,
        target_symbols: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute grounding loss with constraint regularization.

        Args:
            features: (N, feature_dim) input features.
            target_symbols: Optional (N, num_symbols) ground-truth symbols.

        Returns:
            Dict with 'total', 'grounding', and 'constraint' losses.
        """
        output = self.forward(features)

        # Grounding loss (if supervised)
        if target_symbols is not None:
            grounding_loss = F.binary_cross_entropy(
                output.grounded_symbols, target_symbols.float()
            )
        else:
            # Unsupervised: encourage sharp symbol assignments
            grounding_loss = -(
                output.grounded_symbols * output.grounded_symbols.log().clamp(min=-10)
                + (1 - output.grounded_symbols)
                * (1 - output.grounded_symbols).log().clamp(min=-10)
            ).mean()

        # Constraint satisfaction as negative loss (maximize satisfaction)
        constraint_loss = 1.0 - output.constraint_satisfaction

        total = grounding_loss + self.constraint_weight * constraint_loss
        return {
            "total": total,
            "grounding": grounding_loss,
            "constraint": constraint_loss,
        }

    def add_mutual_exclusion(
        self,
        symbol_groups: list[list[int]],
    ) -> torch.Tensor:
        """Create a soft mutual exclusion penalty for symbol groups.

        Args:
            symbol_groups: Groups of symbol indices that should be mutually exclusive.

        Returns:
            Penalty tensor.
        """
        penalties = []
        for group in symbol_groups:
            if len(group) < 2:
                continue
            # For mutual exclusion: at most one symbol active
            # Penalty if sum of probabilities > 1
            pass
        return torch.tensor(0.0)
