"""Constraint satisfaction using Z3 theorem prover."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ConstraintStatus(str, Enum):
    SATISFIABLE = "sat"
    UNSATISFIABLE = "unsat"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"


@dataclass
class ConstraintResult:
    """Result of constraint solving."""

    status: ConstraintStatus
    model: Optional[dict[str, Any]] = None
    unsat_core: Optional[list[str]] = None
    solve_time_ms: float = 0.0


class ConstraintSolver:
    """Z3-based constraint solver for visual reasoning.

    Defines and solves logical constraints over visual scene properties:
    spatial relations, object attributes, counting, etc.
    """

    def __init__(self, timeout_ms: int = 5000):
        self.timeout_ms = timeout_ms
        self._solver = None
        self._variables: dict[str, Any] = {}
        self._constraint_names: list[str] = []
        self._z3 = None

    def _ensure_z3(self):
        """Lazy-load Z3."""
        if self._z3 is not None:
            return
        try:
            import z3

            self._z3 = z3
            self._solver = z3.Solver()
            self._solver.set("timeout", self.timeout_ms)
        except ImportError:
            raise ImportError("Install Z3: `pip install z3-solver`")

    def declare_bool(self, name: str) -> Any:
        """Declare a boolean variable."""
        self._ensure_z3()
        var = self._z3.Bool(name)
        self._variables[name] = var
        return var

    def declare_int(self, name: str) -> Any:
        """Declare an integer variable."""
        self._ensure_z3()
        var = self._z3.Int(name)
        self._variables[name] = var
        return var

    def declare_real(self, name: str) -> Any:
        """Declare a real-valued variable."""
        self._ensure_z3()
        var = self._z3.Real(name)
        self._variables[name] = var
        return var

    def declare_enum(self, name: str, type_name: str, values: list[str]) -> Any:
        """Declare an enumeration variable."""
        self._ensure_z3()
        EnumSort, enum_vals = self._z3.EnumSort(type_name, values)
        var = self._z3.Const(name, EnumSort)
        self._variables[name] = var
        self._variables[f"_enum_{type_name}"] = dict(zip(values, enum_vals))
        return var

    def add_constraint(self, constraint, name: Optional[str] = None) -> None:
        """Add a constraint to the solver.

        Args:
            constraint: Z3 constraint expression.
            name: Optional name for UNSAT core tracking.
        """
        self._ensure_z3()
        if name:
            self._constraint_names.append(name)
            self._solver.assert_and_track(constraint, self._z3.Bool(f"_track_{name}"))
        else:
            self._solver.add(constraint)

    def add_spatial_constraint(
        self,
        obj1: str,
        relation: str,
        obj2: str,
    ) -> None:
        """Add a spatial relation constraint between objects.

        Args:
            obj1: First object name.
            relation: Spatial relation (above, below, left_of, etc.).
            obj2: Second object name.
        """
        self._ensure_z3()
        z3 = self._z3

        # Ensure coordinate variables exist
        for obj in [obj1, obj2]:
            for coord in ["x", "y", "w", "h"]:
                key = f"{obj}_{coord}"
                if key not in self._variables:
                    self._variables[key] = z3.Real(key)

        x1, y1 = self._variables[f"{obj1}_x"], self._variables[f"{obj1}_y"]
        x2, y2 = self._variables[f"{obj2}_x"], self._variables[f"{obj2}_y"]
        h1 = self._variables[f"{obj1}_h"]

        relation_map = {
            "above": y1 + h1 < y2,
            "below": y2 + self._variables[f"{obj2}_h"] < y1,
            "left_of": x1 + self._variables[f"{obj1}_w"] < x2,
            "right_of": x2 + self._variables[f"{obj2}_w"] < x1,
            "near": z3.And(
                z3.Abs(x1 - x2) < 100,
                z3.Abs(y1 - y2) < 100,
            ),
        }

        if relation in relation_map:
            self.add_constraint(relation_map[relation], name=f"{obj1}_{relation}_{obj2}")

    def add_count_constraint(
        self,
        category: str,
        count_vars: list[str],
        min_count: Optional[int] = None,
        max_count: Optional[int] = None,
        exact_count: Optional[int] = None,
    ) -> None:
        """Add a counting constraint.

        Args:
            category: Category name (for tracking).
            count_vars: Boolean variable names to count.
            min_count: Minimum count.
            max_count: Maximum count.
            exact_count: Exact count.
        """
        self._ensure_z3()
        z3 = self._z3

        bool_vars = []
        for v in count_vars:
            if v not in self._variables:
                self._variables[v] = z3.Bool(v)
            bool_vars.append(self._variables[v])

        count_expr = z3.Sum([z3.If(b, 1, 0) for b in bool_vars])

        if exact_count is not None:
            self.add_constraint(count_expr == exact_count, f"count_{category}_exact")
        if min_count is not None:
            self.add_constraint(count_expr >= min_count, f"count_{category}_min")
        if max_count is not None:
            self.add_constraint(count_expr <= max_count, f"count_{category}_max")

    def solve(self) -> ConstraintResult:
        """Solve the constraint system.

        Returns:
            ConstraintResult with status and model.
        """
        self._ensure_z3()
        import time

        start = time.perf_counter()
        result = self._solver.check()
        elapsed = (time.perf_counter() - start) * 1000

        if result == self._z3.sat:
            model = self._solver.model()
            model_dict = {}
            for name, var in self._variables.items():
                if name.startswith("_"):
                    continue
                val = model.evaluate(var, model_completion=True)
                model_dict[name] = str(val)
            return ConstraintResult(
                status=ConstraintStatus.SATISFIABLE,
                model=model_dict,
                solve_time_ms=elapsed,
            )
        elif result == self._z3.unsat:
            core = self._solver.unsat_core()
            core_names = [str(c).replace("_track_", "") for c in core]
            return ConstraintResult(
                status=ConstraintStatus.UNSATISFIABLE,
                unsat_core=core_names,
                solve_time_ms=elapsed,
            )
        else:
            return ConstraintResult(
                status=ConstraintStatus.UNKNOWN,
                solve_time_ms=elapsed,
            )

    def reset(self) -> None:
        """Reset solver state."""
        if self._solver is not None:
            self._solver.reset()
        self._variables.clear()
        self._constraint_names.clear()

    def get_variable(self, name: str) -> Any:
        """Get a declared variable by name."""
        return self._variables.get(name)
