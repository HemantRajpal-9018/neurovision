"""Symbolic reasoning engine for logical inference over visual scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Fact:
    """A logical fact: predicate(args)."""

    predicate: str
    args: tuple[str, ...]
    confidence: float = 1.0

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})"

    def __hash__(self) -> int:
        return hash((self.predicate, self.args))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Fact):
            return NotImplemented
        return self.predicate == other.predicate and self.args == other.args


@dataclass
class Rule:
    """An inference rule: if conditions then conclusion."""

    name: str
    conditions: list[Fact]
    conclusion: Fact
    confidence: float = 1.0

    def __str__(self) -> str:
        conds = " ∧ ".join(str(c) for c in self.conditions)
        return f"{self.name}: {conds} → {self.conclusion}"


@dataclass
class InferenceResult:
    """Result of a reasoning query."""

    query: Fact
    satisfied: bool
    confidence: float
    proof_chain: list[str] = field(default_factory=list)
    derived_facts: list[Fact] = field(default_factory=list)


class SymbolicReasoner:
    """Forward and backward chaining symbolic reasoner.

    Maintains a knowledge base of facts and rules, and supports
    both forward chaining (derive all conclusions) and backward
    chaining (prove a specific goal).
    """

    def __init__(self, max_depth: int = 10):
        self.facts: set[Fact] = set()
        self.rules: list[Rule] = []
        self.max_depth = max_depth
        self._derived_log: list[str] = []

    def add_fact(self, predicate: str, *args: str, confidence: float = 1.0) -> Fact:
        """Add a fact to the knowledge base."""
        fact = Fact(predicate=predicate, args=args, confidence=confidence)
        self.facts.add(fact)
        return fact

    def add_rule(
        self,
        name: str,
        conditions: list[tuple[str, ...]],
        conclusion: tuple[str, ...],
        confidence: float = 1.0,
    ) -> Rule:
        """Add an inference rule.

        Args:
            name: Rule name.
            conditions: List of (predicate, *args) tuples.
            conclusion: (predicate, *args) tuple.
            confidence: Rule confidence.

        Returns:
            The created Rule.
        """
        cond_facts = [Fact(predicate=c[0], args=c[1:]) for c in conditions]
        concl_fact = Fact(predicate=conclusion[0], args=conclusion[1:])
        rule = Rule(name=name, conditions=cond_facts, conclusion=concl_fact, confidence=confidence)
        self.rules.append(rule)
        return rule

    def forward_chain(self, max_iterations: int = 100) -> list[Fact]:
        """Apply forward chaining to derive new facts.

        Returns:
            List of newly derived facts.
        """
        new_facts = []
        for _ in range(max_iterations):
            derived_any = False
            for rule in self.rules:
                bindings = self._match_conditions(rule.conditions)
                for binding in bindings:
                    conclusion = self._apply_binding(rule.conclusion, binding)
                    if conclusion not in self.facts:
                        conclusion.confidence = rule.confidence * min(
                            (self._get_fact_confidence(c, binding) for c in rule.conditions),
                            default=1.0,
                        )
                        self.facts.add(conclusion)
                        new_facts.append(conclusion)
                        self._derived_log.append(f"Derived {conclusion} via {rule.name}")
                        derived_any = True
            if not derived_any:
                break
        return new_facts

    def backward_chain(self, goal_predicate: str, *goal_args: str) -> InferenceResult:
        """Backward chaining to prove a goal.

        Args:
            goal_predicate: Predicate to prove.
            *goal_args: Arguments of the goal.

        Returns:
            InferenceResult with proof status.
        """
        goal = Fact(predicate=goal_predicate, args=goal_args)
        proof_chain: list[str] = []
        result = self._prove(goal, proof_chain, depth=0)
        return InferenceResult(
            query=goal,
            satisfied=result,
            confidence=self._get_fact_confidence(goal, {}) if result else 0.0,
            proof_chain=proof_chain,
        )

    def query(self, predicate: str, *args: str) -> list[Fact]:
        """Query the knowledge base for matching facts.

        Args:
            predicate: Predicate name.
            *args: Argument patterns (use "_" for wildcards).

        Returns:
            List of matching facts.
        """
        results = []
        for fact in self.facts:
            if fact.predicate != predicate:
                continue
            if len(fact.args) != len(args):
                continue
            match = all(a == "_" or a == fa for a, fa in zip(args, fact.args))
            if match:
                results.append(fact)
        return results

    def _prove(self, goal: Fact, proof_chain: list[str], depth: int) -> bool:
        """Recursively prove a goal."""
        if depth > self.max_depth:
            return False

        # Check if goal is already a known fact
        for fact in self.facts:
            if self._unify(goal, fact) is not None:
                proof_chain.append(f"Known fact: {fact}")
                return True

        # Try each rule whose conclusion might unify with the goal
        for rule in self.rules:
            binding = self._unify(goal, rule.conclusion)
            if binding is None:
                continue
            proof_chain.append(f"Trying rule: {rule.name}")
            if self._prove_conditions(rule.conditions, binding, proof_chain, depth + 1):
                derived = self._apply_binding(rule.conclusion, binding)
                self.facts.add(derived)
                proof_chain.append(f"Proved {derived} via {rule.name}")
                return True
        return False

    def _prove_conditions(
        self,
        conditions: list[Fact],
        binding: dict[str, str],
        proof_chain: list[str],
        depth: int,
    ) -> bool:
        """Prove a list of conditions, propagating variable bindings between them."""
        if not conditions:
            return True
        first = self._apply_binding(conditions[0], binding)
        rest = conditions[1:]

        # Try to match against known facts
        for fact in self.facts:
            new_binding = self._unify(first, fact)
            if new_binding is not None:
                merged = {**binding, **new_binding}
                proof_chain.append(f"Known fact: {fact}")
                if self._prove_conditions(rest, merged, proof_chain, depth):
                    return True

        # Try to prove via rules
        for rule in self.rules:
            rule_binding = self._unify(first, rule.conclusion)
            if rule_binding is None:
                continue
            merged = {**binding, **rule_binding}
            sub_chain: list[str] = []
            if self._prove_conditions(rule.conditions, merged, sub_chain, depth + 1):
                proof_chain.extend(sub_chain)
                if self._prove_conditions(rest, merged, proof_chain, depth):
                    return True
        return False

    def _unify(self, pattern: Fact, fact: Fact) -> Optional[dict[str, str]]:
        """Attempt to unify a pattern with a fact (bidirectional variable matching)."""
        if pattern.predicate != fact.predicate:
            return None
        if len(pattern.args) != len(fact.args):
            return None
        binding: dict[str, str] = {}
        for p_arg, f_arg in zip(pattern.args, fact.args):
            if p_arg.startswith("?"):
                if p_arg in binding and binding[p_arg] != f_arg:
                    return None
                binding[p_arg] = f_arg
            elif f_arg.startswith("?"):
                if f_arg in binding and binding[f_arg] != p_arg:
                    return None
                binding[f_arg] = p_arg
            elif p_arg != f_arg:
                return None
        return binding

    def _match_conditions(self, conditions: list[Fact]) -> list[dict[str, str]]:
        """Find all variable bindings that satisfy all conditions."""
        if not conditions:
            return [{}]
        first, rest = conditions[0], conditions[1:]
        results = []
        for fact in self.facts:
            binding = self._unify(first, fact)
            if binding is not None:
                rest_bound = [self._apply_binding(c, binding) for c in rest]
                sub_bindings = self._match_conditions(rest_bound)
                for sub in sub_bindings:
                    merged = {**binding, **sub}
                    results.append(merged)
        return results

    def _apply_binding(self, fact: Fact, binding: dict[str, str]) -> Fact:
        """Substitute variables in a fact using a binding."""
        new_args = tuple(binding.get(a, a) for a in fact.args)
        return Fact(predicate=fact.predicate, args=new_args, confidence=fact.confidence)

    def _get_fact_confidence(self, fact: Fact, binding: dict[str, str]) -> float:
        """Get the confidence of a bound fact."""
        bound = self._apply_binding(fact, binding)
        for f in self.facts:
            if f == bound:
                return f.confidence
        return 0.0

    def clear(self) -> None:
        """Clear all facts and rules."""
        self.facts.clear()
        self.rules.clear()
        self._derived_log.clear()
