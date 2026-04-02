# Symbolic Reasoning

## Overview

NeuroVision's symbolic reasoning layer provides logical inference capabilities that complement neural perception. While neural networks excel at pattern recognition, symbolic reasoning provides:

- **Logical consistency**: Ensure predictions satisfy known constraints
- **Compositionality**: Combine simple facts into complex conclusions
- **Explainability**: Provide proof chains for derived conclusions
- **Domain knowledge**: Encode expert knowledge as rules

## Symbolic Reasoner

The core reasoner supports forward and backward chaining:

```python
from neurovision.symbolic.reasoner import SymbolicReasoner

reasoner = SymbolicReasoner()

# Add facts
reasoner.add_fact("is_a", "fido", "dog")
reasoner.add_fact("is_a", "dog", "animal")
reasoner.add_fact("on_top_of", "cat", "table")

# Add rules
reasoner.add_rule(
    "subclass_transitivity",
    conditions=[("is_a", "?x", "?y"), ("is_a", "?y", "?z")],
    conclusion=("is_a", "?x", "?z"),
)

# Forward chaining
new_facts = reasoner.forward_chain()
# → Derives: is_a(fido, animal)

# Backward chaining (goal-directed)
result = reasoner.backward_chain("is_a", "fido", "animal")
assert result.satisfied
```

## Z3 Constraint Solver

For hard constraint satisfaction problems, NeuroVision uses the Z3 theorem prover:

```python
from neurovision.symbolic.constraints import ConstraintSolver

solver = ConstraintSolver(timeout_ms=5000)

# Declare variables
x = solver.declare_int("count_people")
y = solver.declare_int("count_cars")

# Add constraints
solver.add_constraint(x >= 0)
solver.add_constraint(y >= 0)
solver.add_constraint(x + y == 5)

# Spatial constraints
solver.add_spatial_constraint("person", "left_of", "car")

result = solver.solve()
print(result.status)  # "sat" or "unsat"
print(result.model)   # Variable assignments
```

## SymGround: Differentiable Grounding

SymGround bridges neural and symbolic representations through differentiable logic:

```python
from neurovision.symbolic.grounding import SymGround

grounding = SymGround(
    feature_dim=768,
    num_symbols=100,
    num_constraints=20,
    constraint_weight=0.1,
)

# Forward pass: features → symbols
output = grounding(features)
print(output.grounded_symbols)        # Symbol probabilities
print(output.constraint_satisfaction)  # How well constraints are met

# Training with constraint regularization
loss = grounding.compute_loss(features, target_symbols)
loss["total"].backward()  # Gradients flow through constraints
```

## Rule Engine

Predefined rules for common visual reasoning scenarios:

```python
from neurovision.symbolic.rules import RuleEngine

engine = RuleEngine()
engine.load_spatial_rules()    # above↔below, transitivity, etc.
engine.load_scene_rules()      # person+furniture→sitting, etc.
engine.load_solar_inspection_rules()  # domain-specific rules
```

## Knowledge Base

Structured domain knowledge with concept hierarchies:

```python
from neurovision.symbolic.knowledge_base import KnowledgeBase

kb = KnowledgeBase()
kb.build_visual_domain()  # Pre-populate common concepts
kb.add_concept("golden_retriever", "animal", parent="dog")
kb.add_relation("rides", "person", "animal")

# Query with inheritance
assert kb.is_a("golden_retriever", "animal")
```
