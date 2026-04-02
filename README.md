# NeuroVision

**Neurosymbolic Vision Framework** — Combining deep learning perception with symbolic reasoning for interpretable visual understanding.

NeuroVision bridges the gap between sub-symbolic neural networks and symbolic logical reasoning, enabling richer scene understanding, explainable predictions, and logically constrained inference.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           NeuroVision Pipeline                               │
│                                                                              │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────────────┐  │
│  │   PERCEPTION     │    │    SYMBOLIC      │    │     INTEGRATION         │  │
│  │                  │    │                  │    │                         │  │
│  │  Image           │    │  Detected        │    │  Scene Graph            │  │
│  │    │             │    │  Objects/Facts   │    │    │                    │  │
│  │    ▼             │    │    │             │    │    ▼                    │  │
│  │  CLIP ─── Embed  │───▶│  Rules ──┐      │───▶│  VQA Engine            │  │
│  │  YOLO ─── Detect │    │  Z3 ─────┤ Infer│    │  Constrained Decoder   │  │
│  │  SAM  ─── Segment│    │  KB ─────┘      │    │  Visual Grounding      │  │
│  │    │             │    │    │             │    │    │                    │  │
│  │    ▼             │    │    ▼             │    │    ▼                    │  │
│  │  Scene Graph     │    │  Inferred Facts  │    │  Answers / Reports     │  │
│  │  Concepts        │    │  Constraints     │    │  Explanations          │  │
│  └─────────────────┘    └─────────────────┘    └─────────────────────────┘  │
│                                                                              │
│  ┌────────────────────────────────────────────┐                              │
│  │  SymGround: Differentiable Grounding       │                              │
│  │  Neural Features ◄──────► Logical Symbols  │                              │
│  │  (Fuzzy logic + constraint regularization) │                              │
│  └────────────────────────────────────────────┘                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Perception Layer**: Unified wrappers for CLIP, YOLOv8/v9, and SAM with clean interfaces
- **Symbolic Reasoning**: Forward/backward chaining engine + Z3 constraint satisfaction
- **SymGround**: Differentiable symbolic grounding bridging continuous features ↔ discrete logic
- **Concept Bottleneck Models**: Interpretable classification through human-understandable concepts
- **Visual Question Answering**: Hybrid neural + symbolic reasoning for visual questions
- **Scene Graph Generation**: Object detection + spatial/semantic relation classification
- **Solar Panel Inspection**: Complete pipeline — detect panels → find defects → classify → report
- **Industrial Anomaly Detection**: Feature-bank and CLIP-based zero-shot anomaly detection
- **Constrained Decoding**: Logically constrained text generation from visual observations
- **Gradio Web Demo**: Interactive analysis interface

## Quick Start

### Installation

```bash
# Basic installation
pip install -e .

# With all dependencies
pip install -e ".[all]"

# Specific extras
pip install -e ".[perception,symbolic]"  # CLIP/YOLO/SAM + Z3
pip install -e ".[demo]"                 # Gradio web demo
```

### Scene Understanding

```python
from PIL import Image
from neurovision.integration.neuro_symbolic import NeuroSymbolicPipeline

pipeline = NeuroSymbolicPipeline()
image = Image.open("scene.jpg")

result = pipeline.process(image)

# Detected objects and relations
for obj in result.scene_graph.objects:
    print(f"{obj.label} (confidence: {obj.confidence:.2f})")

for subj, pred, obj in result.scene_graph.to_triples():
    print(f"{subj} --{pred}--> {obj}")

# Symbolically inferred facts
for fact in result.inferred_facts:
    print(f"Inferred: {fact}")
```

### Visual Question Answering

```python
from neurovision.integration.vqa import VQAEngine

vqa = VQAEngine(mode="hybrid")
answer = vqa.answer(image, "How many people are in the image?")
print(f"Answer: {answer.answer} (via {answer.reasoning_type})")
print(f"Confidence: {answer.confidence:.3f}")
```

The VQA engine routes questions to the best reasoning strategy:

| Question Type | Strategy | Method |
|---|---|---|
| Counting | Symbolic | Scene graph traversal |
| Spatial | Symbolic | Relation reasoning |
| Existence | Symbolic | Object lookup |
| Attributes | Neural | CLIP similarity |
| General | Hybrid | Symbolic → Neural fallback |

### Concept Bottleneck Models

```python
from neurovision.perception.concept_bottleneck import ConceptBottleneckModel

cbm = ConceptBottleneckModel(
    feature_dim=768,
    num_concepts=112,
    num_classes=200,
    concept_names=["has_wings", "is_red", "has_beak", ...],
)

# Get interpretable explanations
explanations = cbm.explain_prediction(features)
# → {"predicted_class": "cardinal", "top_concepts": [
#      {"concept": "is_red", "activation": 0.95, "contribution": 0.42},
#      {"concept": "has_beak", "activation": 0.88, "contribution": 0.31}, ...]}

# Test-time intervention: "what if this bird had no wings?"
output = cbm.intervene(features, concept_index=0, value=0.0)  # set has_wings = 0
```

### Solar Panel Inspection

```python
from neurovision.applications.solar_inspection.pipeline import SolarInspectionPipeline

pipeline = SolarInspectionPipeline()
result = pipeline.inspect_and_report(
    image,
    output_path="report.html",
    site_name="Solar Farm Alpha",
)

print(f"Panels: {result.total_panels}, Defective: {result.defective_panels}")
print(f"Defect rate: {result.defect_rate:.1%}")
for finding in result.findings:
    print(f"  Panel {finding.panel_id}: {finding.defect_type} ({finding.severity})")
    if finding.symbolic_flags:
        print(f"    Flags: {finding.symbolic_flags}")
```

Example report output:
```
Panels: 48, Defective: 5
Defect rate: 10.4%
  Panel 3: crack (high) [Flags: high_severity(panel_3)]
  Panel 7: hotspot (medium)
  Panel 12: soiling (low)
  Panel 15: crack (high), hotspot (medium) [Flags: structural_risk(panel_15)]
  Panel 22: delamination (critical) [Flags: priority_inspection(panel_22)]
```

### Symbolic Reasoning

```python
from neurovision.symbolic.reasoner import SymbolicReasoner

reasoner = SymbolicReasoner()
reasoner.add_fact("is_a", "fido", "dog")
reasoner.add_fact("is_a", "dog", "animal")
reasoner.add_rule(
    "transitivity",
    conditions=[("is_a", "?x", "?y"), ("is_a", "?y", "?z")],
    conclusion=("is_a", "?x", "?z"),
)

new_facts = reasoner.forward_chain()
# → Derives: is_a(fido, animal)

result = reasoner.backward_chain("is_a", "fido", "animal")
assert result.satisfied  # ✓ Proved with proof chain
```

### Z3 Constraint Satisfaction

```python
from neurovision.symbolic.constraints import ConstraintSolver

solver = ConstraintSolver()
x = solver.declare_int("num_people")
solver.add_constraint(x >= 0)
solver.add_constraint(x <= 10)
solver.add_spatial_constraint("person", "left_of", "car")

result = solver.solve()
print(result.status)  # "sat"
print(result.model)   # Variable assignments
```

### Gradio Web Demo

```bash
python demo/gradio_app.py
# Opens at http://localhost:7860 with tabs for:
# - Scene Understanding
# - Visual Q&A
# - Solar Inspection
```

## Example Scripts

```bash
# Visual Question Answering
python examples/vqa_demo.py --image photo.jpg --question "How many dogs?"

# Solar Panel Inspection
python examples/solar_panel_inspection.py --image drone.jpg --output report.html

# Scene Understanding
python examples/scene_understanding.py --image scene.jpg --output-json graph.json

# Constrained Generation
python examples/constrained_generation.py --image photo.jpg
```

## Project Structure

```
neurovision/
├── perception/          # Vision encoders, detectors, segmenters
│   ├── backbone.py      # ResNet, ViT, CLIP feature extraction
│   ├── detector.py      # YOLO-based object detection
│   ├── segmenter.py     # SAM + CLIP semantic segmentation
│   ├── scene_graph.py   # Scene graph generation
│   └── concept_bottleneck.py  # Interpretable concept models
├── symbolic/            # Logic-based reasoning
│   ├── reasoner.py      # Forward/backward chaining
│   ├── constraints.py   # Z3 constraint satisfaction
│   ├── grounding.py     # SymGround differentiable grounding
│   ├── knowledge_base.py # Domain knowledge representation
│   └── rules.py         # Predefined reasoning rules
├── integration/         # Neural-symbolic fusion
│   ├── neuro_symbolic.py # Unified pipeline
│   ├── vqa.py           # Visual Question Answering
│   ├── visual_grounding.py  # Text-to-region grounding
│   └── constrained_decoder.py # Constrained generation
├── applications/        # Domain applications
│   ├── solar_inspection/ # PV panel defect detection
│   └── industrial/      # Anomaly detection & QC
├── models/              # Pretrained model wrappers
│   ├── clip_wrapper.py  # CLIP vision-language
│   ├── yolo_wrapper.py  # YOLOv8/v9 detection
│   └── sam_wrapper.py   # Segment Anything
└── utils/               # Visualization, metrics, data loading
```

## Neurosymbolic vs. Pure Neural Approaches

| Capability | Pure Neural | NeuroVision (Neurosymbolic) |
|---|---|---|
| Object Detection | YOLO detects objects | YOLO + symbolic relation inference |
| Counting | Learned regression | Exact count via scene graph |
| Spatial Reasoning | Implicit in features | Explicit logical relations |
| Consistency | May hallucinate | Constrained by logical rules |
| Explainability | Black box | Proof chains + concept activations |
| Domain Knowledge | Requires training data | Rules encode expert knowledge |
| Defect Assessment | Single-pass classification | Detection + reasoning + compound rules |
| Generalization | Requires in-distribution data | Zero-shot via CLIP + logical rules |

## References

- **Concept Bottleneck Models**: Koh et al., "Concept Bottleneck Models" (ICML 2020)
- **JEPA**: LeCun, "A Path Towards Autonomous Machine Intelligence" (2022)
- **Neurosymbolic AI**: Garcez et al., "Neurosymbolic AI: The 3rd Wave" (2023)
- **CLIP**: Radford et al., "Learning Transferable Visual Models From Natural Language Supervision" (ICML 2021)
- **SAM**: Kirillov et al., "Segment Anything" (ICCV 2023)
- **DeepProbLog**: Manhaeve et al., "DeepProbLog: Neural Probabilistic Logic Programming" (NeurIPS 2018)
- **Logic Tensor Networks**: Badreddine et al., "Logic Tensor Networks" (AI Journal 2022)
- **Scene Graph Generation**: Xu et al., "Scene Graph Generation by Iterative Message Passing" (CVPR 2017)
- **Visual Genome**: Krishna et al., "Visual Genome: Connecting Language and Vision Using Crowdsourced Dense Image Annotations" (IJCV 2017)
- **Z3 Theorem Prover**: De Moura & Bjorner, "Z3: An Efficient SMT Solver" (TACAS 2008)

## Development

```bash
# Install dev dependencies
make dev

# Run tests
make test

# Lint
make lint

# Format
make format
```

## License

MIT License. See [LICENSE](LICENSE) for details.
