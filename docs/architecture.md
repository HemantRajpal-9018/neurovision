# Architecture

## Neurosymbolic Pipeline

NeuroVision follows a three-stage architecture that bridges sub-symbolic (neural) and symbolic (logical) representations:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        NeuroVision Pipeline                        │
├─────────────────────┬─────────────────────┬─────────────────────────┤
│   1. PERCEPTION     │  2. SYMBOLIC        │  3. INTEGRATION         │
│                     │                     │                         │
│  Image              │  Facts              │  Unified                │
│    ↓                │    ↓                │  Understanding          │
│  CLIP/YOLO/SAM      │  Rules              │    ↓                    │
│    ↓                │    ↓                │  VQA / Scene Graphs     │
│  Detections         │  Inference          │  / Applications         │
│  Features           │  Constraints        │                         │
│  Scene Graph        │  Knowledge Base     │                         │
└─────────────────────┴─────────────────────┴─────────────────────────┘
```

## Stage 1: Perception

The perception layer extracts structured information from images using pretrained vision models:

- **VisionBackbone**: Unified feature extraction (ResNet, ViT, CLIP)
- **ObjectDetector**: YOLO-based detection with optional CLIP semantic enrichment
- **SemanticSegmenter**: SAM + CLIP for open-vocabulary segmentation
- **SceneGraphGenerator**: Objects + spatial/semantic relations
- **ConceptBottleneckModel**: Interpretable concept-based classification

## Stage 2: Symbolic Reasoning

The symbolic layer operates on discrete logical representations:

- **SymbolicReasoner**: Forward/backward chaining inference
- **ConstraintSolver**: Z3-based constraint satisfaction
- **SymGround**: Differentiable bridge between neural and symbolic
- **KnowledgeBase**: Domain concepts, relations, and taxonomy
- **RuleEngine**: Predefined and custom reasoning rules

## Stage 3: Integration

The integration layer combines neural and symbolic outputs:

- **NeuroSymbolicPipeline**: End-to-end perception→reasoning→output
- **VQAEngine**: Visual Q&A with hybrid neural/symbolic reasoning
- **VisualGrounder**: Zero-shot text→region grounding via CLIP
- **ConstrainedDecoder**: Logically constrained text generation

## SymGround: Differentiable Symbolic Grounding

SymGround is the key innovation bridging continuous and discrete representations:

```
Neural Features  →  Symbol Encoder  →  Symbol Probabilities
                                              ↓
                                     Constraint Layer
                                              ↓
                                     Refined Symbols  →  Reasoning
```

It uses fuzzy logic operations (product t-norm, probabilistic sum) to make logical constraints differentiable, enabling end-to-end gradient flow through the symbolic reasoning layer.

## Model Wrappers

Clean interfaces around pretrained models with lazy loading:

- **CLIPWrapper**: Vision-language encoding, zero-shot classification
- **YOLOWrapper**: Object detection with structured output
- **SAMWrapper**: Point/box/automatic segmentation
