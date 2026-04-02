# Applications

## Solar Panel Inspection

The solar inspection pipeline provides end-to-end PV panel defect detection:

### Pipeline Stages

1. **Panel Detection**: YOLO-based detection of solar panels in drone imagery
2. **Defect Detection**: Within each panel, detect anomalous regions
3. **Defect Classification**: CLIP zero-shot or CNN-based classification into:
   - Crack
   - Hotspot
   - Delamination
   - Soiling
   - Shading
   - Snail trail
4. **Symbolic Reasoning**: Apply rules to assess compound defect patterns
5. **Report Generation**: HTML or JSON inspection report

### Usage

```python
from neurovision.applications.solar_inspection.pipeline import SolarInspectionPipeline
from PIL import Image

pipeline = SolarInspectionPipeline()
image = Image.open("drone_image.jpg")

result = pipeline.inspect_and_report(
    image,
    output_path="report.html",
    site_name="Solar Farm Alpha",
)

print(f"Panels: {result.total_panels}")
print(f"Defect rate: {result.defect_rate:.1%}")
```

### Symbolic Rules

The pipeline uses symbolic reasoning to flag compound issues:

- **Structural risk**: Hotspot + crack on same panel
- **Priority inspection**: Panel with 3+ defects
- **Environmental soiling**: Soiling across adjacent panels

## Industrial Anomaly Detection

### Anomaly Detector

Feature-based anomaly detection for manufacturing QC:

```python
from neurovision.applications.industrial.anomaly_detector import AnomalyDetector

detector = AnomalyDetector(method="feature_bank")
detector.fit(normal_reference_images)

result = detector.detect(test_image)
print(f"Anomalous: {result.is_anomalous}")
print(f"Score: {result.anomaly_score:.3f}")
```

### Quality Control

Full QC pipeline with configurable rules:

```python
from neurovision.applications.industrial.quality_control import QualityController

qc = QualityController(quality_threshold=0.7)
qc.set_reference(normal_images)
qc.add_quality_rule("brightness", "brightness", threshold=0.3)

batch_result = qc.inspect_batch(images)
print(f"Pass rate: {batch_result.pass_rate:.1%}")
```

## Visual Question Answering

Three reasoning modes for different question types:

| Question Type | Mode | Method |
|---|---|---|
| Counting ("how many") | Symbolic | Scene graph traversal |
| Spatial ("where is") | Symbolic | Spatial relation reasoning |
| Existence ("is there") | Symbolic | Object lookup |
| Attribute ("what color") | Neural | CLIP similarity |
| General | Neural | CLIP matching |
| Complex | Hybrid | Symbolic → Neural fallback |

```python
from neurovision.integration.vqa import VQAEngine

vqa = VQAEngine(mode="hybrid")
answer = vqa.answer(image, "How many cars are in the parking lot?")
print(f"{answer.answer} (via {answer.reasoning_type})")
```
