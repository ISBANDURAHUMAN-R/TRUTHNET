# TRUTHNET Phase 2 — Model Architecture Specification
## EfficientNet-B0 Deepfake Binary Classifier

## 1. Architectural Design & Transfer Learning
The Phase 2 image forensic baseline utilizes an **EfficientNet-B0** convolutional neural network backbone pretrained on ImageNet-1K. EfficientNet balances spatial representational capacity with computational efficiency through compound coefficient scaling ($\alpha \cdot \beta \cdot \gamma$), making it suitable for resource-constrained research environments (Intel Core i5 CPU) without sacrificing sensitivity to high-frequency facial manipulation artifacts.

```mermaid
flowchart TD
    Input["Input Image Tensor: (B, 3, 224, 224)"] --> ConvInit["Conv3x3 + BatchNorm + SiLU (32 filters)"]
    ConvInit --> MBConvBlocks["MBConv Stages 1 through 8 (Inverted Residual + Squeeze-and-Excitation)"]
    MBConvBlocks --> ConvFinal["Conv1x1 + BatchNorm + SiLU (1280 features)"]
    ConvFinal --> GAP["AdaptiveAvgPool2d(1) -> (B, 1280)"]
    GAP --> Dropout["Dropout(p=0.30)"]
    Dropout --> LinearHead["Linear(1280 -> 2 Logits)"]
    LinearHead --> Logits["Raw Logits: (B, 2) [Col 0: REAL, Col 1: FAKE]"]
```

---

## 2. Model Parameters & Specifications
- **Base Architecture**: EfficientNet-B0 (`torchvision.models.efficientnet_b0`)
- **Input Dimensions**: $3 \times 224 \times 224$ (RGB)
- **Input Normalization**: ImageNet Mean ($\mu = [0.485, 0.456, 0.406]$), Std ($\sigma = [0.229, 0.224, 0.225]$)
- **Pre-Classifier Feature Dim**: 1280
- **Dropout Rate**: $p = 0.30$ (configurable)
- **Output Classes**: 2 (`REAL = 0`, `FAKE = 1`)
- **Total Parameters**: ~4.01 Million (3.97M feature extractor + 2,562 classifier head)
- **Forward Output**: Raw unnormalized logits. No Softmax is applied inside `forward()` to ensure compatibility with `torch.nn.CrossEntropyLoss`.

---

## 3. Extensible Model Factory Pattern
Architectures are decoupled from training engines through `ModelFactory`:
```python
from ml.image_detection.model_factory import ModelFactory

# Register and create dynamically
model = ModelFactory.create("efficientnet_b0", num_classes=2, dropout_rate=0.3, pretrained=True)
```
Future models (e.g., XceptionNet, Vision Transformers) register seamlessly into the factory without rewriting training or evaluation engines.
