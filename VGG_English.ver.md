# VGG-16

**VGG-16**, introduced in 2014, was the runner-up in the ImageNet Large Scale Visual Recognition Challenge (ILSVRC). It demonstrated superior performance compared to **AlexNet**, which was published earlier.

---

## Model Architecture

VGG-16 is structurally similar to AlexNet, using the same basic components—convolution, ReLU activation, pooling, and fully connected layers. However, **VGG-16** goes deeper, roughly doubling the number of layers compared to AlexNet.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/5ea4c87a-fe61-481a-bcc6-b1a7b1066c84)
> Source: [link](https://www.researchgate.net/figure/AlexNet-and-VGGNet-architecture_fig1_282270749)

From the diagram, we can see that VGG uses:
- **Convolution** layers
- **ReLU** activations
- **Pooling** layers
- **Fully Connected** layers

Similar to AlexNet. However, it differs in the **filter sizes** used and the increased **depth** (more convolution layers).

### Filter Size Differences
- **AlexNet** uses a \(11 \times 11\) filter in the first convolution layer and a \(5 \times 5\) filter in the second, capturing a large **receptive field** quickly.
- **VGG-16**, by contrast, uses **smaller filters** (e.g., \(3 \times 3\)) but stacks more layers. This allows the network to capture finer details (local features) more precisely.

#### Receptive Field in CNNs
A **large receptive field** captures **global features** effectively, but fine-grained or local features—like edges and corners—may be less emphasized when large filters are used. Smaller filters, especially when stacked in multiple layers, can capture detailed features and still achieve a sufficiently large overall receptive field.

---

## Factorizing Convolutions
VGG-16 employs multiple small convolutions (e.g., multiple \(3 \times 3\) layers) to replace a single large filter (e.g., \(7 \times 7\)). This approach is sometimes referred to as **factorized convolution** and offers two main benefits:

1. **Fewer Parameters**: Multiple small filters can reduce the total parameter count compared to one large filter.  
2. **Increased Nonlinearity**: Each convolution is typically followed by a ReLU activation, so having more layers introduces additional nonlinear transformations, potentially improving the model’s expressive power.

For instance, stacking two \(3 \times 3\) convolutions instead of one \(5 \times 5\) convolution can preserve the receptive field size while adding an extra nonlinear layer, leading to a richer representation.

Hence, VGG-16’s design principle—using many small filters—proved highly influential in subsequent deep convolutional architectures, demonstrating that deeper, slimmer models could outperform earlier networks that relied on large filters.
