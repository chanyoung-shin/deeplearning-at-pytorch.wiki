# CNN (Convolutional Neural Network)

A Convolutional Neural Network (CNN) is a type of artificial neural network widely used in image processing tasks. CNNs specialize in extracting **local features** from input data.

CNNs perform a **convolution operation**, which calculates the distribution or variation of input values within a certain region of the image to generate an output node. By focusing on specific regions, CNNs effectively extract local features. Moreover, since image data can be unstructured within a fixed frame, CNNs can combine local features from various regions to understand global features across the entire input. This makes CNNs very popular in image processing.

However, CNNs are not limited to image processing; they are also used in Natural Language Processing (NLP) tasks. Traditional RNNs (Recurrent Neural Networks) leverage previous states to inform the current state, which works well for sequential data but is hard to parallelize due to the sequential nature of the computations. Additionally, as input sequences grow longer, training can slow down, and the large number of parameters makes training deep networks difficult.

On the other hand, CNNs can process input in parallel regardless of sequence length and can reduce the number of trainable parameters, making it simpler to construct deeper neural networks.

---

## Filter

In CNNs, a **filter** is used to perform the convolution operation on the input data. This filter, also called a **kernel** or **window**, typically consists of a small square matrix such as 3×3 or 5×5.

By moving this filter across the input at certain intervals, CNNs perform convolution operations to produce **feature maps**. Multiple filters are used to extract various features from the input, enabling the recognition and classification of diverse characteristics in an image.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2587c1c7-9b38-4f42-bbf2-6e12cd8f774d)  
*Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 337*

The computation process involves multiplying the filter weights by the corresponding input data values and summing them up.

---

## Padding

When performing convolution, the resulting feature map tends to become smaller than the original input. This can limit how deep a CNN can be stacked and negatively impact performance, especially in learning features near the edges.

To mitigate this, **padding** is often used—usually by appending zeros around the edges of the input. This method allows the model to retain the edge information and maintain or even enlarge the feature map size relative to the original input.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/b75ecf5f-5fec-4782-8b08-aa586d3cbfe4)  
*Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 339*

---

## Stride

**Stride** determines how many pixels the filter moves at each step. It is used to control the output feature map size. Adjusting the stride can retain or reduce the spatial dimensions of the data, which reduces the number of model parameters, lowers complexity, and helps prevent overfitting.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/35aeb5ca-a27f-4557-9676-901209b21f16)  
*Source: [link](https://velog.io/@cjkangme/TIL-%EB%B6%80%EC%8A%A4%ED%8A%B8%EC%BD%94%EC%8A%A4-Regularization-%EA%B0%95%EC%9D%98-%EC%A0%95%EB%A6%AC-douuqsk7)*

---

## Channel

**Channel** refers to how the input data and filters operate in three dimensions. When the input data and filters each have multiple channels, each channel of the filter is convolved with the corresponding channel of the input. Increasing the number of channels expands the range of features a model can learn, thereby enhancing its representational capacity. A higher number of output channels allows the model to learn more feature types to handle complex problems. However, having too many output channels increases memory usage, training time, and the risk of overfitting.

---

## Dilation

**Dilation** is a technique where gaps are introduced between elements in the filter during the convolution operation, enabling the network to cover a larger receptive field without increasing the actual filter size.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e5137435-d7f0-450e-9099-b2aab549a447)  
*Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 341*

Dilation allows for deeper and more complex models with fewer parameters because the filter can see a broader area. However, if used improperly, it can increase computational load. Moreover, a very large dilation rate may skip important adjacent information, degrading feature extraction.

---

## Pooling

**Pooling** is an operation that reduces the spatial size of feature maps and is usually applied after a convolutional layer. It helps reduce computation and compress information.

The two main types are **Max Pooling** and **Average Pooling**.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/71e0b7c5-9e14-4e35-a8fb-3561d4d63e01)  
*Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 344*

---

## Fully Connected Layer

A **Fully Connected (FC) Layer** is a layer where every input node is connected to every output node. By using fully connected layers, the network can learn any relationship between input and output. In CNNs, after flattening the final 3D feature maps into a 1D array, these features are passed to one or more FC layers to produce the final prediction.

---

## CNN in PyTorch

### Convolution Layer

```python
convolution = torch.nn.Conv2d(
    in_channels,    # Number of channels in the input data (1 for grayscale, 3 for RGB)
    out_channels,   # Number of filters or output channels
    kernel_size,    # Size of the filter (e.g., 3x3)
    stride,         # Stride - how far the filter moves at each step
    padding,        # Padding size
    dilation=1,     # Dilation rate
    groups=1,       # Grouping channels for depthwise convolution
    bias=True,      # Whether to include a bias term
    padding_mode='zeros'  # How to pad (commonly zeros)
)
```

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c9c47c63-65ba-4bd5-b895-158a8667dae9)
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 343

### Pooling Classes

```python
Pooling = torch.nn.MaxPool2d(
    kernel_size,    # Size of the filter
    stride,         # Stride - commonly 2
    padding,        # Padding size
    dilation=1      # Dilation rate
    )
```

```python
Pooling = torch.nn.AvgPool2d(
    kernel_size,        # Size of the filter
    stride,             # Stride - commonly 2
    padding,            # Padding size
    count_include_pad   # Whether to include padding in the average calculation (True/False)
)
    
```
![image](https://github.com/user-attachments/assets/b8ba6198-c3e4-4b63-b4e3-c282ee7191d6)

> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 346