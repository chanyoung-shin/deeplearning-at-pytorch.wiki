# ResNet
ResNet (Residual Network) was introduced in 2015 by a Microsoft research team. Like VGG, ResNet is composed of convolution layers, ReLU, pooling, and fully connected layers. Although VGG improved computational efficiency by using smaller filters, it still suffered from vanishing gradients due to its deep network structure.

ResNet solves this vanishing gradient problem by employing Residual Connections, Identity Mapping, and Residual Blocks.

---

## Residual Learning

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3ba61e45-d26f-40ee-9603-ce26aba9c313)
> Source: [link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

Researchers of ResNet conducted an identity mapping experiment to analyze the cause of the vanishing gradient issue (where performance starts degrading when the network becomes too deep). Here, **identity mapping** means an operation where the input and output are exactly the same. They assumed that simply passing the learned results (an identity mapping) would not degrade performance. However, performance still degraded as layers were added. In other words, vanishing gradients can occur regardless of the model or data when the network is very deep.

To resolve this problem, **Residual Learning** was introduced. Residual Learning is a method of learning only the difference between the input and the model’s output. Ordinarily, a model learns to directly optimize its output toward the target. However, in deeper networks, vanishing gradients make it difficult to optimize the output. By using Residual Learning, information learned in previous layers is preserved, and new information can be added. **That is, by adding x (the input), the gradient of at least 1 is guaranteed, preventing gradient vanishing.**

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/71ca9899-ccaf-4428-a763-559196d721c2)
> Source: [link](https://arxiv.org/pdf/1603.05027)

---

## Residual Connection

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/dd84b318-71e7-4d8f-9e44-f2a42ecbd8e4)
> Source: [link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

A **Residual Connection** is a shortcut connection that adds the input to the output after passing through the network layers. In a traditional deep neural network, information loss is likely to increase with depth. By adding the input to the output, the information loss is mitigated, leading to better performance.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ae4539e8-f3fc-4c33-b76b-7f6fa549a39e)
> Source: *Deep Learning for NLP and Computer Vision* by Yoon Dae-hee, Kim Dong-hwa, etc. Page: 482

If the input and the output have different dimensions, you can multiply the input by some weight (like a 1×1 convolution) to match the output dimension before adding them.

---

## Bottleneck Block

As the network grows deeper, the amount of computation grows exponentially, making training difficult. To address this, ResNet uses a **Bottleneck Block** to reduce the computational complexity in deep networks. (See the right image above.) Unlike the basic block structure, the bottleneck block structure uses a 1×1 convolution layer to reduce the number of feature map channels, passes through a 3×3 convolution layer, and then uses another 1×1 convolution layer to increase the number of feature map channels back again.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/33a267b7-ef8f-424a-a124-c2ac81d213bc)
> Source: [link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

The table shows the structures from ResNet-18 up to ResNet-152.

---

## Full Pre-Activation and Residual Learning Scaling (ResNet Extension)

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/79276f82-8a99-4580-8cd2-46ec5105ba3d)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/94db8192-951d-41c3-9888-ac7d9e740cdb)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/dcbce830-c420-4976-835a-b3c35a191ee4)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/f5877515-e201-42ba-885d-90ae1f5fc7c4)
> Source: [link](https://arxiv.org/pdf/1603.05027)

The first three images expand the output of ResNet, and the last image shows the gradient of the loss function derived from that expansion. From these equations, we see that if the modulating scalar \(\lambda\) is not 1, then as the depth approaches infinity, it either converges to 0 or diverges to infinity.

From this, we can conclude that delivering the input directly to the output (i.e., identity mapping) yields the best performance.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/233fd9b6-4170-417f-a01d-02c183fec604)
> Source: [link](https://arxiv.org/pdf/1603.05027)

Looking at the image above, the configuration where the activation function and batch normalization are placed **before** the weights (pre-activation) gives the best performance. In the original post-activation structure, when the value entering ReLU is negative, it becomes 0 and may lead to errors. Hence, placing the activation function before the weights leads to better performance. Moreover, normalizing the input before the weight operation improves generalization performance.
