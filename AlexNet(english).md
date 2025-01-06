AlexNet is a CNN model that won the ILSVRC competition held in 2012. The emergence of AlexNet marked the beginning of deep-structured CNNs. While AlexNet differs from modern CNN models in some details, its overall structure is quite similar.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a41f5c96-f9a7-43b8-b835-5193a05db5fc)
> source:[link](https://paperswithcode.com/method/alexnet)

AlexNet uses convolutional layers and max pooling layers for feature extraction from images, and it outputs the final class values through fully connected layers for classification.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d8ef04f5-41db-4fc1-839e-5482c4b9df84)
> source:(Natural Language Processing and Computer Vision Deep Learning - Daehee Yoon, Donghwa Kim, etc.)자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:457

The main differences between AlexNet and LeNet are the input image size, the activation function, and the application of dropout.

LeNet uses the sigmoid function as its activation function, while AlexNet uses ReLU. The sigmoid function often causes the vanishing gradient problem, whereas ReLU is a nonlinear activation function that does not suffer from this issue. This allowed AlexNet to stack deeper layers.

In addition, AlexNet utilizes dropout. Since AlexNet has deeper layers and more parameters, it is prone to overfitting. To mitigate this, dropout was applied.

In summary, the key features of AlexNet are ReLU and dropout.