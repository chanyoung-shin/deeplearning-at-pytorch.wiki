# ResNet 
 ResNet(Residual Network)는 2015년 마이크로소프트 연구팀에서 발표한 모델이다. ResNet은 VGG와 동일하게 Convolution layer, ReLU, Pooling, Fully Connected Layer 등으로 구성 되어 있다. VGG 모델은 더 작은 크기의 필터를 이용해 계산 효율성을 향상 시켰지만 깊은 신경망 구조로 인해 기울시 소실 문제가 발생하였다.

 이러한 소실 문제를 해결한 것이 ResNet이다. ResNet은 이를 위해 Residual Connection, Identity Mapping, Residual Block 등을 사용했다.

## 잔차 학습(Residual Learning)

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/3ba61e45-d26f-40ee-9603-ce26aba9c313)
> 출처:[link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

 ResNet 연구자들은 기울기 저하(일정 수준 이상으로 신경망을 깊게 쌓으면 성능이 저하하는 문제)의 원인을 파악하기 위해 항등 사상(Identity Mapping) 실험을 진행하였다.(여기서 항등 사상은 입력과 출력값이 동일한 연산을 말한다.) 이미 학습된 결과를 그대로 출력하는 것이기 때문에 성능이 하락하지 않을거라 생각했지만 성능이 하락했다. 즉 모델이나 데이터 관계없이 층이 깊어질 수록 기울기 저하 문제가 발생한다.

 이런 문제를 해결하기 위해 잔차 학습을 도입했다. 잔차 학습은 입력과 모델 출력 사이의 차이만을 학습하게 하는 방법이다. 원래는 출력값을 정답값에 최적화하는 방향으로 학습을 진행했다. 하지만 이 방법은 계층이 깊어질수록 기울기 저하 문제로 출력값을 최적화하기 어려워진다. 그러나 잔차 학습을 통해 이전 계층에서 학습된 정보가 보존되고 새로운 정보를 추가할 수 있다. **즉  x(입력값)를 더하는 과정을 통해 최소 기울기 1이 보장되어 기울기가 소실되는 것을 막는다.**

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/71ca9899-ccaf-4428-a763-559196d721c2)
출처: [link](https://arxiv.org/pdf/1603.05027)

## 잔차 연결(Residual Connection)

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/dd84b318-71e7-4d8f-9e44-f2a42ecbd8e4)
> 출처:[link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)
 
잔차 연결은 입력값이 신경망 계층을 통과한 후 출력값에 더해지는 연결이다 기존 신경망은 층이 깊어질 수록 정보의 손실 가능성이 높아진다. 그러나 이렇게 출력값에 입력값을 더하면 정보의 손실이 줄어들어 더나은 성능을 얻을 수 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ae4539e8-f3fc-4c33-b76b-7f6fa549a39e)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:482

 만약 잔차 연결을 할때 입력값과 출력값의 차원이 다르다면 위와 같이 입력값에 가중치를 곱해 출력값과 동일한 차원으로 맞춘 후 더해준다. 

## 병목 블록(Bottleneck Block)
 더 깊은 구조의 모델일수록 연산량이 기하급수적으로 늘어나 학습에 어려움을 겪는다. ResNet은 깊은 모델 구조의 연산량을 줄이기 위해 병목 블록을 추가했다.(위의 오른쪽 사진 참고) 기본 블록 구조와 다르게 병목 블록 구조는 1*1 합성곱 계층을 통해 특징 맵의 차원 수를 줄이고 3*3의 합성곱 계층을 통과 시킨다, 이후 다시 1*1 합성곱 계층을 이용하여 특징 맵의 타원수를 증가시킨다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/33a267b7-ef8f-424a-a124-c2ac81d213bc)
> 출처:[link](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf)

이 표는 ResNet-18부터 ResNer-152개 까지의 구조를 나타낸 표이다.

## Full pre-activation와 잔차학습 스케일링(ResNet 확장)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/79276f82-8a99-4580-8cd2-46ec5105ba3d)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/94db8192-951d-41c3-9888-ac7d9e740cdb)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/dcbce830-c420-4976-835a-b3c35a191ee4)
![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/f5877515-e201-42ba-885d-90ae1f5fc7c4)
> 출처:[link](https://arxiv.org/pdf/1603.05027)

첫 번째부터 세 번째 사진은 ResNet의 출력값의 식을 풀어 쓴것 이고 마지막 사진은 풀어 쓴 식에서 손실 함수의 기울기를 계산한 것이다. 이식을 통해 람다(modulating scalar)가 1이 아닐 시 층이 무한에 가까워질 때 0이나 무한으로 수렴, 발산 한다는 것을 알 수 있다. 

이 결과를 통해 입력 그대로 출력값에 전달하는 것이 가장 좋은 성능을 낸다고 볼 수 있다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/233fd9b6-4170-417f-a01d-02c183fec604)
> 출처:[link](https://arxiv.org/pdf/1603.05027)

위 사진을 보면 활성화 함수와 배치 정규화가 앞에 있는 것이 가장 좋은 성능을 내는 것을 볼 수 있다. 기존 post-activation 구조는 가중치를 통과한 값이 음수일 때 ReLU를 통과하게 되면 0이 되어 버려 오차가 생긴다. 따라서 활성화 함수를 이전에 놓는 것이 더 성능이 좋다.  또한 정규화를 먼저 한후 weight를 통과하기 때문에 일반화 성능이 더 올라간다.
