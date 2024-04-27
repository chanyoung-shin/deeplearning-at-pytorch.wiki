AlexNet은 2012년 개최된 ILSVRC 대회에서 우승을 차지한 CNN 모델이. 이 알렉스넷 등장으로 깊은 구조를 가진 CNN들이 나타 나기 시작했다. 이 알렉스넷은 최신 CNN모델과 세부적인 구성은 다르지만 전체적인 구조는 유사하다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a41f5c96-f9a7-43b8-b835-5193a05db5fc)
> 출처:[link](https://paperswithcode.com/method/alexnet)

AlexNet은 이미지의 특징 추출에 Convolutional 계층과 Max Pooling계층을 사용하고 마지막에 완전 연결 계층을 통해 최총 클래스값을 출력해 분류한다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d8ef04f5-41db-4fc1-839e-5482c4b9df84)
> 출처:자연어처리와 컴퓨터비전 심층학습-윤대희,김동화 등 page:457

AlexNet과 LeNet의 주요 차이저점은 입력 이미지의 크기, 활성화 함수가 다르고 드롭아웃을 적용했다는 점이다. 

 LeNet은 활성화 함수로 시그모이드 함수를 사용했지만 AlexNet은 RELU를 사용했다. 시그모이드는 기울기 소실 문제를 유발하지만 RELU는 기울기 소실 문제가 유발되지 않는 비선형 활성 함수 이다. 이것을 통해 AlexNet은 층을 더 깊게 쌓을 수 있었다.

 또한 AlexNet은 드롭 아웃을 이용했다. AlexNet은 계층을 깊게 만들어 매개변수가 많아 과대적합 발생 확률이 높아져서 이를 완화하기 위해 드롭 아웃을 적용했다.

 정리하자면 AlexNet의 주요 특징은 RELU와 드롭아웃이다.