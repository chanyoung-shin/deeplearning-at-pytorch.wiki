VGG-16는 2014년에 ILSVRC에서 준우승한 합성곱 신경망 모델이다. 이 모델은 기존 AlexNet보다 더 우수한 성능을 보였다.


# VGG-16모델의 구조
 VGG-16모델은 AlexNet과 유사한 모델 구조를 갖는다. 모델 구조는 비슷하나 계층의 깊이가 약 2배더 깊다.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/5ea4c87a-fe61-481a-bcc6-b1a7b1066c84)
> 출처:[link ](https://www.researchgate.net/figure/AlexNet-and-VGGNet-architecture_fig1_282270749) 

 위 사진을 보면 VGG는 AlexNet과 동일하게 convolution, RELU, pooling, full connected layer을 사용한 것을 볼 수 있다. 차이점 이라면 VGG-16은 필터의 크기가 다르고 더 많은 계층을 사용하였다.

 Alex Net은 첫번째 convolution layer에  11x11크기의 필터를 사용하고 두번째 convolution layer에는 5x5크기의 필터를 사용하여 수용 영역(Receptive Field)을 넓게 확보했지만 VGG는 AlexNet보다 상대적으로 작은 필터를 사용해 이미지의 특징을 더 정확하게 분석하였다.

 convolution Neural Nerwork에서 수용 영역(Receptive Field)이 크다면 한번에 바라보는 이미지의 영역이 커지므로 전역 특징(Global Features)은 더 효율적으로 학습할 수 있지만 가장자리나 모서리 같은 지역 특징(Local Features)은 잘 학습하지 못한다. 즉, 가장자리의 정보가 가운데 있는 정보보다 합성곱 연산에 덜 참여하게된다.

 VGG는 더 작은 필터 여러개를 사용하여 큰 필터를 대체 하였다. 이것을 Factorzing convolution이라고 한다. 이런 방식을 사용하면 매개변수의 개수도 줄일 수 있고 필터마다 활성화 함수가 추가돼 기존보다 비선형성을 많이 확보할 수 있다. (비선형성이 증가하면 모델의 표현력이 높아진다.)

## Factorzing convolution
