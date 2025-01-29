# 1. mAP (mean Average Precision)

Before exploring object detection models like YOLO, it is helpful to understand **mAP**, a standard performance metric in object detection.

---

## Precision and Recall

- **Precision**: Among the samples predicted positive by the model, how many are truly positive?  
  \[
  \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
  \]

- **Recall**: Among the samples that are truly positive, how many did the model correctly identify as positive?  
  \[
  \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}
  \]

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c90a4591-ddd0-415f-bb36-74a0cb5b5527)  
> Image Source: [Wikipedia](https://ko.wikipedia.org/wiki/%EC%A0%95%EB%B0%80%EB%8F%84%EC%99%80_%EC%9E%AC%ED%98%84%EC%9C%A8)

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/6df02db4-0516-4ebe-bfeb-d4a12e7efe74)

- **TP**: True Positive  
- **FP**: False Positive  
- **FN**: False Negative  
- **TN**: True Negative  

---

## IoU (Intersection over Union)

In object detection, a bounding box prediction is considered a **True Positive** if its **IoU** (overlap with the ground-truth box) exceeds a specific threshold. IoU is calculated as follows:

\[
\text{IoU} = \frac{\text{Area of Overlap}}{\text{Area of Union}}
\]

![wikipedia](https://upload.wikimedia.org/wikipedia/commons/thumb/2/2d/Intersection_over_Union_-_object_detection_bounding_boxes.jpg/450px-Intersection_over_Union_-_object_detection_bounding_boxes.jpg)  
![wikipedia](https://upload.wikimedia.org/wikipedia/commons/thumb/c/c7/Intersection_over_Union_-_visual_equation.png/450px-Intersection_over_Union_-_visual_equation.png)

---

## Precision-Recall Curve (PR Curve)

A **PR Curve** plots Precision vs. Recall for different confidence thresholds (here, the confidence is often IoU-based or a classification score). The area under this curve is **AP (Average Precision)**. For a multi-class detection problem, **mAP** is the mean of AP across all classes.

![cloud factory](https://wiki.cloudfactory.com/media/pages/docs/mp-wiki/metrics/precision-recall-curve-and-auc-pr/6a33324886-1684131968/precision-recall-score-example.webp)

---

# 2. YOLOv1

## Abstract

YOLO (**You Only Look Once**) is an object detection algorithm that uses a **single forward pass** to predict both bounding boxes and class probabilities. Unlike previous approaches that often utilized region proposals or multiple stages, YOLO sees the entire image once, which makes it extremely fast. The base model can process up to **45 images per second** in real time, and a smaller variant called **Fast YOLO** can process up to **155 frames per second**.

---

## Input-Output Process

1. **Input Image**  
   - The input image is resized to \(448 \times 448\).  
   - The image is divided into an \(N \times N\) grid (7×7 in the original paper).

2. **Grid Cell Predictions**  
   - Each cell predicts the probability that an object’s center lies in that cell: \(P(\text{object})\).  
   - Each cell also predicts \(B\) bounding boxes (with parameters \(x, y, w, h, \text{confidence}\)).  
     - \((x,y)\) are the center coordinates of the bounding box, normalized to [0,1] relative to the cell.  
     - \((w,h)\) are the width and height, also normalized to the entire image.  
     - **Confidence** = \(P(\text{object}) \times \text{IoU}\).  
   - During training, the bounding box with the highest confidence in each cell is treated as the predicted box.

3. **Class Probabilities**  
   - Each cell predicts the conditional class probabilities \(P(\text{class} \mid \text{object})\).  
   - At test time, the final **confidence score** for a bounding box is \(P(\text{object}) \times \text{IoU} \times P(\text{class} \mid \text{object})\).

4. **Final Output Tensor**  
   - The final output dimension is \(N \times N \times (B \times 5 + C)\).  
   - For example, with a \(7 \times 7\) grid, 2 bounding boxes per cell, and 20 classes, the output shape is \(7 \times 7 \times 30\).

---

### YOLO Non-Max Suppression

YOLO generates multiple bounding boxes, so **Non-Max Suppression (NMS)** is applied to remove redundant boxes:

1. Discard bounding boxes where confidence \(C < 0.6\) (or some chosen threshold).  
2. Of the remaining boxes, pick the one with the highest confidence. Remove any other boxes whose IoU with that box exceeds 0.5.  
3. Repeat until no boxes remain or all have been selected/removed.

---

## YOLO Architecture

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/c8eb8d3d-4a7d-4dd6-acf1-6387b2b25498)

- YOLOv1 contains **24 convolutional layers** followed by **2 fully connected layers**.  
- \(1 \times 1\) convolutions are used to reduce computation.  
- Training proceeds in **two phases**:
  1. **Pretraining** on ImageNet for classification (20 convolutional layers + 1 fully connected layer).  
  2. **Fine-tuning** for detection by adding 4 more convolutional layers and 2 fully connected layers.  
- The input resolution is increased from \(224 \times 224\) to \(448 \times 448\) to improve detection performance.

---

## Loss Function

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/432e61b3-3d3a-4239-93dd-b4bd223e5fa4)  
> [YOLO Paper](https://arxiv.org/pdf/1506.02640)

The YOLO loss comprises three components:

1. **Regression Loss**  
   ![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/70debaa3-c732-44b1-a386-42415459ad3c)  
   - Measures error in bounding box coordinates \((x, y)\) and size \((w, h)\).  
   - Uses \(\sqrt{w}\) and \(\sqrt{h}\) to reduce distortion for large objects.  
   - \(\lambda_\text{coord} = 5\) scales up coordinate loss so that bounding box errors remain significant.

2. **Confidence Loss**  
   ![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ad3bd0ce-6340-43e1-b470-0e476db5bf56)  
   - For cells containing an object, the model’s predicted confidence should be high.  
   - For cells without an object, confidence should be near zero.  
   - A separate weight \(\lambda_\text{noobj} = 0.5\) is used to reduce overwhelming influence from non-object regions.

3. **Classification Loss**  
   ![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/61fdcf79-2b88-4f7d-bdbc-846ae34e93d8)  
   - The sum of squared errors across class probabilities for each cell.

---

## Why Multiply by 5 and 0.5?

Since many grid cells do not contain objects, the confidence for those cells quickly converges to zero during training. This can dominate the gradient and destabilize the model. To compensate:

- **Bounding box loss** (coordinates) is multiplied by **5** (\(\lambda_\text{coord}\)), increasing its contribution.  
- **No-object confidence loss** is multiplied by **0.5** (\(\lambda_\text{noobj}\)), reducing its overall influence.

These scaling factors balance object vs. non-object losses, stabilizing training and guiding the model toward more accurate detection.
