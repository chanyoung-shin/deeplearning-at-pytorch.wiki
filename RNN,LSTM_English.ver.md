# **RNN**
RNN stands for **Recurrent Neural Network**, a neural network with a structure well-suited for **sequential data**. RNNs leverage the property that data at **each time step** is not independent of previous data, allowing them to work effectively with sequential information.

In simpler terms, an RNN uses previously processed data for subsequent steps and remembers past states within the model to predict the current state based on current input data.

This type of network is widely used in time-series data, natural language processing, speech recognition, and other fields involving **sequential data**. Such data generally have variable lengths and meanings that depend on order, making recurrent neural networks particularly appropriate for handling them.

**Examples of sequential data**  
- Stock price datasets  
- Natural language  
  > `나는 밥을 먹었다`  
  > `i am hungry`  
- Speech data  

---

## **Structure of RNN**

### 1. Basic Structure

A recurrent neural network processes sequential data in order and stores it at each time step as a **hidden state**. The nodes that receive input from each time step and compute both a hidden state and an output are called the **cells** of the recurrent neural network.

******
![](https://velog.velcdn.com/images%2Fyuns_u%2Fpost%2Fccbb28ea-fa08-4d23-804e-419e6f578e4b%2Fimage.png)
******
> The above image illustrates a recurrent neural network. Source: [link](https://velog.io/@yuns_u/%EC%88%9C%ED%99%98-%EC%8B%A0%EA%B2%BD%EB%A7%9DRNN-Recurrent-Neural-Network)

Here, \( h(t) \) is calculated as follows:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/e4a1ae97-03b3-47f1-a710-672e5f269ea8)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 306

- \( O \) is the activation function.
- \( h(t-1) \) is the hidden state from time step \( t-1 \).
- \( x(t) \) is the current input at time \( t \).
- \( W_{hh} \) is the weight for the previous time step’s hidden state \( h(t-1) \).
- \( W_{xh} \) is the weight for the current input \( x(t) \).
- \( b_h \) is the bias for the current hidden state \( h(t) \).

***

The output is computed as follows:

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4605494b-628d-4425-ad4f-edfbbf501103)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 307

- \( W_{hy} \) is the weight applied to the current hidden state \( h(t) \).
- \( b_y \) is the bias for the output \( y(t) \).

***

### 2. One-to-Many Structure

A **One-to-Many** structure in recurrent neural networks produces multiple output values for a single input sequence.

One example could be an image captioning model that takes an image as input and generates a descriptive sentence about the image.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2a1b259e-eecd-4573-baf4-c12bfa24c149)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 308

***

### 3. Many-to-One Structure

A **Many-to-One** structure produces a single output for multiple sequential inputs.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/91a6de0d-6026-4093-af1b-4998e6fa1e51)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 308

***

An example in sentiment classification: given a sentence as input, the model predicts the predominant sentiment of the speaker. (This was also used in the snow-ball 2023 2nd-semester project.)

### 4. Many-to-Many Structure

A **Many-to-Many** structure is used when both the input data and output data have multiple elements.

Examples include translation systems (which produce a translated output sentence from an input sentence) and speech recognition systems (which take a speech signal as input and produce a textual output).

In a many-to-many structure, the number of inputs and the number of outputs can differ. In such cases, **padding** (filling empty spaces with 0) or truncation is often performed in preprocessing to match the input and output lengths.

#### Padding in RNN
Padding in RNNs involves adding zeros to adjust the dimensions or sequence lengths of inputs that do not match. There are generally two ways to pad in RNNs: **pre** and **post**. **Pre** pads zeros at the front, while **post** pads zeros at the end.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2e24f7ed-6f7e-4ae7-a73b-1e427b4a1c21)  
> Source: [link](https://biology-statistics-programming.tistory.com/42)

When aligning the input dimensions, there is not much difference between pre and post padding. However, in the case of aligning sequence lengths for Many-to-One structures, the last piece of information typically has the greatest impact, making post-padding less efficient. By contrast, for Many-to-Many structures, the first piece of information indirectly influences everything up to the last step, which can make pre-padding less efficient. In theory, one approach might seem superior, but practically, neither can be guaranteed always to be the best.

Many-to-Many structures are often organized as **Sequence-to-Sequence (Seq2Seq)**. A Seq2Seq model has an **Encoder** that processes the input sequence into a fixed-size vector and a **Decoder** that generates the output sequence from that vector.

### 5. Bidirectional Recurrent Neural Network

A **Bidirectional Recurrent Neural Network (BiRNN)** is a modified RNN that processes data in both forward and backward directions.

Standard RNNs use the hidden state from the previous time step to inform the current step. In contrast, a bidirectional RNN also incorporates the hidden state from subsequent time steps. Because most sequential data is highly related to both previous and following data, using future context can improve performance.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4e4d0410-6b23-4c05-a9c1-1190da3177f8)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 310

***

\[
h_{\rightarrow,t} = O \big(W_{\rightarrow, hh} \cdot h_{t-1} + W_{\rightarrow, xh} \cdot x(t) + b_{\rightarrow, h}\big)
\]

\[
h_{\leftarrow,t} = O \big(W_{\leftarrow, hh} \cdot h_{t+1} + W_{\leftarrow, xh} \cdot x(t) + b_{\leftarrow, h}\big)
\]

\[
y(t) = W_{hy} \Big[\,h_{\rightarrow,t},\,h_{\leftarrow,t}\Big] + b_{y}
\]

These equations describe the output and hidden states.

### 6. Stacked Recurrent Neural Network

A **Stacked Recurrent Neural Network** connects multiple recurrent neural networks in layers, where each RNN layer can process different aspects of the data.

With multiple layers, the network can learn diverse features, potentially improving performance and handling complex patterns. However, as depth increases, training time grows, and the likelihood of encountering the vanishing gradient problem also rises.

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4654dd70-84da-4c75-965b-b8202eb94279)  
> Source: Deep Learning for Natural Language Processing and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 311

***

## PyTorch Neural Network Class

```python
rnn = torch.nn.RNN(
    input_size,     # The size of the input features
    hidden_size,    # The size of the hidden state
    num_layers=1,   # Number of layers
    nonlinearity="tanh", 
    # The activation function (e.g., "tanh" or "relu")
    bias=False,     
    # Whether to include bias
    batch_first=True,
    # If True, input should be [batch_size, sequence_length, input_size].
    # If False, input should be [sequence_length, batch_size, input_size].
    dropout=0,      
    # Dropout rate (e.g., 0.3 means 30% of the nodes are randomly deactivated)
    bidirectional=False 
    # Whether to use a bidirectional RNN
)
```
```python
input_size = 128
ouput_size = 256
num_layers = 3
bidirectional = True

model = nn.RNN(
    input_size=input_size,
    hidden_size=ouput_size,
    num_layers=num_layers,
    nonlinearity="tanh",
    batch_first=True,
    bidirectional=bidirectional,
)

batch_size = 4
sequence_len = 6

inputs = torch.randn(batch_size, sequence_len, input_size)
h_0 = torch.rand(num_layers * (int(bidirectional) + 1), batch_size, ouput_size)

outputs, hidden = model(inputs, h_0)
print(outputs.shape)
print(hidden.shape)

)
```
Output
torch.Size([4, 6, 512])

torch.Size([6, 4, 256])

# **Batch First in RNN**

If `batch_first=True`, the input must be formatted as:  
\[
(\text{Batch Size}, \text{Sequence Length}, \text{Input Feature Size})
\]

The initial hidden state is calculated as:  
\[
(\text{Number of Layers} \times (\text{Bidirectional} + 1), \text{Batch Size}, \text{Hidden Size})
\]
The final hidden state has the same shape as the initial hidden state.

The output tensor has the shape:  
\[
(\text{Batch Size}, \text{Sequence Length}, (\text{Bidirectional} + 1) \times \text{Hidden Size})
\]

**Note:** Regardless of whether `batch_first=True` or `False`, the shape of the hidden state remains:  
\[
(\text{Number of Layers} \times (\text{Bidirectional} + 1), \text{Batch Size}, \text{Hidden Size})
\]
Since this might be confusing, setting `batch_first=False` can sometimes be a better choice.

**How does RNN handle different shapes for input and hidden states?**  
PyTorch automatically adjusts dimensions by applying weight matrices to match the shapes before computation.

---

## **RNN Weight Computation**

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/bb1c2e8c-472f-4c09-9fa2-fe9754a92f2d)  
![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/1fdc46bb-d780-4cc9-b150-735bd91f5ed2)

**Process:**  
1. The input and hidden state are transposed.  
2. They are multiplied by weight matrices.  
3. The result is transposed back.  
4. The output is computed by summing the results and applying an activation function.

For better understanding, in the example below, the input, output, and weight values are all set to 2, and the activation function used is ReLU.

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/524bdc68-1141-4981-baf5-0c2a3250c1bd)  

> **Source:** [Wikidocs](https://wikidocs.net/22886)

---

## **Weight Matrix Shape Selection**

The diagram below explains how the shape of weight matrices is determined:  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/ff9acf86-d001-4c64-968e-7ae6c92493be)  

This shows the **Bidirectional RNN Output**. The two output vectors are concatenated, forming the final output.

---

# **LSTM (Long Short-Term Memory)**  

LSTM is an advanced RNN model designed to address the **long-term dependency problem** and **vanishing gradient issue** that occur in standard RNNs.  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/b37151fd-f366-4d1a-86e0-b9fee0850309)  

> **Source:** [Understanding LSTM](https://dgkim5360.tistory.com/entry/understanding-long-short-term-memory-lstm-kr)  

---

## **Challenges of RNNs**  

1. **Long-Term Dependency Problem**  
   - RNNs rely on previous time steps, but distant past information is often lost over long sequences.  
   
2. **Vanishing Gradient Problem**  
   - During backpropagation, gradients become increasingly small in deep networks, leading to ineffective learning.  

To solve these issues, LSTMs introduce **Memory Cells** and **Gates** that help manage long-term dependencies while preventing gradients from vanishing.  

---

## **LSTM Components**  

LSTM consists of:  
- **Cell State**: The memory unit that retains long-term dependencies.  
- **Forget Gate**: Decides what information to discard.  
- **Input Gate**: Decides what new information to add.  
- **Output Gate**: Determines what to output from the cell state.  

---

## **LSTM Structure**  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/95369bc6-37ec-4a66-a5c4-6d5fdd8ce099)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 315  

LSTM’s **memory cell** functions similarly to an RNN’s hidden state but differs in that it **does not directly compute outputs**. Instead, three gates control what information should be kept, added, or discarded.

Each gate uses a **sigmoid activation function** that outputs values between 0 and 1, determining how much information to pass.

---

## **LSTM Gate Computation Process**  

### 1. Forget Gate  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/a9540134-3039-462c-a348-1ad836030472)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 317  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/54dfde2c-2c59-4e30-b304-e6ff92ab626b)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 317  

The **Forget Gate** determines how much of the previous memory cell state should be retained.  

---

### 2. Input Gate  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4bbc5967-d93c-4570-9fc2-98d9ad99b0aa)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 318  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/aa60dc7d-138d-4ae3-888b-557699540c00)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 318  

\( g(i) \) takes values between -1 and 1, but to control how much should be remembered, \( i(t) \) is used as a weight factor.

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/7ddf1dde-170e-46df-91c9-28ad0fbc0652)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 318  

The **cell state** is computed by combining the previous memory state and new input information using Hadamard product (element-wise multiplication).  

---

### 3. Output Gate  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/d2def1ca-7876-479e-acae-bd33a77a0620)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 319  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/db385e09-f390-4d66-bb98-8577656738c9)  

> **Source:** Deep Learning for NLP and Computer Vision – Yoon Daehee, Kim Donghwa, et al., page 320  

![](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/2d228cf3-9cfc-4987-933e-302d503dcd9c)  

> **Source:** [LSTM Explained](https://velog.io/@dkdlwlswk/%EB%94%A5%EB%9F%AC%EB%8B%9D-%EC%88%9C%ED%99%98-%EC%8B%A0%EA%B2%BD%EB%A7%9D-LSTM)  

The **Output Gate** determines what information from the memory cell should be passed forward.

---

## **PyTorch LSTM Class**  

```python
rnn = torch.nn.LSTM(
    input_size,   
    hidden_size,   
    num_layers=1,   
    bias=False,   
    batch_first=True,   
    dropout=0,    
    bidirectional=False,    
    proj_size=0  
)
```

The output is

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/79ea791e-25c3-49c5-81d2-bbd37cff422a)

This is how it comes out.

The dimensions of the input are [batch size, sequence length, input feature size].

The initial hidden state is the same as in a recurrent neural network, but if the output is through a linear projection, the dimension of the output layer can be changed. Therefore, if the projection size is greater than 0, the dimension of the output layer is set to the projection size. --> [number of layers * (whether bidirectional + 1), batch size, input feature size]

The initial memory cell becomes the same state as the initial storage state. 

The forward operation result is fundamentally the same as RNN, but when linear projection is applied, it is composed of [batch size, sequence length, (bidirectionality+1)*projection size].

The dimensions of the final hidden state and the final memory cell are the same as the initial ones.
