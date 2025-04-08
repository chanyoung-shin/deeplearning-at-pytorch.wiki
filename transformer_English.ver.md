# Transformer

A **Transformer** is a widely used model in natural language processing (NLP). Unlike RNNs or CNNs, Transformers rely on an **attention mechanism** to represent sequences of embeddings (i.e., vector representations of natural language). Transformers split the input sequence data into two parts: **Source** and **Target**. For example, in a chatbot scenario, your question to the chatbot is the **Source** data, while the generated response is the **Target** data.

---

## Background: Cosine Similarity

A high cosine similarity indicates a stronger relationship between words or sentences. This can be seen mathematically as follows:

\[
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}
\]

Hence, two vectors with a large dot product are deemed to be closely related.

For example, if:
- \(\mathbf{a} = [1, 1, 1]\) (representing "나는 밥을 먹는다" / "I eat a meal")  
- \(\mathbf{b} = [1, 0, 1]\) (representing "나는 먹는다" / "I eat")  
- \(\mathbf{c} = [1, 0, 0]\) (representing "나는" / "I")

Then \(\mathbf{a} \cdot \mathbf{b} = 2\), whereas \(\mathbf{a} \cdot \mathbf{c} = 1\). Since \(\mathbf{a}\) and \(\mathbf{b}\) have a higher dot product, they are considered more closely related.

---

## Attention Mechanism(self-attention)

The **attention mechanism** is an interaction between the **encoder** and **decoder** that focuses on the most relevant parts of an input sequence, allowing the model to better understand the context and produce coherent outputs.

In Transformers, the attention mechanism is typically implemented as **self-attention**, using **Query**, **Key**, and **Value** vectors to capture the relationships within a sequence:

1. **Query (Q)**: Represents what the model is looking for at each position (token).
2. **Key (K)**: Represents the candidates from which information is retrieved.
3. **Value (V)**: Represents the actual information that can be accessed once a match between Q and K is established.

These vectors are used to compute similarities (via dot products). The similarity scores are passed through a softmax so that they sum to 1, then used as weights to aggregate the Value vectors. Consequently, each token gains an embedding enriched by the contextual information of all other tokens.

For instance, consider the Korean sentence “나는 배를 타서 배를 먹었다.” (“I boarded a boat and ate a pear” or “I boarded a ship and ate a stomach,” playing on the multiple meanings of “배”). By using attention, the model can distinguish between the different “배” tokens by learning their contextual relationships.

---

## Encoder and Decoder

A Transformer consists of:
- An **encoder** that converts the input (Source) sequence into high-dimensional vector representations.
- A **decoder** that receives these high-dimensional representations and generates an output (Target) sequence.

The attention mechanism captures the correlations between words in the input sequence and positions in the output sequence. This is particularly useful for tasks such as machine translation or summarization, where aligning words between input and output sequences is crucial.

---

## Positional Encoding

Transformers process input sequences in **parallel** rather than sequentially, making it necessary to inject **positional information** into the embeddings. Without positional encoding, the model would lose the notion of word order.

### Why Positional Encoding?
- RNNs inherently track sequence order through their recurrent connections.
- Transformers handle inputs in parallel, so they need additional encoding to represent the order of tokens.

### How It Works
Transformers use **sin** and **cos** functions to generate **positional encodings**. These values are added to the token embeddings, giving each position a unique signature that the model can learn to interpret.

1. **Consistency**: The same position in different batches should yield identical positional encodings.
2. **Bounded Values**: Using sinusoids keeps values within [-1, 1], avoiding extremely large magnitudes that could harm training.

Mathematically, for each token position \(\text{pos}\) and embedding dimension \(i\):

\[
\text{PE}(\text{pos}, i) = 
\begin{cases}
\sin\left(\text{pos} / 10000^{i/d_{\text{model}}}\right), & \text{if } i \text{ is even} \\
\cos\left(\text{pos} / 10000^{i/d_{\text{model}}}\right), & \text{if } i \text{ is odd}
\end{cases}
\]

where \(d_{\text{model}}\) is the dimensionality of the embeddings.

By summing (or concatenating) these positional encodings with the token embeddings, the model gains awareness of sequence order.

---

## Special Tokens

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/9fd6511d-05be-4cca-8e2b-50223fbd500c)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.362

Transformers often use special tokens (e.g., `[CLS]`, `[SEP]`, `[MASK]`) for tasks like denoting the start and end of sequences or masking certain inputs. This helps the model recognize where sequences begin or end, or to ignore certain parts of the input.

---

## Model Architecture

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/4a2179d7-df9f-4ab9-9ff3-d9ce1a02baac)
> Source: [*Attention Is All You Need*](https://arxiv.org/pdf/1706.03762)

The Transformer architecture is divided into:
1. **Encoder**: N stacked layers (blocks) each containing multi-head attention and a feed-forward (or convolution) network.
2. **Decoder**: N stacked layers, each with masked multi-head attention, encoder-decoder attention, and a feed-forward network.

### 1. Multi-Head Attention

Instead of performing a single attention function, Transformers use **multi-head attention**, running multiple attention operations in parallel. If the embedding dimension is \(D\) and the number of heads is \(h\), each head processes an embedding of dimension \(D/h\). After computing attention across all heads, the results are concatenated back to dimension \(D\).

- **Reason**: A single attention “head” might focus on a narrow aspect of the sequence. Multiple heads allow the model to capture different types of relationships (e.g., subject-object, adjective-noun) simultaneously.

### 2. Encoder

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/41299eac-b936-4e3c-ade8-ac94e6324962)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.362

Each **encoder block**:
1. Receives input embeddings (with positional encoding).
2. Performs **multi-head self-attention** on these embeddings:
   - **Query (Q) vectors**: Captures what we are looking for at each position.
   - **Key (K) vectors**: Represent possible matches.
   - **Value (V) vectors**: Actual information to be retrieved.
3. Uses a scaled dot product to compute attention scores:  
   \[
   \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V
   \]
   where \(d\) is the dimension of each head (\(D/h\)).
4. Passes the result through a **feed-forward** network (either a simple linear + ReLU or 1D convolution) and applies **add & layer normalization** to stabilize training.

### 3. Decoder

![image](https://github.com/chanyoung-shin/deeplearning-at-pytorch/assets/165111440/007b306d-7250-4b26-8f8f-f787dd7f7699)
> Source: *Deep Learning for Natural Language Processing and Computer Vision*, by Yoon Dae-hee, Kim Dong-hwa, et al., p.367

The **decoder**:
1. Takes target embeddings (with positional encoding) as input.
2. Has **masked multi-head self-attention** to ensure *causality*. This is crucial because, during training, we only want the model to attend to tokens up to (and not beyond) the current position.
   - E.g., if you are predicting the 3rd token, you cannot peek at the 4th token.
3. Uses **encoder-decoder attention**:
   - The *decoder’s* Query vectors come from the partially generated target embeddings.
   - The *encoder’s* output supplies Key and Value vectors.
4. Outputs the probability distribution over the next token in the target sequence.

### Masked Multi-Head Attention for Decoding

In tasks such as machine translation, the decoder uses the previously generated tokens to predict the next one. During training, we must prevent the decoder from seeing future tokens it is supposed to predict. Masking achieves this by setting future tokens to zero (or negative infinity in the attention scores) so the model cannot attend to them.

---

