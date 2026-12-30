---
layout: post
title: How does a small Transformer learn to reverse a string?
description: I train a Transfomer from scratch to predict the string reversal task. The model learns to leak positional information into the residual stream and performs the positional lookup in the MLP layer.
status: Work in progress
topic: Interpretability, positional encodings
published: false
math: true
---
	## What is string reversal?
For some time I have been playing around with this string reversal task where the inputs look like this:
```
abcd=dcba
```
The task is to predict the reversed string `dcba` given the the input string `abcd`. The network learns to predict this for arbitrary input strings.

It seems trivial but to be able to generalise this task, the network needs to learn the following attention pattern in one of his attention heads: 

![](/assets/images/reversal_diagonal.png)

In particular, the output token `=` has to attend to the input token `d`, output token `d` has to attend to input token `c` and so on. This forms an anti-diagonal shape in the attention head scores matrix.

### Is this anti-diagonal necessary to solve the task for arbitrary Transformer model?
The attention module is the only Transformer component that allows information from other tokens to mix. This task heavily depends on previous tokens. The model cannot solve it without looking to the past at exactly these tokens. In reality, the transformer could split the pattern between multiple heads and layers, however, there must exist a subset of heads that together compose this exact pattern. Since the information about the next token flows strictly from the past tokens highlighted in the image above. 

## Motivation

I find this anti-diagonal pattern quite fascinating. In my previous work[^1], I observed that pre-trained models possess a limited capability to represent this pattern and solve the reversal task. Intuitively, it is because this anti-diagonal attention pattern cannot be natively modelled by RoPE. However, this means that the model is able to process positional information that is beyond RoPE. I posit that absolute positional information must leak into the residual stream and flow into the MLP layers which solve the positional task to be able to form the anti-diagonal pattern in a following attention layer. I'm interested in analyzing the exact mechanisms of the leakage and the dynamics in the MLP layer and trying to transfer that to general pre-trained LLMs and see if we can detect similar mechanisms also there.

In the next part we will be training a model from scratch to do this task and analyzing it's weights.
## Methodology
I train a *Qwen3* type of Transformer architecture across multiple hyperparameter settings: `d_model = {128}, num_heads = {1, 2}, n_layers = {1, 2}` and training sequence length `N = {10, 100, 200}`. For the copy task, he input sequences are of the following form:

```
[BOS][char_1][char_2]...[char_N][SEP][char_1][char_2]...[char_N][EOS]
```
For the reversal task, the input sequences are the following:
```
[BOS][char_1][char_2]...[char_N][SEP][char_N]...[char_2][char_1][EOS]
```

The sequences start with a BOS token, followed by N character tokens, a separator token `[SEP]`, followed by the same exact sequence of character tokens, either in the original order for the *copy task* or in the reversed order for the *reversal task*. 

I initialize the vocabulary with 256 unique character tokens. For a single training run, the sequence length $$N$$ is fixed. We sample a random subset of characters from the vocabulary. These are used as the alphabet for the sequence. The size of the subset is uniformly sampled from $$[1, seq\_len]$$ . I constrain the alphabet size to make sure there are characters that repeat in the input sequence. This makes the task harder because the network needs to learn to disambiguate between the identical tokens at different positions. I train these models using AdamW until for a maximum of 80 000 steps. (See more details on hyperparameters in the code.)

## Results
### Do any of the architectural hyperparameters (`d_model`, `num_heads`, `n_layers`, training sequence length `N`) affect how well the model can fit the training data?

![](/assets/images/alphabet_accuracy.png)

I compare the in-distribution accuracy scores on unseen samples across different architecture hyperparameters and alphabet sizes. For the copy tasks, even the 1-layer model with a single head fits the task easily. For reversal, it seems that 2 Transformer layers are necessary to even the even fit the tasks. 1-layer models struggle and stay barely above random guessing. While the 2-layer models fit perfectly no matter the other hyperparameters.

![](/assets/images/heads_grid.png)

All of the trained models copy models and all the 2-layer reversal models fit the expected diagonal (copy) or anti-diagonal (reversal) attention pattern. 

Regarding the architectural hyperparameters, interestingly, at least a 2-layer network is necessary to fit the reversal task. It is sufficient to have a 1-layer network for the copying task. It seems that the number of attention heads is not a differentiating factor.

### Does absolute positional information leak into the residual stream? Is absolute position decodable from the residual stream?
#### Probing experiments
I train an array of linear classifier probes (multinomial logistic regression) on various layers and components to predict the absolute position of the current token. I do this an all the 2-layer models with hidden dimension 128, across all the training sequence lengths (`N = {10, 100, 200}`), all of them have 100% accuracy on unseen in-distribution sequences. Below you can see the results:

![](/assets/images/abs_contrast.png)

Absolute position is decodable from the model trained on the copy task initially but it sharply decreases for larger training lengths (`N = 100, N = 200`). This might mean that we are not really decoding absolute position but only something that correlates with it at `N = 10`.

On the other hand, the models trained on the reversal task exhibit close to 80% top-1 accuracy for all models and training lengths. Notably, you can observe that the decodability of absolute position sharply decreases at the L1 MLP component for all the models. This raises questions about the function of the L1 MLP component which is addressed below in the next research question.

#### What positional information do learned attention heads depend on?

Inspired by [^2], we measure absolute-position leakage in attention pre-softmax scores as the following:
$$\Delta R^2 = R^2_{\text{full}} - R^2_{\text{base}}$$
Where $$R^2_{\text{base}}$$ is saturated relative-offset baseline. The baseline is a linear model predicting $$ℓ_{ij}=f(i−j)+ε$$ with $$f$$ fit as one free parameter per distinct value of $$i−j$$. The full model adds mean-centered $$i$$ and $$j$$ as continuous predictors. We compute the leakage metric on the layer 2 heads of all copy and reversal models. Values are the maximum over final-layer heads; permutation p-values (500 resamples) in parentheses. Below you can see the results:

| $$N$$ |  copy, 1 head | copy, 2 heads |  reversal, 1 head | reversal, 2 heads |
| --: | ------------: | ------------: | ----------------: | ----------------: |
|  10 | 0.0033 (.052) | 0.0017 (.006) | **0.0620** (.002) | **0.0473** (.002) |
| 100 | 0.0000 (.020) | 0.0001 (.002) | **0.0035** (.002) | **0.0099** (.002) |
| 200 | 0.0000 (.862) | 0.0000 (.305) | **0.0042** (.002) | **0.0051** (.002) |

Based on the probing experiments and the aboslute-position leakage measurements,  we observe significant differences between the models trained for the copy task and the models trained for the reversal task. For the reversal tasks, we are able to decode absolute position (linearly) from the residual stream at least at 80% accuracy across all models, at the same time, we see significant differences in the absolute-position leakage scores. Therefore, I conclude that the reversal task necessitates the leakage of absolute positional information into the residual stream.
### Does the reversal model use RoPE at all? Can a model trained with NoPE only achieve the same performance or learn the same mechanism?

For the trained transformer weights, I perform a frequency-selective ablation of RoPE at inference time by disabling rotary embeddings on low-frequency channel pairs below a specific frequency threshold (setting $$\theta_i=0$$, which reduces the rotation matrix $$R_{\theta, m}$$​ to the identity matrix for those dimensions)."

Additionally, I train alternative architectures for the same reversal task using the same set of hyperparameters: hyperparameter settings: `d_model = {128}, num_heads = {1, 2}, n_layers = {1, 2}, N = {10, 100, 200}` using the same Qwen3 architecture but without RoPE, only utilizing positional information emerging out of the causal mask (NoPE). 

![](/assets/images/rope_conditions%202.png)

Results from the first experiment can be seen above: **1.** There exists a threshold per each model which we determine empirically, such that disabling the rotation on the channel pairs below the threshold preserves full performance (left). This suggests the network utilizes only a specific number of top frequencies, empirical evidence suggest that this number increases with increasing input sequence length **2.**  Disabling rotation only on the single fastest frequency seems to degrade performance drastically across all models, suggesting that this is a crucial part of the learned network. **3.** Disabling rotation on all frequencies (no RoPE information at all) degrades the model to near chance accuracy.

For the second experiment, I train the models only using NoPE:

![](/assets/images/curves_nope_vs_rope.png)

 Only the architecture with 2 layers and 2 heads manage to converge. However, while the NoPE model fits the training distribution, its training dynamics are vastly different, where NoPE model takes 16x more training steps to converge and exhibits substantially larger gradient norms which partially decrease only later in training.

![](/assets/images/alphabet_profile.png)

Interestingly, I observe that NoPE has problems with lower alphabet sizes (determines number of unique available symbols and causes the symbols to repeat more often). Even though alphabet size is sampled uniformly during training for each training sample.

Additionally, inspecting the learned attention patterns yields notable differences between the NoPE (left) and RoPE (right) models:
![](/assets/images/pair_L1h0_N100_A2_bare.png)

Particularly, RoPE is able to learn a much more precise representation of the reversal pattern, while NoPE only learns to locate the correct previous token only approximatively by -/+ 10 tokens. I compute the exact metric $$band_{\omega}$$ that measures how much attention scores (post-softmax) are allocated to the reference reversal pattern, where $$\omega$$ determines the width of the pattern. 

<details>
<summary markdown="span">Exact definition of $$band_{\omega}$$</summary>


$$ c \;=\; \operatorname*{mode}_{i\in\mathcal{R}}\,(i+\hat{j}) $$
$$ \mathrm{band}_w \;=\; \frac{1}{\vert \mathcal{R}\vert }

</details>

  \sum_{i\in\mathcal{R}} \;\sum_{\substack{j=0 \\ \vert \,j-(c-i)\,\vert \le w}}^{L-1} A_{ij}. $$
>where $$\mathcal{R}$$ is the set of output tokens of the reversed sequence excluding control tokens `[SEP]` and `[EOS]`. The reversal attention pattern must satisfy that for each query $$i \in \mathcal{R}$$ and the $$\hat{j} = argmax_{j}{(A_{ij})}$$ where $$\hat{j}$$ is the key index with the largest attention score for that particular query $$i$$,then the sum $$i + \hat{j} = c$$ must be fixed and equal to some constant $$c$$. Above, we compute it by taking the mode, the most common value of $$i + \hat{j}$$  per each $$i \in \mathcal{R}$$ in the attention score matrices produced by the specific model ($$A_{ij}$$). We use this estimated constant to define a boolean mask of the reversal pattern using the predicate: $$j-(c-i) = 0$$, where $$i, j$$ are rows and columns (queries and keys) of the attention score matrix ($$A_{ij}$$). 
>
>$$band_{\omega}$$ then measures how much of attention scores is allocated to this reversal pattern defined by the above relationship. The $$\omega$$ parameter allows us to quantify how much attention score is attributed also to the surrounding tokens, with $$\omega = 0$$ we reproduce the exact reversal reference pattern, with $$\omega = 1$$ we measure how much attention score is attributed also to the directly neighbouring tokens (left and right of the correct). This parameter could also be called *band* or *width* and will help us quantify how precise are the positional mechanisms learned by RoPE and NoPE reversal models. 

| PE   |   N | head |        ±0 |    ±1 |        ±2 |    ±3 |    ±4 |        ±5 |   ±10 |
| :--- | --: | :--- | --------: | ----: | --------: | ----: | ----: | --------: | ----: |
| RoPE | 100 | L1h1 | **0.750** | 0.871 |     0.876 | 0.876 | 0.877 |     0.877 | 0.881 |
| RoPE | 200 | L1h1 | **0.773** | 0.844 |     0.852 | 0.853 | 0.855 |     0.859 | 0.870 |
| NoPE | 100 | L1h0 |     0.188 | 0.520 | **0.754** | 0.878 | 0.933 |     0.954 | 0.962 |
| NoPE | 200 | L1h0 |     0.093 | 0.257 |     0.401 | 0.529 | 0.640 | **0.731** | 0.953 |
In the above table, you can observe that the RoPE-based models learn to pinpoint the correct token much more sharply, attributing 0.75-0.77 (per query) of post-softmax attention scores to the correct (reversal pattern) token, while the NoPE-based models struggle, cannot differentiate between neighbouring tokens, NoPE models reach a similar score to RoPE $$band_0$$ only at band 2 (`N=100`) and band 5 (`N=200`).

This suggests why accuracy collapses for NoPE models on small alphabet sizes, when symbols repeat in a short succession, NoPE model is not able to differentiate between their positions. 

Based on these experiments, I argue that RoPE is crucial for the model to learn a robust reversal mechanism.
### S


[^1]: [Attend or Perish: Benchmarking Attention on Algorithmic Reasoning](https://aclanthology.org/2026.blackboxnlp-1.41.pdf) (Spiegel et al., 2026) 
[^2]: [Where does Absolute Position come from in decoder-only Transformers?](https://arxiv.org/abs/2606.06160)(Ruscio et al., 2026)

