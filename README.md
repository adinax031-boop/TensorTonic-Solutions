# TensorTonic Solutions

Welcome to my TensorTonic solutions repository!

Here you'll find my solutions to various machine learning and deep learning problems from [TensorTonic](https://tensortonic.com).

## What is TensorTonic?

TensorTonic is a platform where you can implement core algorithms of Machine Learning from scratch.

This repository contains my personal solutions to these problems, automatically synchronized from the platform.

<!-- tensortonic:start -->
# Adeena's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/adinax031.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Implement Adam Optimizer Step](https://www.tensortonic.com/problems/adam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vectorized Adam optimizer step in NumPy with first and second moments, bias correction, and elementwise parameter updates. |
| [Apply a Go Action and Resolve Captures](https://www.tensortonic.com/problems/alphago-l01-resolve-move?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply an already-legal Go action, resolve captures, and update the player, pass count, move count, and terminal status. |
| [Run Deterministic Neural-Guided MCTS](https://www.tensortonic.com/problems/alphago-l05-neural-guided-mcts?utm_source=github&utm_medium=community&utm_campaign=solutions) | Run deterministic AlphaGo Zero search over a finite two-player game tree using neural priors, values, PUCT, and backup. |
| [Apply One Policy-Value Head Training Step](https://www.tensortonic.com/problems/alphago-l05-policy-value-training-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Update linear policy and value heads in PyTorch from fixed features, search-policy targets, and bounded outcome targets. |
| [Compute AUC (Area Under ROC)](https://www.tensortonic.com/problems/auc?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate binary-classification ROC AUC from false-positive and true-positive rates using trapezoidal integration. |
| [Gradient-Check an Autodiff Graph](https://www.tensortonic.com/problems/autograd-l05-autodiff-gradient-check?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compare reverse-mode leaf gradients with independent forward finite differences across a scalar computation graph. |
| [Run Reverse-Mode Autodiff](https://www.tensortonic.com/problems/autograd-l05-reverse-mode-autodiff?utm_source=github&utm_medium=community&utm_campaign=solutions) | Run reverse-mode autodiff over a scalar tree containing leaves and add, multiply, or tanh operations. |
| [Accumulate Shared-Path Gradients](https://www.tensortonic.com/problems/autograd-l06-shared-path-gradient-accumulation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Accumulate Shared-Path Gradients, and return one accumulated gradient for every reachable leaf ID. |
| [Train a Tiny Micrograd MLP](https://www.tensortonic.com/problems/autograd-l08-train-tiny-micrograd-mlp?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train a supplied scalar-output MLP with manual reverse-mode differentiation and deterministic gradient descent. |
| [Baseline Predictor](https://www.tensortonic.com/problems/baseline-predictor?utm_source=github&utm_medium=community&utm_campaign=solutions) | Predict collaborative-filtering ratings from the global mean plus user and item rating biases. |
| [Implement BM25 Ranking Score](https://www.tensortonic.com/problems/bm25?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement BM25 document ranking with term frequency saturation, inverse document frequency, and length normalization. |
| [Causal Grouped-Query Attention](https://www.tensortonic.com/problems/cs336-l03-causal-grouped-query-attention?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute causal scaled dot-product attention in which each contiguous group of query heads shares one key/value head. |
| [Masked Triton GELU Kernel](https://www.tensortonic.com/problems/cs336-l06-triton-masked-gelu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement masked tanh-approximate GELU in Triton for contiguous CUDA tensors, partial final blocks, and multiple dtypes. |
| [Choose a Topology-Aware Parallel Plan](https://www.tensortonic.com/problems/cs336-l08-topology-aware-parallel-plan?utm_source=github&utm_medium=community&utm_campaign=solutions) | Choose the best feasible data, tensor, pipeline, and context parallel degrees under GPU, memory, batch, sequence, and node constraints. |
| [Fit a Data Power Law with a Noise Floor](https://www.tensortonic.com/problems/cs336-l09-fit-data-power-law?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit a positive-decay data scaling law over supplied irreducible-loss candidates and predict loss at target data sizes. |
| [Decode Attention with a KV Cache](https://www.tensortonic.com/problems/cs336-l10-kv-cache-decode-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Append one key and value position to a KV cache and compute grouped-query attention for the next token. |
| [Fit Elo Ratings from Pairwise Votes](https://www.tensortonic.com/problems/cs336-l12-pairwise-elo-fit?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit deterministic centered Elo ratings from sparse pairwise outcomes and report comparison-graph connectivity. |
| [Route Cache-Aware Prefill Requests](https://www.tensortonic.com/problems/cs336-l18-cache-aware-prefill-routing?utm_source=github&utm_medium=community&utm_campaign=solutions) | Route prefill requests by arrival order using cache reuse and queued work to select among independent workers. |
| [Tiny U-Net Forward Pass](https://www.tensortonic.com/problems/diffusion-l03-tiny-unet-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a time-conditioned U-Net from scratch with residual blocks, downsampling, upsampling and skip connections. |
| [Frechet Distance Between Feature Sets](https://www.tensortonic.com/problems/diffusion-l07-frechet-distance?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the Frechet distance between Gaussian fits of two feature sets, the math behind FID, with a stable matrix square root. |
| [Toy DDPM Sampler](https://www.tensortonic.com/problems/diffusion-l07-toy-ddpm-sampler?utm_source=github&utm_medium=community&utm_campaign=solutions) | Capstone: run a full DDPM reverse loop with a tiny time-conditioned MLP, predicted-x0 clipping and the posterior mean and variance. |
| [Toy Diffusion Training Step](https://www.tensortonic.com/problems/diffusion-l07-toy-diffusion-training-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Run one full DDPM training step on 2-D toy data: noising, a tiny time-conditioned MLP, the noise loss, global-norm clipping and SGD. |
| [Compute Entropy for a Node](https://www.tensortonic.com/problems/entropy-node?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute decision-tree node entropy from class labels using empirical class probabilities and base-two logarithms. |
| [ETL Schema Validation](https://www.tensortonic.com/problems/etl-schema-validation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Validate ETL records against required field names and data types, reporting rows that violate the schema. |
| [Expected Value (Discrete Distribution)](https://www.tensortonic.com/problems/expected-value-discrete?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the expected value of a discrete distribution from matched outcomes and normalized probabilities. |
| [Gaussian Naive Bayes](https://www.tensortonic.com/problems/gaussian-naive-bayes?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit Gaussian Naive Bayes class statistics and predict labels from priors and feature likelihoods. |
| [Compute Gini Impurity for a Split](https://www.tensortonic.com/problems/gini-impurity?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute weighted Gini impurity for a candidate decision-tree split from the class labels on both sides. |
| [Gradient Clipping (Global Norm)](https://www.tensortonic.com/problems/gradient-clipping?utm_source=github&utm_medium=community&utm_campaign=solutions) | Clip a NumPy gradient array by its global L2 norm while preserving direction when scaling is required. |
| [Implement Gradient Descent for a 1D Quadratic](https://www.tensortonic.com/problems/gradient-descent-quadratic?utm_source=github&utm_medium=community&utm_campaign=solutions) | Optimize a one-dimensional quadratic with iterative gradient descent and return the parameter trajectory. |
| [Impute Missing Values (mean/median)](https://www.tensortonic.com/problems/impute-missing?utm_source=github&utm_medium=community&utm_campaign=solutions) | Impute missing numeric values column-wise with either the mean or median while leaving observed values unchanged. |
| [Implement InfoNCE Loss](https://www.tensortonic.com/problems/info-nce-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute InfoNCE contrastive loss from query and key embeddings using temperature-scaled similarities. |
| [Beam Search Step](https://www.tensortonic.com/problems/jax-l08-beam-search-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Write one beam search step in JAX that adds log probs, takes the top beams over all candidates and reorders histories and caches. |
| [Speculative Decoding Acceptance](https://www.tensortonic.com/problems/jax-l08-speculative-decoding-acceptance?utm_source=github&utm_medium=community&utm_campaign=solutions) | Accept or reject draft tokens in speculative decoding with JAX and sample the correction token from the residual distribution. |
| [Ring All-Reduce with ppermute](https://www.tensortonic.com/problems/jax-l09-ring-all-reduce?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ring all-reduce in JAX as reduce-scatter then all-gather with lax.ppermute inside shard\_map, matching psum exactly on 8 devices. |
| [K-Fold Split (Indices Only)](https://www.tensortonic.com/problems/kfold-split?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate deterministic K-fold train and validation index splits that use every sample exactly once for validation. |
| [Logistic Regression Training Loop](https://www.tensortonic.com/problems/logistic-regression-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train binary logistic regression in NumPy using sigmoid probabilities, gradient descent, and learned weight and bias parameters. |
| [Matrix Transpose](https://www.tensortonic.com/problems/matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in NumPy without built-in transpose helpers, preserving rectangular shapes and the original input. |
| [Compute Mean Average Precision (mAP)](https://www.tensortonic.com/problems/mean-average-precision?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute mean average precision across ranked retrieval results from per-query relevance labels. |
| [Monitoring Metrics Selection](https://www.tensortonic.com/problems/monitoring-metrics-selection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the required monitoring metrics for classification, regression, or ranking prediction results. |
| [Pad Sequences](https://www.tensortonic.com/problems/pad-sequences?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pad or truncate variable-length token ID sequences in NumPy with configurable maximum length and padding values. |
| [Percentiles / Quantiles](https://www.tensortonic.com/problems/percentiles?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate requested percentiles from numeric data using the interpolation rule specified by the problem. |
| [Tabular Q-Learning (Single Update)](https://www.tensortonic.com/problems/q-learning-update?utm_source=github&utm_medium=community&utm_campaign=solutions) | Perform one tabular Q-learning update from reward, discount, learning rate, and the best next-state value. |
| [Recalibrate After Negative Downsampling](https://www.tensortonic.com/problems/recalibrate-after-downsampling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Correct model scores for the class prior shift introduced by keeping only a fraction of the negative examples during training. |
| [Compute ROC Curve from Scores](https://www.tensortonic.com/problems/roc-curve?utm_source=github&utm_medium=community&utm_campaign=solutions) | Construct ROC curve thresholds with corresponding true-positive and false-positive rates from binary scores. |
| [ROI Pooling](https://www.tensortonic.com/problems/roi-pooling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pool variable-size regions of interest into fixed spatial output grids using per-bin maximum values. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [Dropout (Inverted Scaling)](https://www.tensortonic.com/problems/triton-dropout?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement inverted dropout in Triton with a supplied mask, register scaling, and tail-safe tiled memory access. |
| [GELU](https://www.tensortonic.com/problems/triton-gelu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement exact GELU activation in Triton with device error-function math and masked contiguous tiles. |
| [L2 Vector Norm](https://www.tensortonic.com/problems/triton-l2-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a Triton L2 vector norm with tiled sum-of-squares reduction, atomic accumulation, and masked tail lanes. |
| [LayerNorm Backward](https://www.tensortonic.com/problems/triton-layernorm-backward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement LayerNorm backward in Triton with row-wise statistics and atomic gradients for scale and bias. |
| [Vector Max Reduction](https://www.tensortonic.com/problems/triton-max?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a vector maximum with one Triton reduction program and masked tail lanes that cannot win comparisons. |
| [ReLU](https://www.tensortonic.com/problems/triton-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement ReLU activation in Triton with contiguous program tiles, branch-free rectification, and masked tails. |
| [Split-K Matmul](https://www.tensortonic.com/problems/triton-split-k-matmul?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement split-K matrix multiplication in Triton with parallel reduction slices, atomic output accumulation, and tail masks. |
| [Vector Sum Reduction](https://www.tensortonic.com/problems/triton-sum?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement tiled vector sum reduction in Triton with register partials, atomic accumulation, and masked tail lanes. |
| [Vectorized Vector Add](https://www.tensortonic.com/problems/triton-vectorized-load?utm_source=github&utm_medium=community&utm_campaign=solutions) | Practice vectorized loads in Triton by adding contiguous groups of four float32 values and handling an incomplete final tile safely. |
| [Xavier Initialization](https://www.tensortonic.com/problems/xavier-initialization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Scale raw weights into the Xavier uniform range using a bound derived from fan-in and fan-out. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/adinax031?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
