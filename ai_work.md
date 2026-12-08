# LLM & Generative AI Interview Encyclopedia

1,150 question-and-answer entries: 690 core conceptual, coding, debugging and design questions; 450 numerical practice variants across 30 calculation families; 10 additional questions based on public interview themes. These are original study answers, not a verified internal company question bank. Numerical variants deliberately repeat methods with different inputs. Code-oriented answers describe solution approaches; not all include executable code. No guarantee of exhaustive coverage or interview success.

## Contents
- 01 — Python, NumPy and PyTorch foundations (25 questions)
- 02 — Linear algebra, probability and optimization (25 questions)
- 03 — Machine learning, deep learning and NLP (25 questions)
- 04 — Transformers and attention architecture (25 questions)
- 05 — Tokenization, generation and pretraining (25 questions)
- 06 — Dataset engineering, SFT and training pipelines (25 questions)
- 07 — PEFT, LoRA, QLoRA and efficient adaptation (25 questions)
- 08 — Reinforcement learning and policy gradients (25 questions)
- 09 — Reward modeling and RLHF/PPO (25 questions)
- 10 — DPO and offline preference optimization (25 questions)
- 11 — GRPO, RLVR and reasoning models (25 questions)
- 12 — Knowledge distillation and compression (25 questions)
- 13 — LLM evaluation, benchmarking and research methodology (25 questions)
- 14 — Distributed training and GPU communication (25 questions)
- 15 — GPU architecture, CUDA, Triton and profiling (25 questions)
- 16 — Numerical precision and quantization (25 questions)
- 17 — LLM inference, scheduling and memory (25 questions)
- 18 — Production APIs, reliability, deployment and LLMOps (25 questions)
- 19 — Performance metrics, capacity and cost engineering (25 questions)
- 20 — RAG, vector search and enterprise GenAI (25 questions)
- 21 — Agents, tool calling, safety and security (25 questions)
- 22 — Senior system design and production troubleshooting (25 questions)
- 23 — Practical implementation and code-review questions (25 questions)
- 24 — Research ownership, project defense and consulting interviews (25 questions)
- Expanded — Cloud and enterprise architecture (10 questions)
- Expanded — MLOps and lifecycle management (10 questions)
- Expanded — Privacy, security and responsible AI (10 questions)
- Expanded — API and application engineering (10 questions)
- Expanded — Advanced RAG and retrieval (10 questions)
- Expanded — Architecture and training stability (10 questions)
- Expanded — Hands-on debugging and PyTorch (10 questions)
- Expanded — Senior behavioral and project defense (10 questions)
- Expanded — Hiring manager, role scope and compensation (10 questions)
- 25 — Worked numerical drills: Cross-entropy (15 questions)
- 26 — Worked numerical drills: Perplexity (15 questions)
- 27 — Worked numerical drills: Softmax (15 questions)
- 28 — Worked numerical drills: Cross-entropy gradient (15 questions)
- 29 — Worked numerical drills: LoRA parameters (15 questions)
- 30 — Worked numerical drills: LoRA scaling (15 questions)
- 31 — Worked numerical drills: Gradient accumulation (15 questions)
- 32 — Worked numerical drills: Optimizer updates (15 questions)
- 33 — Worked numerical drills: Reward model loss (15 questions)
- 34 — Worked numerical drills: DPO loss (15 questions)
- 35 — Worked numerical drills: PPO positive advantage (15 questions)
- 36 — Worked numerical drills: PPO negative advantage (15 questions)
- 37 — Worked numerical drills: Discounted returns (15 questions)
- 38 — Worked numerical drills: TD error (15 questions)
- 39 — Worked numerical drills: GRPO group advantages (15 questions)
- 40 — Worked numerical drills: Distillation temperature (15 questions)
- 41 — Worked numerical drills: BF16 weight storage (15 questions)
- 42 — Worked numerical drills: INT4 weight storage (15 questions)
- 43 — Worked numerical drills: Full training memory (15 questions)
- 44 — Worked numerical drills: Ideal sharding (15 questions)
- 45 — Worked numerical drills: KV cache (15 questions)
- 46 — Worked numerical drills: GQA savings (15 questions)
- 47 — Worked numerical drills: Training FLOPs (15 questions)
- 48 — Worked numerical drills: Roofline (15 questions)
- 49 — Worked numerical drills: Pass@k (15 questions)
- 50 — Worked numerical drills: Precision and recall (15 questions)
- 51 — Worked numerical drills: Serving capacity (15 questions)
- 52 — Worked numerical drills: Serving cost (15 questions)
- 53 — Worked numerical drills: Little’s law (15 questions)
- 54 — Worked numerical drills: End-to-end decode latency (15 questions)
- 55 — Public interview themes: Accenture and enterprise AI (10 questions)

## 01 — Python, NumPy and PyTorch foundations

**Q1. What is the difference between a Python list and a NumPy array?**

A list stores references to arbitrary objects; an ndarray normally stores homogeneous fixed-width elements in a strided buffer. Arrays enable vectorized numeric kernels and often use less memory.


**Q2. What is tensor broadcasting?**

Dimensions are aligned from the right; each aligned size must match or be one. The singleton dimension is logically expanded, often without allocating a full repeated array.


**Q3. What is a tensor stride?**

The number of storage elements skipped when moving one position along a dimension. Transposing often changes strides without copying storage.


**Q4. When does reshape allocate memory?**

It returns a view when the target layout can be represented with compatible strides; otherwise it may copy. Use view when a view is mandatory and contiguous when needed.


**Q5. What is the difference between torch.cat and torch.stack?**

cat joins existing dimensions; stack introduces a new dimension before joining equally shaped tensors.


**Q6. What is autograd?**

PyTorch records differentiable operations in a dynamic graph and computes gradients by reverse-mode automatic differentiation using the chain rule.


**Q7. Why does PyTorch accumulate gradients?**

Backward adds contributions to leaf .grad buffers, which supports accumulation across losses or microbatches. Clear them before a new optimizer update.


**Q8. What is a leaf tensor?**

A tensor not produced by a tracked operation, typically a trainable parameter. Its gradient is stored by default when requires_grad is true.


**Q9. What does detach do?**

It returns a tensor sharing underlying storage but disconnected from the current autograd graph. In-place mutations can still affect the original storage.


**Q10. What is the difference between no_grad and inference_mode?**

Both disable gradient recording; inference_mode additionally removes certain autograd bookkeeping and imposes stronger restrictions on tensors used later in autograd.


**Q11. Does model.eval disable gradients?**

No. It changes behaviors such as dropout and batch normalization. Use no_grad or inference_mode separately for inference.


**Q12. Why use nn.ModuleList instead of a plain Python list?**

ModuleList registers submodules so parameters appear in state_dict, device transfers and optimizer parameter discovery.


**Q13. What is a state_dict?**

A mapping of module parameters and persistent buffers, or optimizer state. Saving it with configuration is more portable than pickling entire model objects.


**Q14. What is a forward hook?**

A callback invoked around a module forward pass, useful for inspecting activations. Remove hooks after use and avoid storing graph-connected tensors unintentionally.


**Q15. What causes CUDA out-of-memory after several training iterations?**

Common causes include retaining computation graphs in metric lists, growing tensors, varying sequence lengths and allocator fragmentation. Inspect allocated versus reserved memory.


**Q16. Why is a CPU-to-GPU copy sometimes slow?**

Transfers traverse a limited-bandwidth link and can synchronize execution. Pinned host memory and asynchronous copies can improve overlap when the pipeline supports it.


**Q17. What does non_blocking=True guarantee?**

It requests an asynchronous transfer where supported; it does not guarantee useful overlap. Stream dependencies, pinned memory and hardware matter.


**Q18. Why use a DataLoader with multiple workers?**

Workers can overlap CPU preprocessing and I/O with training. Too many workers can exhaust host memory or create contention; benchmark the end-to-end pipeline.


**Q19. Why avoid calling item() in every GPU iteration?**

It converts a device scalar into a host value and may synchronize pending GPU work, reducing overlap.


**Q20. What is torch.compile?**

A graph-capture and compilation path that can fuse operations and optimize execution. Dynamic shapes, graph breaks and compilation overhead can reduce benefits.


**Q21. How do you test a custom tensor operation?**

Compare forward outputs and gradients against a reference across shapes, dtypes, devices, edge cases and numerical tolerances.


**Q22. What is a Python generator useful for in ML?**

It yields data lazily, reducing peak memory and supporting streaming. It may be one-shot, so handle re-iteration and checkpointing explicitly.


**Q23. What is the difference between a process and a thread?**

Processes have separate address spaces; threads share process memory. CPU-bound Python threads may be limited by the GIL, while native kernels can release it.


**Q24. Why pin dependency versions?**

It limits behavioral drift and helps reproduce runs. Also record the model revision, data hash, driver, container digest and hardware.


**Q25. How do you avoid unsafe model deserialization?**

Prefer trusted artifacts and safe tensor formats, verify hashes and avoid executing arbitrary remote code or loading untrusted pickle files.


## 02 — Linear algebra, probability and optimization

**Q26. What is a dot product?**

The sum of pairwise element products, measuring alignment scaled by vector magnitudes. For normalized vectors it equals cosine similarity.


**Q27. What is matrix rank?**

The dimension of its column or row space. A low-rank update restricts changes to a smaller-dimensional subspace.


**Q28. What is SVD?**

A factorization A = U Σ Vᵀ into orthonormal singular vectors and nonnegative singular values. Truncation gives a best low-rank approximation under Frobenius or spectral norm.


**Q29. What is the difference between a norm and a distance?**

A norm measures vector magnitude; a norm-induced distance measures the magnitude of the difference between vectors.


**Q30. What is a Jacobian?**

A matrix of first derivatives of a vector-valued function. Backpropagation computes vector-Jacobian products without explicitly materializing the full matrix.


**Q31. What is a Hessian?**

The matrix of second derivatives of a scalar objective. Its local curvature can indicate sensitive directions, but computing it for LLMs is usually impractical.


**Q32. What is conditional probability?**

P(A given B) = P(A and B)/P(B), assuming P(B)>0. Autoregressive models factor joint probability into conditional token probabilities.


**Q33. What is expectation?**

A probability-weighted average over possible outcomes. Monte Carlo estimates expectations with samples when exact summation is infeasible.


**Q34. What is variance?**

E[(X−E[X])²], measuring dispersion. High variance can make a gradient estimate noisy and slow convergence.


**Q35. What is maximum likelihood estimation?**

Choose parameters maximizing the probability of observed data, equivalently minimizing negative log-likelihood when probabilities are positive.


**Q36. What is entropy?**

H(p)=−Σ p log p, measuring uncertainty. It is maximal for a uniform distribution over a fixed finite support.


**Q37. What is cross-entropy?**

H(p,q)=−Σ p log q. For one-hot targets it is the negative log probability of the correct class.


**Q38. What is KL divergence?**

D_KL(p||q)=Σ p log(p/q). It is nonnegative, asymmetric and not a metric; it becomes infinite if q assigns zero probability where p is positive.


**Q39. How do cross-entropy and KL relate?**

H(p,q)=H(p)+D_KL(p||q). With fixed targets, minimizing cross-entropy minimizes forward KL.


**Q40. Why subtract the maximum before softmax?**

Adding a common constant to logits leaves softmax unchanged. Subtracting the maximum prevents overflow in exp while preserving ratios.


**Q41. What is the gradient of softmax cross-entropy?**

For logits z and target distribution y, the gradient is softmax(z)−y, assuming a single example and a normalized target distribution.


**Q42. What is SGD?**

An iterative optimizer using stochastic gradient estimates: θ ← θ−ηg. Mini-batches trade computation against gradient variance.


**Q43. How does momentum help?**

It accumulates a smoothed direction across updates, which can damp oscillations and accelerate progress along persistent gradient directions.


**Q44. What is Adam?**

An optimizer tracking exponential moving averages of gradients and squared gradients, with bias correction and coordinate-wise scaling.


**Q45. What makes AdamW different from Adam with L2 regularization?**

AdamW decouples parameter decay from the adaptive gradient update. L2 added to the gradient is itself rescaled by the optimizer.


**Q46. Why use learning-rate warm-up?**

It limits early update magnitudes while optimizer moments and activations stabilize. The necessary duration depends on model, data and batch size.


**Q47. What is gradient clipping?**

Rescale gradients if their norm exceeds a threshold. It limits large updates but does not fix bad data or invalid numerical operations.


**Q48. What is overfitting?**

Learning patterns specific to training data that do not generalize. Monitor held-out metrics and use appropriate regularization or data improvements.


**Q49. What is bias–variance trade-off?**

Simpler estimators may have systematic error; more flexible ones may be sensitive to sampling noise. The balance depends on the data and task.


**Q50. What is a confidence interval?**

An interval procedure designed to contain the target parameter at a stated frequency across repeated sampling under assumptions. It is not automatically a posterior probability for a realized interval.


## 03 — Machine learning, deep learning and NLP

**Q51. What distinguishes supervised, unsupervised and reinforcement learning?**

Supervised learning uses targets, unsupervised learning discovers structure without explicit targets, and RL optimizes behavior from rewards over interactions.


**Q52. What is the difference between classification and regression?**

Classification predicts discrete categories or their probabilities; regression predicts continuous values.


**Q53. What is logistic regression?**

A linear log-odds model for binary classification, trained using likelihood or cross-entropy. A sigmoid maps the score to probability.


**Q54. What is PCA?**

Principal component analysis finds orthogonal directions of maximum variance. Center data, fit on training data only and project using learned components.


**Q55. What is feature scaling?**

Transforming feature ranges or distributions to improve optimization or distance comparability. Fit transformation statistics on training data only.


**Q56. What is a confusion matrix?**

Counts of predicted versus actual classes, from which precision, recall, specificity and other classification metrics can be calculated.


**Q57. What is precision versus recall?**

Precision is TP/(TP+FP); recall is TP/(TP+FN). Precision measures reliability of positive predictions; recall measures coverage of actual positives.


**Q58. What is F1?**

The harmonic mean of precision and recall, 2PR/(P+R). It ignores true negatives and should not be the only metric for imbalanced applications.


**Q59. Why can accuracy mislead on imbalanced data?**

Predicting the majority class can score highly while missing rare but important events. Inspect class-specific recall, precision and costs.


**Q60. What is ROC-AUC?**

The probability a random positive receives a higher score than a random negative, with ties handled appropriately. PR-AUC may be more informative for rare positives.


**Q61. What is data leakage?**

Using information unavailable at deployment, or allowing held-out examples or related groups into training. It inflates evaluation results.


**Q62. What is group-aware splitting?**

Assign related examples, subjects, documents or task families together to a split, avoiding near-duplicate or identity leakage.


**Q63. What is distribution shift?**

A difference between training and deployment distributions. Monitor inputs, task mix, outcomes and calibration rather than relying on one drift statistic.


**Q64. What is a neural network activation?**

A nonlinear transformation between affine layers. Without nonlinearities, stacking linear transformations remains linear.


**Q65. What is dropout?**

Randomly masks activations during training with scaling. It regularizes some models; inference generally disables dropout.


**Q66. What is batch normalization?**

Normalize using batch statistics during training and running statistics during evaluation, then apply learnable affine parameters. It can be sensitive to small batches.


**Q67. What is layer normalization?**

Normalize across a feature dimension for each example or token, independent of other batch members.


**Q68. What is residual learning?**

A block predicts a modification added to its input. Residual paths support information and gradient flow in deep networks.


**Q69. Why can recurrent networks struggle with long dependencies?**

Repeated sequential transformations can attenuate or amplify gradients; processing is also less parallel than Transformer attention.


**Q70. What is an embedding?**

A learned or computed vector representation of a discrete item or text. Its geometry reflects the training objective, not guaranteed semantic truth.


**Q71. What is TF-IDF?**

A sparse term-weighting method that increases weight for frequent terms within a document and decreases weight for corpus-common terms.


**Q72. What is cosine similarity?**

The normalized dot product. It compares direction rather than magnitude; handle zero vectors and normalize consistently.


**Q73. What is transfer learning?**

Reuse learned representations or parameters from one task to initialize or adapt another, potentially reducing target data requirements.


**Q74. What is domain adaptation?**

Adjust a model for a changed domain or distribution while preserving useful prior capabilities. Measure target performance and general regressions.


**Q75. What is calibration?**

Agreement between predicted probabilities and observed frequencies. Reliability diagrams, ECE and Brier score help assess it.


## 04 — Transformers and attention architecture

**Q76. What is self-attention?**

Tokens compute weighted combinations of value vectors using similarity between query and key vectors, subject to masks and positional information.


**Q77. Why divide dot-product attention by sqrt(d_k)?**

It keeps logit variance roughly stable when query/key components have unit variance, reducing premature softmax saturation as dimension grows.


**Q78. What is causal masking?**

Prevent position t from attending to future positions. Use an additive negative-infinity mask or equivalent kernel support.


**Q79. What are Q, K and V?**

Learned projections of hidden states. Queries request information, keys determine matching weights, and values carry the content that is aggregated.


**Q80. What is multi-head attention?**

Multiple attention subspaces operate in parallel, then concatenate and project their outputs. Heads can learn different patterns.


**Q81. What is multi-query attention?**

All query heads share one key head and one value head. It reduces KV-cache storage and bandwidth versus MHA, with possible quality trade-offs.


**Q82. What is grouped-query attention?**

Groups of query heads share fewer key/value heads. It balances KV-cache efficiency and representation capacity between MHA and MQA.


**Q83. What is cross-attention?**

Queries come from one sequence and keys/values from another, commonly decoder states attending to encoder representations.


**Q84. What is the attention complexity for full dense self-attention?**

The score computation and value aggregation scale approximately as O(T²d) per layer; naive materialized score memory scales as O(T²) per head.


**Q85. Does FlashAttention eliminate quadratic arithmetic?**

No. Exact dense FlashAttention reduces memory traffic and avoids storing the entire attention matrix through tiling and online softmax; arithmetic remains quadratic.


**Q86. What is RoPE?**

Rotary position embedding rotates query/key feature pairs according to position. Their dot product captures relative-position information.


**Q87. What is ALiBi?**

An attention bias based on relative positions, typically with different slopes across heads, rather than adding learned absolute embeddings.


**Q88. What is RMSNorm?**

Scale hidden states by inverse root mean square, with learned scale. Unlike LayerNorm, it does not subtract the mean.


**Q89. What is SwiGLU?**

A gated feed-forward activation combining SiLU on one projection with another projection through elementwise multiplication.


**Q90. What is pre-norm versus post-norm?**

Pre-norm normalizes before a sublayer and adds a residual afterward; post-norm normalizes after residual addition. Deep pre-norm networks often train more stably.


**Q91. What is a decoder-only Transformer?**

A stack of causal self-attention and feed-forward blocks that predicts next tokens. It can generate sequences autoregressively without a separate encoder.


**Q92. How does encoder-only differ from decoder-only?**

Encoder-only architectures typically use bidirectional attention for representation tasks; decoder-only models use causal attention for generation.


**Q93. What is an encoder-decoder model?**

An encoder represents the input; a causal decoder generates outputs while cross-attending to encoder states. Common for conditional sequence generation.


**Q94. What is a language-model head?**

A projection from hidden dimension to vocabulary logits. It may share weights with the input embedding matrix.


**Q95. What is weight tying?**

Reuse the same parameter matrix for embeddings and output projection, saving parameters and sometimes improving generalization.


**Q96. What is a mixture-of-experts layer?**

A router selects a subset of expert networks per token. Total parameters can be much larger than active parameters, but routing and communication add overhead.


**Q97. What is expert load balancing?**

An objective or routing mechanism encourages balanced token allocation to experts, avoiding overloaded experts and wasted capacity.


**Q98. What is context length?**

The maximum sequence span a model or serving configuration supports. Advertised support does not guarantee reliable retrieval across that full span.


**Q99. Why is context extension challenging?**

Position extrapolation, attention cost and training distribution change. Evaluate long-context quality, memory and latency, not just successful allocation.


**Q100. How do you debug an attention implementation?**

Check tensor shapes and strides, scale, mask orientation, head grouping, positional indices, softmax axis and gradients against a known-good reference.


## 05 — Tokenization, generation and pretraining

**Q101. What is a tokenizer?**

A mapping between text and token IDs with defined normalization, segmentation and decoding. The model consumes IDs rather than arbitrary strings.


**Q102. How does BPE work?**

Start from small symbols, repeatedly merge frequent adjacent pairs and record merge rules. Apply the learned vocabulary and merges at encoding time.


**Q103. What is byte-level tokenization?**

Represent text using bytes or byte-derived units so arbitrary Unicode text can be covered without a large unknown-token set.


**Q104. What is the difference between token and word?**

A token may be a whole word, subword, punctuation, whitespace or byte sequence. Token counts depend on the tokenizer and language.


**Q105. What is tokenizer fertility?**

The average number of tokens needed per word or comparable text unit. High fertility increases context usage and serving cost.


**Q106. What is BOS and EOS?**

Beginning-of-sequence and end-of-sequence markers. Their precise meaning and insertion depend on the tokenizer and training template.


**Q107. What is a chat template?**

A model-specific serialization of roles and messages into tokenizable text. Mismatching it can harm instruction following or loss masking.


**Q108. Why distinguish PAD from EOS?**

Padding is artificial batch alignment; EOS is a meaningful stopping target. If they share an ID, masking must use positions rather than blindly masking all equal IDs.


**Q109. What is next-token prediction?**

Predict the token at t+1 given tokens through t. The objective sums or averages negative log-likelihood over valid target positions.


**Q110. What is teacher forcing?**

During training, condition on ground-truth preceding tokens rather than the model's sampled history. It enables parallel token-loss computation.


**Q111. What is exposure bias?**

A mismatch between training on correct histories and inference on self-generated histories, where errors can compound.


**Q112. What is perplexity?**

exp(mean negative log-likelihood per token). Lower is better for a fixed tokenization and evaluation distribution, not necessarily for downstream task quality.


**Q113. What is continued pretraining?**

Additional language-model training on new or domain-specific raw text before or alongside supervised adaptation. It can change domain knowledge and language coverage.


**Q114. What is a scaling law?**

An empirical relationship between model performance and variables such as parameters, data and compute within a specified regime.


**Q115. What is compute-optimal training?**

Allocate a fixed compute budget between model size and training tokens to minimize loss under an empirical scaling relationship.


**Q116. What is greedy decoding?**

Select the highest-probability next token at each step. It is deterministic under fixed computations but not globally optimal sequence search.


**Q117. What is temperature sampling?**

Divide logits by positive temperature before softmax. Lower temperature sharpens the distribution; zero-temperature behavior is usually implemented as greedy selection.


**Q118. What is top-k sampling?**

Restrict candidates to the k highest-probability tokens, renormalize and sample. It ignores how concentrated the full distribution is.


**Q119. What is top-p sampling?**

Choose the smallest high-probability set whose cumulative probability reaches p, then renormalize and sample from it.


**Q120. What is beam search?**

Maintain several high-scoring partial sequences. It can improve search under a likelihood objective but may reduce diversity and increase computation.


**Q121. What are stop sequences?**

Configured text or token conditions ending generation. Account for multi-token matches, streaming boundaries and output truncation.


**Q122. What is repetition penalty?**

A decoding heuristic altering scores for previously generated tokens. Excessive penalties can harm code, structured output or legitimate repetition.


**Q123. Why can generation be nondeterministic at temperature zero?**

Parallel reductions, floating-point ordering, batching, kernel implementations and tie-breaking can affect logits. Temperature zero alone is not a reproducibility guarantee.


**Q124. How do you handle tokenization mismatch between teacher and student?**

Use response-text distillation or align distributions explicitly; a vocabulary-index KL is invalid when token events differ.


**Q125. What is a model revision?**

An immutable or identifiable version of checkpoint/config/tokenizer artifacts. Pin it so training and inference use consistent behavior.


## 06 — Dataset engineering, SFT and training pipelines

**Q126. What is SFT?**

Supervised fine-tuning adapts a pretrained model using target demonstrations, typically minimizing conditional next-token cross-entropy.


**Q127. What is the difference between SFT and continued pretraining?**

SFT targets desired instruction-response behavior; continued pretraining typically models raw domain text. They may use the same causal loss but different data and masking.


**Q128. What is completion-only loss?**

Compute token losses on designated completion positions, excluding prompt tokens from direct loss while retaining them as context.


**Q129. Why shift logits and labels in a causal LM?**

The hidden state at position t predicts token t+1. Align logits before the final position with labels after the initial position.


**Q130. What does ignore_index=-100 do?**

PyTorch cross-entropy excludes target positions carrying that value from the loss and valid-token denominator under standard reduction.


**Q131. Why inspect actual SFT masks?**

Incorrect chat boundaries can exclude all assistant tokens or train on user messages unintentionally. Decode masked and unmasked token regions for real examples.


**Q132. What is sequence packing?**

Combine multiple short examples into longer sequences to reduce padding. Use appropriate attention isolation and position handling if examples must not condition on each other.


**Q133. What is dynamic padding?**

Pad each batch only to its longest sequence, possibly rounded for hardware efficiency. It reduces waste relative to global maximum padding.


**Q134. Why normalize by supervised tokens?**

Averaging microbatch means can overweight shorter responses. Accumulate summed losses and divide by total valid targets for equal token weighting.


**Q135. What is gradient accumulation?**

Process several microbatches before one optimizer update. Correct loss scaling and synchronization are necessary for equivalence to larger batches.


**Q136. What is activation checkpointing?**

Save selected intermediate activations and recompute others during backward to reduce peak activation memory at additional compute cost.


**Q137. What is catastrophic forgetting?**

Adaptation degrades earlier capabilities. Compare general benchmarks, mix representative data, regularize updates or reduce training intensity.


**Q138. What is data curation?**

Filter, normalize, annotate, license-check and quality-control source data to create reliable training examples.


**Q139. What is exact deduplication?**

Remove identical normalized records using hashes or equivalent equality checks. It will not detect paraphrases or near-duplicates.


**Q140. What is semantic deduplication?**

Use embeddings or similarity methods to identify semantically redundant examples. Tune thresholds to avoid discarding distinct useful tasks.


**Q141. What is MinHash?**

A randomized signature estimating Jaccard similarity between sets, useful with LSH for finding near-duplicate documents at scale.


**Q142. How do you construct preference pairs?**

Keep the same prompt, obtain competing responses and label which is preferable using consistent rubrics. Include hard negatives and document annotation quality.


**Q143. What is synthetic instruction data?**

Model-generated prompts or responses used for training. Verify correctness, diversity, provenance and license; otherwise teacher errors propagate.


**Q144. What is rejection sampling?**

Generate candidates, score or verify them and keep accepted examples. It produces a filtered dataset but can bias coverage toward easy tasks.


**Q145. Why split by task family?**

Templated questions can leak solutions across random splits. Hold out entire families to test generalization to novel problem structures.


**Q146. What is data mixture weighting?**

Choose sampling weights across sources or skills. Adjust based on ablations and regression metrics, not source size alone.


**Q147. How do you debug decreasing SFT loss with worsening quality?**

Check masks, target distributions, memorization, decoding settings, train-test overlap and learning rate. Evaluate held-out task performance and response examples.


**Q148. What is a training checkpoint?**

Saved weights and, for exact resume, optimizer, scheduler, random states, data cursor and distributed state as applicable.


**Q149. How do you design a reproducible SFT experiment?**

Freeze data and evaluation versions, checkpoint revision, seeds, optimizer settings, token budgets and environment; vary one factor initially and report uncertainty.


**Q150. What is an SFT smoke test?**

A tiny end-to-end run proving tokenization, loss, backward, saving, loading and generation work before expensive training. It does not establish quality.


## 07 — PEFT, LoRA, QLoRA and efficient adaptation

**Q151. What is PEFT?**

Parameter-efficient fine-tuning updates a relatively small subset or added parameters while keeping most pretrained weights fixed.


**Q152. What is LoRA?**

Learn a low-rank update ΔW=(α/r)BA on a frozen weight W, with A and B trainable. Forward output combines frozen and adapter paths.


**Q153. What is the trainable parameter count for LoRA?**

For a d_out by d_in matrix with rank r, r(d_in+d_out), ignoring optional bias or auxiliary parameters.


**Q154. Why initialize one LoRA factor to zero?**

The initial update is zero, preserving pretrained behavior. If A is random and B zero, B receives the first gradient while A initially receives zero gradient from that product.


**Q155. Why not initialize both LoRA factors to zero?**

Both factor gradients can be zero because each depends on the other factor, preventing learning from that initialization.


**Q156. What does LoRA rank control?**

The maximum rank and capacity of the update. Higher rank increases trainable parameters and compute but may not improve generalization.


**Q157. What does LoRA alpha control?**

The update scale, commonly α/r in standard LoRA. Some variants use a different scaling rule; compare rank experiments consistently.


**Q158. Which modules should receive LoRA adapters?**

Attention projections are common, and MLP projections may improve capacity. Choose using task-specific ablations and memory budgets.


**Q159. What is adapter merging?**

Add the scaled low-rank product to the dense base weight for inference. Avoid double-merging and account for quantization precision.


**Q160. When should adapters remain unmerged?**

When serving many adapters over a shared base, switching dynamically or continuing training. Unmerged computation may add latency.


**Q161. What is QLoRA?**

Freeze a quantized base model, often NF4, and train low-rank adapters with higher-precision computation. It reduces base-weight storage, not all memory costs.


**Q162. What is NF4?**

A four-bit codebook designed for approximately normally distributed weights. It differs from uniform integer quantization.


**Q163. What is double quantization?**

Quantize quantization constants or scales as well as weights, reducing metadata overhead.


**Q164. What are paged optimizers?**

Optimizers using managed memory or paging strategies to mitigate peak memory pressure, potentially trading bandwidth or latency for capacity.


**Q165. Does QLoRA use four-bit gradients?**

Not generally. Base weights are stored in low precision, while adapter gradients, activations and optimizer states use configured higher precision.


**Q166. Why is k-bit training preparation important?**

It handles freezing and precision/gradient requirements for quantized base models. Exact behavior depends on PEFT version and architecture.


**Q167. What is DoRA?**

A weight-decomposed adaptation approach separating magnitude and direction, using low-rank adaptation for the directional component.


**Q168. What is AdaLoRA?**

A method allocating adaptation rank across layers or components under a parameter budget instead of using identical ranks everywhere.


**Q169. What is prefix tuning?**

Learn continuous prefix representations that condition the model, often through attention keys and values, while freezing base weights.


**Q170. What is prompt tuning?**

Learn trainable virtual input embeddings rather than modifying base model weights. It differs from ordinary natural-language prompting.


**Q171. Can LoRA learn new knowledge?**

It can alter factual associations and behavior, but reliability and coverage depend on data and capacity. Use retrieval for frequently changing or auditable knowledge.


**Q172. How do you diagnose inactive adapters?**

Check requires_grad, optimizer parameter groups, target module matches, adapter activation, nonzero gradients and checkpoint reload behavior.


**Q173. How do you compare full fine-tuning and PEFT fairly?**

Use the same data, evaluation, checkpoint and comparable tuning effort. Report trainable parameters, memory, time, quality and inference implications.


**Q174. What is multi-LoRA serving?**

Share one base model across multiple task adapters and schedule adapter-specific requests. Isolation, adapter loading and heterogeneous batches need careful handling.


**Q175. What is an adapter compatibility check?**

Verify exact base revision, architecture, target modules, shapes, tokenizer and quantization assumptions before loading or merging.


## 08 — Reinforcement learning and policy gradients

**Q176. What is an MDP?**

A Markov decision process defines states, actions, transitions, rewards and usually discounting. Under Markov assumptions, current state captures relevant history for transitions.


**Q177. How can text generation be modeled as RL?**

State contains the prompt and generated history, action selects the next token, policy is the LM distribution and an episode ends at EOS or a limit.


**Q178. What is a policy?**

A distribution over actions conditioned on state. For an LM, softmax logits parameterize next-token action probabilities.


**Q179. What is a reward?**

A scalar feedback signal defining the objective. It may be human-derived, learned, rule-based or environment-based and need not fully capture desired behavior.


**Q180. What is return?**

The sum of future rewards, often discounted, G_t=Σ γ^k r_(t+k). It differs from immediate reward.


**Q181. What is a state-value function?**

Vπ(s) is expected return starting at s and following policy π.


**Q182. What is an action-value function?**

Qπ(s,a) is expected return after taking action a at s and then following π.


**Q183. What is an advantage function?**

Aπ(s,a)=Qπ(s,a)−Vπ(s). It measures action quality relative to the policy's expected performance in that state.


**Q184. What is the Bellman equation?**

A recursive relation between current value and expected immediate reward plus discounted next-state value.


**Q185. What is a temporal-difference error?**

δ=r+γV(next_state)−V(state), with terminal handling. It estimates a discrepancy used to update values and construct advantages.


**Q186. What is Monte Carlo estimation in RL?**

Estimate returns from sampled complete trajectories rather than bootstrapped future values. It may have high variance.


**Q187. What is bootstrapping?**

Use current value estimates to estimate future returns. This can lower variance while introducing bias when the value function is inaccurate.


**Q188. What is REINFORCE?**

A Monte Carlo policy-gradient method using sampled log-action gradients weighted by returns or advantages.


**Q189. Why can a state-dependent baseline reduce variance?**

Subtracting a baseline independent of the sampled action leaves the expected score-function gradient unchanged while potentially reducing its variance.


**Q190. What is actor-critic?**

An actor parameterizes the policy and a critic estimates values or advantages to support policy updates.


**Q191. What is on-policy RL?**

Learn primarily from trajectories generated by the current or near-current policy. Older data may require corrections or be discarded.


**Q192. What is off-policy RL?**

Learn from a behavior distribution different from the target policy. Importance weighting or other algorithms account for distribution differences.


**Q193. What is importance sampling?**

Reweight observations by target probability divided by behavior probability, under support assumptions. Extreme ratios can create high variance.


**Q194. What is a rollout?**

A sampled trajectory from a policy, including actions, states or token histories, log probabilities and rewards.


**Q195. What is exploration versus exploitation?**

Exploration samples uncertain actions to gain information; exploitation favors actions currently believed to produce high reward.


**Q196. What is entropy regularization?**

Add an entropy bonus to encourage policy diversity. Excessive entropy can reduce task accuracy; too little may cause premature collapse.


**Q197. What is GAE?**

Generalized advantage estimation combines discounted TD residuals with weights (γλ)^k to balance bias and variance.


**Q198. What is a terminal state versus truncation?**

True termination ends the task and usually has zero future value. Time-limit truncation may still require bootstrapping depending on the environment definition.


**Q199. Why is RL reproducibility difficult?**

Sampling, reward functions, policy synchronization, numerical nondeterminism and distributed scheduling influence trajectories. Record versions and multiple seeds.


**Q200. Why can maximizing reward fail to improve desired behavior?**

The reward may be incomplete or exploitable. Measure independent task quality, constraints and unexpected behaviors, not only training return.


## 09 — Reward modeling and RLHF/PPO

**Q201. What is RLHF?**

Reinforcement learning from human feedback optimizes a policy using a reward derived from human judgments, often through a learned preference reward model.


**Q202. What are the classical InstructGPT stages?**

Supervised instruction tuning, reward modeling from comparisons, and PPO optimization with regularization against a reference policy.


**Q203. What is a reward model head?**

A scalar prediction layer over a model representation of prompt and response, trained to predict relative preference or another reward target.


**Q204. What is Bradley–Terry modeling?**

The probability of preferring response w over l is sigmoid(r_w−r_l), with a pairwise logistic loss.


**Q205. What is the reward-model loss?**

−log sigmoid(r_chosen−r_rejected), averaged over pairs. It encourages higher scores for preferred responses.


**Q206. Why are absolute reward values not identified by pairwise ranking?**

Adding the same constant to both scores leaves the preference probability unchanged. Regularization or calibration can control scale and offset.


**Q207. What is reward-model pairwise accuracy?**

The fraction of held-out pairs where the preferred response scores higher, with a defined tie policy. It does not measure robustness under policy shift.


**Q208. What is reward hacking?**

A policy exploits weaknesses in the reward signal, improving the metric without the intended task quality.


**Q209. What is reward overoptimization?**

Increasing optimization against an imperfect reward model eventually yields reduced true or independently measured quality despite higher predicted reward.


**Q210. What is the PPO probability ratio?**

ρ=exp(logπ_new(a|s)−logπ_old(a|s)). It corrects the policy surrogate for changes relative to the rollout policy.


**Q211. What is the PPO clipped objective?**

E[min(ρA, clip(ρ,1−ε,1+ε)A)]. Optimize its negative as a loss. The minimum limits incentives for certain excessive ratio changes.


**Q212. Does PPO clipping guarantee a strict KL bound?**

No. It clips the surrogate incentive, not all probability changes. Monitor KL, clip fraction and update magnitude separately.


**Q213. What is the difference between PPO old and reference policies?**

The old policy generated the rollout and defines importance ratios; the fixed reference anchors behavior via KL regularization. They may coincide initially but have different roles.


**Q214. Why use a critic in PPO?**

Estimate expected returns and construct lower-variance advantages. PPO-style algorithms can also use alternative advantage estimates.


**Q215. What is the value loss?**

A regression objective, often squared error between predicted values and return targets, optionally with clipping.


**Q216. What is a token-level KL reward penalty?**

A sampled log-probability difference against the reference can act as a reward-shaping penalty. Its expectation under the sampling policy relates to forward KL.


**Q217. Why is a sampled KL term sometimes negative?**

An individual log ratio can be negative even though its expectation under the correct distribution is nonnegative.


**Q218. What is PPO clip fraction?**

The fraction of sampled ratios outside the configured clipping interval, with implementation-specific conventions. High values may indicate large policy updates.


**Q219. Why normalize advantages?**

To control gradient scale and variance. Normalize over an explicitly defined batch or group, respecting masks and distributed aggregation.


**Q220. What is a rollout buffer?**

Storage for sampled actions, states, masks, behavior log probabilities, values, rewards and returns used for policy training.


**Q221. Why freeze the reference model?**

To maintain a stable baseline for behavior regularization. Updating it every step changes the meaning of the penalty.


**Q222. What is RLAIF?**

Reinforcement learning from AI feedback uses model-generated judgments or rewards rather than solely human preferences. Human auditing remains important.


**Q223. How do you detect a reward model's verbosity bias?**

Evaluate length-matched pairs, regress score against length controlling for correctness, and inspect cases where verbose but incorrect answers win.


**Q224. How do you recover from a PPO KL spike?**

Check policy/behavior log-probability consistency, masks, learning rate, number of epochs, reward scaling and synchronization; reduce update intensity and revert if quality regresses.


**Q225. How do you evaluate RLHF beyond training reward?**

Use independent human comparisons, verified task accuracy, safety tests, response-length analysis, OOD evaluations and a fixed baseline.


## 10 — DPO and offline preference optimization

**Q226. What is DPO?**

Direct preference optimization fits a policy to chosen/rejected pairs relative to a reference using a logistic objective, without a separate learned reward model or online rollouts in standard DPO.


**Q227. What is the standard DPO loss?**

−log sigmoid(β[(logπθ(w)−logπθ(l))−(logπref(w)−logπref(l))]), averaged over examples, with sequence response log probabilities.


**Q228. How is DPO derived?**

Solve KL-regularized reward maximization for the optimal policy, express reward as β log(policy/reference) plus a prompt constant, then substitute into Bradley–Terry comparisons where the constant cancels.


**Q229. What is the DPO partition function?**

Z(x) normalizes reference probabilities reweighted by exp(reward/β). It cancels when comparing responses to the same prompt.


**Q230. Why must DPO pairs share the same prompt?**

The derivation compares conditional response preferences for a fixed x; different prompts introduce different normalization constants and task context.


**Q231. What is the DPO initial loss when policy equals reference?**

Each relative margin is zero; −log sigmoid(0)=ln 2 ≈0.6931 for standard sigmoid DPO.


**Q232. What is beta in DPO?**

It corresponds to the KL regularization coefficient in the derivation and scales margins in the loss. Its empirical effect depends on data, optimizer and training regime.


**Q233. How do you compute response log probability?**

Apply log-softmax to shifted logits, gather target-token log probabilities, mask non-response positions and sum over valid response tokens.


**Q234. Why sum log probabilities rather than multiply probabilities?**

Logs avoid numerical underflow and turn sequence probability products into sums. Standard DPO uses sequence log probabilities.


**Q235. Why can DPO chosen probability decrease?**

The loss optimizes relative chosen-versus-rejected margins compared with the reference, not absolute chosen likelihood. Both may decrease if rejected decreases more.


**Q236. How does response length affect DPO?**

Summed log probabilities scale with token count and token predictability. Length-correlated preferences can introduce biases; compare length-stratified evaluations and objective variants.


**Q237. Can DPO use LoRA?**

Yes. Train policy adapters while keeping a fixed reference, possibly represented by the frozen base or a separate frozen adapter configuration.


**Q238. When is disabling adapters an invalid DPO reference?**

If the intended reference includes an SFT adapter that is not merged or otherwise preserved, disabling all adapters may revert to the wrong checkpoint.


**Q239. What is reference log-probability caching?**

Precompute fixed reference sequence scores to reduce repeated forward passes. Invalidate the cache when reference, tokens, masks or formatting change.


**Q240. What is IPO?**

A preference optimization approach using a squared objective on relative log-probability margins, with theoretical motivations distinct from logistic DPO.


**Q241. What is ORPO?**

Odds-ratio preference optimization combines supervised likelihood and preference odds in a reference-free objective.


**Q242. What is KTO?**

Kahneman–Tversky optimization uses desirable/undesirable labels and a utility-inspired objective, allowing unpaired feedback.


**Q243. What is SimPO?**

A reference-free preference method using length-normalized sequence scores and a target margin; compare it empirically rather than assuming superiority.


**Q244. What is online DPO?**

Generate fresh candidates from a changing policy, obtain preferences and update iteratively. Unlike fixed offline DPO, it changes the training distribution over time.


**Q245. What makes DPO cheaper than PPO in many setups?**

It avoids online rollout generation and a learned critic/reward model in the optimization loop, though policy and reference scoring still cost compute.


**Q246. When would you choose PPO over DPO?**

When an interactive environment or verifiable reward can evaluate current-policy actions and online exploration is valuable, subject to compute and stability constraints.


**Q247. When would you choose SFT over DPO?**

When only demonstrations exist, instruction following is missing, or the desired behavior is well specified by target examples. DPO requires meaningful preference labels.


**Q248. How do you detect DPO overfitting?**

Monitor held-out preference margins, general tasks, generation diversity, length, chosen likelihood and safety rather than training loss alone.


**Q249. What is a DPO implementation sanity test?**

Set policy and reference log probabilities equal and verify loss ln2; increase chosen relative margin and verify loss decreases; test masks and gradient flow.


**Q250. What should a DPO experiment report?**

Base/SFT revision, preference data provenance, beta, learning rate, reference handling, token budget, seeds, held-out preference quality and capability regressions.


## 11 — GRPO, RLVR and reasoning models

**Q251. What is GRPO?**

Group relative policy optimization samples several responses per prompt, computes relative rewards within the group and uses them for policy updates without a separate learned critic in the original method.


**Q252. How is the group-relative advantage calculated?**

Often (r_i−mean(r))/[std(r)+ε]. Some variants omit or change standardization and loss normalization.


**Q253. What happens when all group rewards are identical?**

Centered advantages are zero. The group contributes no relative-reward gradient, though other terms such as KL may still contribute.


**Q254. What is RLVR?**

Reinforcement learning with verifiable rewards uses programmatic outcome checks, e.g. exact math answers or executable coding tests.


**Q255. What is the difference between GRPO and RLVR?**

GRPO is an optimization algorithm; RLVR is a reward paradigm. GRPO can optimize verifiable, learned or mixed rewards.


**Q256. Why use multiple rollouts for one prompt?**

They create a local comparison baseline and expose alternative solutions. More rollouts improve exploration but increase generation cost.


**Q257. How do you choose GRPO group size?**

Balance reward diversity, estimator quality, GPU memory and generation throughput. Measure informative-group fraction and quality per compute.


**Q258. What is dynamic sampling in reasoning RL?**

Prefer or retain prompts with informative reward variation, depending on the algorithm. This can improve learning efficiency but changes the sampled task distribution.


**Q259. What is DAPO?**

A reasoning-RL recipe introducing techniques such as asymmetric clipping, dynamic sampling, token-level policy gradient aggregation and overlong reward shaping.


**Q260. What is Dr. GRPO?**

A critique and modification of GRPO-style loss normalization and reward standardization to reduce certain length and difficulty biases.


**Q261. What is RLOO?**

REINFORCE Leave-One-Out uses the average rewards of other sampled responses as a baseline for each response, avoiding a learned critic.


**Q262. What is GSPO?**

Group sequence policy optimization uses sequence-level importance ratios rather than the original token-level surrogate, with clipping at sequence granularity.


**Q263. What is an outcome reward model?**

A scorer assessing the final answer or task result. It may provide no direct credit for intermediate steps.


**Q264. What is a process reward model?**

A scorer evaluating intermediate reasoning steps or actions. It can provide denser feedback but requires reliable step supervision.


**Q265. What is reward shaping?**

Modify the reward to encourage useful behavior or provide denser signal. Poor shaping can incentivize formatting, verbosity or other shortcuts.


**Q266. How do you build a math verifier?**

Extract a well-defined answer, normalize equivalent representations, compare symbolically or numerically under specified tolerances, and test adversarial cases.


**Q267. How do you build a code verifier?**

Run generated solutions against hidden tests inside hardened isolation with CPU, memory, time, filesystem and network limits; return a validated score.


**Q268. Why is exact-match reward insufficient for many tasks?**

Equivalent solutions may differ in format or wording. It also may reward correct strings obtained through invalid reasoning or exploit parsing bugs.


**Q269. How do you prevent verifier reward hacking?**

Separate hidden test data, validate parsing, constrain execution, test adversarial outputs, review high-reward failures and monitor independent metrics.


**Q270. What is reasoning length bias?**

An objective may unintentionally favor longer or shorter completions because of token aggregation, reward shaping or truncation. Analyze performance conditional on length.


**Q271. What is a rollout-policy mismatch?**

Training log probabilities are compared with samples generated by a different distribution due to stale weights or sampling settings. Track behavior-policy version and actual sampling probabilities.


**Q272. Why synchronize weights to rollout workers?**

Fresh rollouts should reflect the intended behavior policy. Versioning and synchronization reduce stale trajectories and invalid importance ratios.


**Q273. What is asynchronous RL training?**

Generation and policy updates overlap across workers. It improves utilization but introduces staleness and requires controls on off-policy data.


**Q274. How do you debug zero GRPO learning signal?**

Inspect reward distribution, parser correctness, prompt difficulty, sampling temperature, group size, truncation and gradient masks before changing optimizer settings.


**Q275. How do you evaluate a reasoning model?**

Use private held-out tasks, exact or executable correctness, pass@1 and pass@k, token budget, latency, reward robustness and general capability regressions.


## 12 — Knowledge distillation and compression

**Q276. What is knowledge distillation?**

Train a student to reproduce useful behavior or distributions of a teacher, often reducing model size or serving cost while preserving selected capabilities.


**Q277. What is response distillation?**

Generate teacher answers, filter or verify them, then supervise the student on the resulting text examples.


**Q278. What is logit distillation?**

Optimize the student to match teacher token distributions, typically through temperature-scaled KL or cross-entropy under compatible token spaces.


**Q279. What is feature distillation?**

Match intermediate teacher representations, possibly using learned projections or layer mappings when dimensions differ.


**Q280. What is attention distillation?**

Train student attention patterns to resemble teacher patterns where architectures and positions can be meaningfully aligned.


**Q281. What is sequence-level distillation?**

Use complete teacher-generated output sequences as student targets, avoiding a requirement to align teacher logits token by token.


**Q282. What is reasoning distillation?**

Transfer verified solution traces or explanatory examples from a teacher. Correct final answers do not guarantee every intermediate step is valid.


**Q283. What is on-policy distillation?**

Collect trajectories from the student and apply teacher feedback or distribution targets on those student histories, reducing mismatch with inference-time states.


**Q284. Why use temperature in distillation?**

It softens probability distributions and exposes relationships between alternative outcomes. Too high can obscure important distinctions.


**Q285. Why multiply soft distillation KL by T²?**

In the conventional temperature-scaled objective it compensates approximately for gradient scaling with temperature, especially in the high-temperature regime.


**Q286. What is forward KL in distillation?**

D_KL(teacher||student) penalizes student undercoverage of teacher-supported events. It can encourage broad support under limited student capacity.


**Q287. What is reverse KL in distillation?**

D_KL(student||teacher) penalizes student mass on events unlikely under the teacher. It can favor mode-seeking behavior in constrained settings.


**Q288. What is a hard target versus soft target?**

A hard target specifies one output token/class; a soft target supplies a probability distribution over alternatives.


**Q289. Can a student outperform its teacher?**

On particular tasks, yes, due to better data, inductive bias, specialized training or evaluation variance. It is not guaranteed across all capabilities.


**Q290. Why verify teacher outputs?**

Teachers can hallucinate, generate unsafe outputs or make subtle errors. Unfiltered distillation can propagate these failures.


**Q291. How do you distill from an API-only teacher?**

Use permitted teacher-generated outputs and any legitimately exposed scores; without full distributions, direct dense logit KL is generally unavailable.


**Q292. What is tokenizer alignment in logit distillation?**

Ensure probabilities correspond to the same token events and positions. Different vocabularies require an explicit mapping or text-level objective.


**Q293. How do you reduce teacher-logit storage?**

Store top-k probabilities with a defined residual treatment, stream teacher scoring, or cache compressed scores. Approximation can change the objective.


**Q294. What is pruning?**

Remove parameters, heads or structures judged unnecessary. Unstructured sparsity does not guarantee speedup without supporting kernels.


**Q295. What is structured pruning?**

Remove entire channels, heads, layers or blocks so dense execution may become cheaper. Retraining and quality evaluation are usually needed.


**Q296. What is the distinction between distillation and quantization?**

Distillation learns a student from teacher behavior; quantization changes numeric representation. They can be applied together.


**Q297. How do you measure accuracy retention?**

Compare student and teacher on identical held-out tasks and decoding conditions, reporting absolute performance, relative retention and uncertainty.


**Q298. What is cost per correct task?**

Serving cost divided by successful tasks under representative workload. It accounts for quality losses that cost per token can hide.


**Q299. What are common distillation failures?**

Noisy teacher answers, inadequate student capacity, poor task coverage, vocabulary mismatch, incorrect masks and distribution mismatch.


**Q300. How do you select a student model?**

Assess license, architecture, tokenizer compatibility, memory, latency, baseline quality and target workload; benchmark before committing to large teacher data generation.


## 13 — LLM evaluation, benchmarking and research methodology

**Q301. What is a benchmark?**

A fixed task suite with defined data, scoring and execution rules. It enables comparison only when evaluation settings are compatible.


**Q302. What is a baseline?**

A reference model or method against which an intervention is compared. Include strong existing methods and an unchanged starting checkpoint where possible.


**Q303. What is an ablation?**

Remove or change a component while keeping other factors controlled to estimate its contribution. Interactions may require factorial experiments.


**Q304. What is a train-validation-test split?**

Training fits parameters, validation guides selection, and test estimates final generalization. Repeatedly tuning on test results effectively turns the test set into validation.


**Q305. What is benchmark contamination?**

Training exposure to evaluation tasks, solutions or close paraphrases. Detect overlaps and use private or temporally held-out tasks.


**Q306. What is MMLU?**

A multiple-choice benchmark covering many academic and professional subjects. Report exact task version, prompt format and scoring.


**Q307. What is GPQA?**

A challenging graduate-level science question benchmark, useful for expert knowledge and reasoning but not a complete measure of scientific ability.


**Q308. What are GSM8K and MATH?**

Math reasoning datasets with different difficulty and task styles. Evaluate answer extraction, decoding budget and contamination consistently.


**Q309. What are HumanEval and MBPP?**

Programming benchmarks measuring code generation through executable tests. Hidden-test quality and execution environment affect conclusions.


**Q310. What is SWE-bench?**

A benchmark of real repository issues requiring code changes that satisfy tests. Tool access, agent scaffold and environment are part of the evaluated system.


**Q311. What is IFEval?**

Instruction-following evaluation using programmatically verifiable constraints, such as formatting requirements.


**Q312. What is RewardBench?**

A benchmark of preference/reward-model behavior across categories. It cannot alone establish that a reward model resists optimization-induced shift.


**Q313. What is perplexity useful for?**

Evaluating next-token predictive likelihood on held-out text with the same tokenizer and conventions. It is not equivalent to instruction-following quality.


**Q314. What is pass@k?**

An estimate of the probability at least one of k sampled solutions is correct. For n sampled solutions with c correct, use 1−C(n−c,k)/C(n,k), for valid k.


**Q315. What is best-of-n versus pass@n?**

Best-of-n chooses one output using a scorer; pass@n measures whether any sampled candidate is correct, without requiring a practical selection rule.


**Q316. What is an LLM-as-a-judge?**

A model that scores or compares outputs under a rubric. Validate agreement with humans and check position, verbosity and self-preference biases.


**Q317. What is blind pairwise evaluation?**

Hide model identities and randomize output order when collecting preferences. This reduces identity and position bias.


**Q318. What is a paired bootstrap?**

Resample shared test-example indices and calculate the difference between model scores. It preserves correlation between predictions on the same tasks.


**Q319. When is McNemar's test useful?**

For comparing two classifiers on the same binary correctness outcomes, using discordant pairs to test differences under assumptions.


**Q320. What is calibration error?**

A discrepancy between predicted confidence and observed correctness, often summarized by binned ECE. It depends on binning and confidence construction.


**Q321. What is an evaluation slice?**

A subset defined by task, difficulty, language, length or risk. Slice results expose failures masked by aggregate scores.


**Q322. What is a regression gate?**

A release rule blocking a model when required quality, safety, cost or performance thresholds fail on versioned evaluations.


**Q323. How do you compare models with different tokenizers?**

Use task-level outcomes and common workload units; report tokenizer-specific perplexity and token throughput carefully because token counts may differ.


**Q324. How do you avoid cherry-picking seeds?**

Predefine seeds or report all completed runs, summarize variability and disclose failed experiments and selection rules.


**Q325. How do you evaluate factual hallucination?**

Extract factual claims, compare against reliable evidence or expert annotations, distinguish unsupported from false claims and evaluate abstention behavior.


## 14 — Distributed training and GPU communication

**Q326. What is data parallelism?**

Replicate the model across workers, process distinct data shards, synchronize gradients and update equivalent replicas.


**Q327. What is DDP?**

PyTorch DistributedDataParallel synchronizes gradients across distributed processes, typically one process per GPU, while each process has a model replica.


**Q328. What is FSDP?**

Fully Sharded Data Parallel partitions model states across workers and gathers required parameters for computation. It trades communication for lower persistent memory per rank.


**Q329. What is ZeRO stage 1?**

Shard optimizer states across data-parallel workers while retaining replicated parameters and gradients.


**Q330. What is ZeRO stage 2?**

Shard optimizer states and gradients across workers while retaining replicated parameters.


**Q331. What is ZeRO stage 3?**

Shard optimizer states, gradients and parameters. Parameter gathering introduces communication and transient memory overhead.


**Q332. What is tensor parallelism?**

Partition individual layer tensors or operations across devices and communicate partial results within each layer.


**Q333. What is pipeline parallelism?**

Place sequential layer groups on different devices and schedule microbatches through stages. Pipeline bubbles and imbalance reduce utilization.


**Q334. What is expert parallelism?**

Partition MoE experts across devices and route tokens to selected experts, often requiring all-to-all communication.


**Q335. What is context parallelism?**

Partition long sequence context across devices and communicate attention information to enable long-context processing.


**Q336. What is sequence parallelism?**

Partition certain operations along the sequence dimension, often in combination with tensor parallelism. Exact meaning depends on the framework.


**Q337. What is all-reduce?**

Combine values from all ranks using an operation such as sum and return the result to every rank.


**Q338. What is reduce-scatter?**

Reduce contributions across ranks and distribute disjoint pieces of the result to different ranks.


**Q339. What is all-gather?**

Collect each rank's input shard into a combined result available to all ranks.


**Q340. What is all-to-all?**

Each rank sends distinct partitions to other ranks and receives their partitions; common in distributed expert routing.


**Q341. What is NCCL?**

NVIDIA's collective communication library for GPUs, supporting optimized communication over available interconnects.


**Q342. What is NVLink?**

A high-bandwidth device interconnect used on supported GPU systems. Topology and hardware generation determine actual achievable bandwidth.


**Q343. What is RDMA?**

Remote direct memory access transfers data between machines with limited CPU involvement, useful for low-overhead distributed communication.


**Q344. What is a pipeline bubble?**

Time during which pipeline stages are idle while waiting for microbatches to enter or drain. More microbatches and better schedules can reduce it.


**Q345. How do you calculate global batch size?**

Microbatch per data-parallel rank × accumulation steps × data-parallel world size. Tensor/pipeline ranks do not represent independent data copies.


**Q346. Why does increasing GPU count not always improve throughput proportionally?**

Collectives, synchronization, I/O, small per-rank workloads and stragglers consume time. Measure scaling efficiency and communication overlap.


**Q347. How do you diagnose an NCCL hang?**

Inspect per-rank logs, rank membership, matching collective order and tensor sizes, failed processes, topology and network connectivity. Use timeouts and a minimal reproducer.


**Q348. What is distributed checkpointing?**

Save sharded model and optimizer states with metadata and coordination. Verify restore, including changed topology if the format supports it.


**Q349. What is gradient synchronization overlap?**

Launch communication for completed gradient buckets while backward computation continues, reducing exposed collective latency.


**Q350. How do you choose between DDP and FSDP?**

DDP is simpler when full states fit per GPU; FSDP helps when memory limits model or batch size. Benchmark communication and peak memory under realistic shapes.


## 15 — GPU architecture, CUDA, Triton and profiling

**Q351. What is a CUDA thread?**

A logical execution unit running kernel instructions. Threads are organized into blocks and scheduled in warps on NVIDIA GPUs.


**Q352. What is a warp?**

A hardware execution group of 32 threads on NVIDIA CUDA GPUs. Threads execute SIMT instructions, with possible divergence.


**Q353. What is an SM?**

A streaming multiprocessor scheduling warps and executing operations with local resources such as registers and shared memory.


**Q354. What is SIMT?**

Single instruction, multiple threads: a group executes common instructions over per-thread data with masked execution for divergent branches.


**Q355. What is warp divergence?**

Threads within a warp follow different control-flow paths, potentially requiring serial execution of paths and reducing useful work.


**Q356. What is memory coalescing?**

Combine neighboring thread accesses into efficient memory transactions. Strided or irregular accesses can waste bandwidth.


**Q357. What is shared memory?**

Low-latency programmer-managed storage accessible within a thread block, often used for tiled matrix operations and data reuse.


**Q358. What are registers?**

Fast per-thread storage for intermediate values. High register demand can reduce occupancy or cause spills to local memory.


**Q359. What is HBM?**

High-bandwidth memory attached to an accelerator, storing large tensors and model weights. Its bandwidth often constrains low-batch decoding.


**Q360. What are tensor cores?**

Hardware units accelerating supported matrix multiply-accumulate operations for specific data types and layouts.


**Q361. What is GEMM?**

General matrix-matrix multiplication, a core operation in neural-network projections and feed-forward layers.


**Q362. What is GEMV?**

Matrix-vector multiplication. At low batch size it often has low arithmetic intensity and is constrained by weight memory bandwidth.


**Q363. What is arithmetic intensity?**

FLOPs performed per byte transferred at a specified memory level. Compare with hardware compute-to-bandwidth ratio to assess bottlenecks.


**Q364. What is the roofline model?**

Achievable throughput is bounded by min(peak compute, bandwidth × arithmetic intensity). Real kernels may be below both limits.


**Q365. What is occupancy?**

Active warps relative to a device's maximum supported warps on an SM. It helps hide latency but maximum occupancy is not always optimal.


**Q366. What is kernel fusion?**

Combine operations into one kernel to reduce launches and intermediate memory traffic. It may increase resource pressure or compilation complexity.


**Q367. What is tiling?**

Partition computation into smaller blocks to reuse data in fast memory and improve locality, as in tiled GEMM and FlashAttention.


**Q368. What is a CUDA stream?**

An ordered sequence of GPU work. Multiple streams can overlap independent operations subject to resources and synchronization.


**Q369. What is a CUDA event?**

A device-side synchronization or timing marker. Use events or explicit synchronization for accurate GPU benchmarks.


**Q370. What are CUDA graphs?**

Capture and replay repeated GPU operation sequences to reduce launch overhead. They require compatible execution patterns and memory management.


**Q371. What is Triton?**

A programming and compilation framework for writing high-performance GPU kernels using block-oriented abstractions.


**Q372. What is Nsight Systems used for?**

Timeline profiling across CPU, GPU, kernels, communication and synchronization to identify end-to-end bottlenecks.


**Q373. What is Nsight Compute used for?**

Detailed GPU kernel profiling including memory, instruction, occupancy and throughput metrics.


**Q374. How do you benchmark a CUDA kernel?**

Warm up, synchronize appropriately, use device events, repeat measurements, compare outputs, record shapes and dtypes and report variance.


**Q375. How do you distinguish memory-bound from compute-bound execution?**

Estimate arithmetic intensity and compare with roofline; inspect achieved bandwidth, tensor-core utilization and kernel traces. Do not infer solely from GPU utilization.


## 16 — Numerical precision and quantization

**Q376. What is FP32?**

A 32-bit floating-point format, typically with sign, 8 exponent bits and 23 fraction bits. Common for accumulation and optimizer states.


**Q377. What is FP16?**

A 16-bit floating-point format with 5 exponent and 10 fraction bits. Its limited exponent range can cause overflow or underflow during training.


**Q378. What is BF16?**

A 16-bit format with 8 exponent and 7 fraction bits. It offers FP32-like exponent range with lower precision.


**Q379. What is TF32?**

An NVIDIA tensor-core computation format using FP32-like range and reduced input significand precision. Storage and accumulation behavior depend on operation settings.


**Q380. What is FP8?**

A family of 8-bit floating-point formats such as E4M3 and E5M2. Scaling and hardware support are important to preserve numerical behavior.


**Q381. What is mixed-precision training?**

Use lower precision for suitable operations and higher precision where necessary for stability, accumulation or optimizer states.


**Q382. What is loss scaling?**

Multiply the loss before backward to prevent small FP16 gradients underflowing, then unscale before updates. Dynamic scaling adapts to overflows.


**Q383. What is quantization?**

Map high-precision values into fewer representable levels using scales and possibly zero points, reducing storage and potentially computation cost.


**Q384. What is symmetric quantization?**

Use a zero-centered mapping, typically q=round(x/s), with clipping to the selected integer range.


**Q385. What is asymmetric quantization?**

Use a scale and zero point, q=round(x/s)+z, allowing shifted ranges. It can improve coverage for non-centered distributions.


**Q386. What is quantization granularity?**

The set of elements sharing quantization parameters, such as per-tensor, per-channel, per-group or per-token.


**Q387. What is weight-only quantization?**

Compress model weights while activations generally use higher precision. Kernels may dequantize weights during computation.


**Q388. What is PTQ?**

Post-training quantization converts an already trained model using calibration or weight statistics, without conventional full retraining.


**Q389. What is QAT?**

Quantization-aware training simulates quantization effects during training so parameters adapt to deployment precision constraints.


**Q390. What is a calibration dataset?**

Representative inputs used to estimate activation distributions or quantization parameters. Distribution mismatch can hurt deployment quality.


**Q391. What is GPTQ?**

A post-training weight quantization approach using approximate second-order information to minimize reconstruction error during layerwise quantization.


**Q392. What is AWQ?**

Activation-aware weight quantization uses activation statistics to identify and protect important weight channels through scaling and quantization choices.


**Q393. What is SmoothQuant?**

A method transferring some activation quantization difficulty to weights via mathematically equivalent channel scaling, facilitating low-precision inference.


**Q394. What is KV-cache quantization?**

Store attention key/value tensors at reduced precision. It can increase concurrency or context capacity but requires supported kernels and quality checks.


**Q395. Does INT4 always double speed versus INT8?**

No. Kernel support, dequantization overhead, shape, memory bandwidth and hardware determine actual speed.


**Q396. What is saturation in quantization?**

Values outside representable range are clipped. Excessive saturation can destroy important information; calibration balances clipping and resolution.


**Q397. What is quantization error?**

The difference between original and reconstructed values, determined by step size, clipping and distribution. Evaluate task impact as well as reconstruction error.


**Q398. Why do outliers matter?**

A few large values can force a large shared scale and reduce resolution for ordinary values. Group/channel scaling or outlier-aware methods may help.


**Q399. How do you evaluate a quantized LLM?**

Compare task quality, long-context behavior, latency, throughput, peak memory and numerical stability with a matched higher-precision baseline.


**Q400. How do you choose a precision format for production?**

Start with hardware/kernel support and quality constraints, benchmark realistic workloads, compare cost and memory, and implement rollback for regressions.


## 17 — LLM inference, scheduling and memory

**Q401. What is prefill?**

Process input tokens through the model to create hidden states and attention KV cache, typically with substantial parallelism across tokens.


**Q402. What is decode?**

Autoregressive generation of output tokens using the current sequence state and cache. Each ordinary decode step adds one token per active sequence.


**Q403. What is KV caching?**

Store previous attention key/value projections so new queries need not recompute them for earlier tokens. It increases memory use to reduce redundant computation.


**Q404. What is the standard KV-cache memory formula?**

2 × batch × layers × sequence length × KV heads × head dimension × bytes per element, for uniform dense cached layers, excluding overhead and sharing.


**Q405. Why does GQA reduce inference memory?**

Multiple query heads share fewer KV heads, reducing stored key/value elements per token. Query-head count still influences attention compute.


**Q406. Why is decoding often memory-bound?**

At low batch, model weights must be read for relatively few token computations, and cached KV data must be accessed. Arithmetic intensity may be below the compute/bandwidth crossover.


**Q407. What is static batching?**

Collect a fixed batch and run it together until completion or a defined boundary. Short requests may wait for long ones.


**Q408. What is continuous batching?**

Schedule requests at iteration boundaries, adding new requests and removing completed ones to improve device utilization and reduce wasted slots.


**Q409. What is PagedAttention?**

Manage KV cache using fixed-size physical blocks and per-sequence logical block mapping, reducing contiguous-allocation waste and enabling sharing in supported cases.


**Q410. What is internal fragmentation in KV paging?**

Unused capacity in partially filled blocks. Smaller blocks can reduce waste but increase mapping and scheduling overhead.


**Q411. What is prefix caching?**

Reuse cached KV blocks for compatible identical prompt prefixes. Keying must account for model, adapter, positions and tenant isolation requirements.


**Q412. What is chunked prefill?**

Split long prompt processing into smaller scheduling units to interleave with decoding and control latency interference.


**Q413. What is head-of-line blocking?**

One long or expensive request delays subsequent work in a queue. Scheduling and workload isolation can reduce it.


**Q414. What is speculative decoding?**

A draft model or mechanism proposes tokens, and the target verifies them in parallel using an acceptance/correction rule. Proper algorithms preserve the target distribution.


**Q415. When is speculative decoding ineffective?**

Low acceptance, expensive draft generation, verification overhead or saturated workloads may negate benefit. Benchmark end-to-end under target load.


**Q416. What is disaggregated prefill/decode serving?**

Run prefill and decoding on separate worker pools and transfer KV state. Independent scaling may improve SLOs but transfer and coordination can dominate.


**Q417. What is an inference scheduler?**

It decides which requests and token budgets execute in each step, balancing latency, throughput, fairness and memory constraints.


**Q418. What is admission control?**

Reject, delay or route requests before admitting work that would violate capacity or SLO limits. Use token, context and concurrency estimates.


**Q419. What is request preemption?**

Suspend or evict work to free capacity, then resume or recompute if supported. It can harm tail latency and waste compute.


**Q420. What is a sliding-window attention cache?**

Retain only recent keys/values for layers using local-window attention. Global-attention layers may still need full history.


**Q421. What is prefix-aware routing?**

Route requests toward replicas that may already hold relevant cached prefixes, balanced against queue load and tenant security.


**Q422. What is multi-token prediction?**

Train or use additional prediction heads to propose future tokens. Serving speedups depend on acceptance, verification and architecture support.


**Q423. What is constrained decoding?**

Restrict token choices using a grammar or schema to produce valid structured outputs. It enforces syntax, not necessarily semantic correctness.


**Q424. How do you benchmark a serving engine fairly?**

Match checkpoint, precision, tokenizer, prompt/output distributions, decoding settings, arrival process and SLOs; include warmup, errors and tail latencies.


**Q425. How do you debug repeated serving OOM?**

Inspect static weights, KV occupancy, context limits, active sequence count, graph capture, temporary buffers, allocator state and request spikes; constrain admission before restarting blindly.


## 18 — Production APIs, reliability, deployment and LLMOps

**Q426. What is a production model API?**

An authenticated, versioned interface for inference with defined request schemas, limits, errors, observability and service objectives.


**Q427. What is an OpenAI-compatible API?**

A service implementing compatible endpoint and message conventions for supported clients. Compatibility does not imply identical features or behavior.


**Q428. What is HTTP streaming for LLMs?**

Send generated chunks incrementally, often using server-sent events, reducing perceived latency without necessarily reducing total completion time.


**Q429. How do you handle client cancellation?**

Propagate disconnect/cancellation to the engine, release scheduler and KV resources and record canceled requests separately.


**Q430. What is an idempotency key?**

A client-supplied identifier allowing retry deduplication for an operation. Generation may be stochastic, so define caching and billing semantics explicitly.


**Q431. What is a timeout budget?**

An end-to-end deadline partitioned across queue, gateway, inference and dependencies. Propagate remaining time to avoid useless work after client timeout.


**Q432. What is backpressure?**

A mechanism preventing producers from overwhelming consumers through bounded queues, flow control, admission or explicit rejections.


**Q433. What is a circuit breaker?**

Temporarily stop calls to a failing dependency when errors exceed criteria, then probe recovery. It limits cascades but needs safe fallback behavior.


**Q434. What is a retry storm?**

Many clients retry simultaneously after failure, worsening overload. Use bounded attempts, exponential backoff, jitter and deadline awareness.


**Q435. What is containerization?**

Package an application and dependencies into an isolated execution image. GPU access still requires compatible host drivers and runtime configuration.


**Q436. What is a Kubernetes pod?**

The smallest deployable scheduling unit containing one or more containers sharing selected resources and network namespace.


**Q437. What is a Kubernetes Deployment?**

A controller managing replicated stateless pods and rolling updates. Model artifacts and persistent state should be handled explicitly.


**Q438. What is a Kubernetes Service?**

A stable network endpoint routing traffic to selected ready pods, subject to configuration and network policies.


**Q439. What is a readiness probe?**

Determine whether a pod should receive service traffic. For LLMs, readiness should include completed model loading and necessary warmup.


**Q440. What is a liveness probe?**

Detect unrecoverable unhealthy execution and trigger restart. Do not restart healthy models merely because a normal inference request is slow.


**Q441. What is a startup probe?**

Allow slow initialization before liveness and readiness probes begin according to Kubernetes semantics; useful for loading large models.


**Q442. What is autoscaling?**

Adjust replica or resource capacity based on measured demand. For LLMs, queue delay, token load and SLO pressure may be more useful than CPU utilization alone.


**Q443. What is a canary deployment?**

Route a small, controlled fraction of traffic to a candidate version, compare safety, quality and reliability metrics, then expand or roll back.


**Q444. What is shadow traffic?**

Duplicate selected production requests to a candidate without using its output for the user. Respect privacy and cost and avoid executing external side effects.


**Q445. What is blue-green deployment?**

Maintain old and new environments and switch traffic after validation. It simplifies rollback but can temporarily double resource needs.


**Q446. What is a model registry?**

A versioned store/catalog of model artifacts, metadata, evaluations and approval status, used to control deployments and reproducibility.


**Q447. What is observability?**

Use metrics, logs and traces to understand system behavior. Instrument queue, model, gateway and dependencies with request correlation while protecting user data.


**Q448. What is a rollback plan?**

A tested method for restoring a known-good model, tokenizer, configuration and service routing when release gates fail.


**Q449. What is a disaster recovery objective?**

RTO specifies recovery time target; RPO specifies tolerable data loss measured in time. Design backups and restore drills accordingly.


**Q450. What should a production LLM runbook contain?**

Symptoms, dashboards, alert thresholds, triage steps, ownership, safe mitigation, rollback, escalation and post-incident review procedures.


## 19 — Performance metrics, capacity and cost engineering

**Q451. What is TTFT?**

Time to first token from request start, including relevant queue, preprocessing, prefill and first-token generation. Define whether network time is included.


**Q452. What is TPOT?**

Time per output token after the first token, often (completion time−TTFT)/(output tokens−1) for one request. Handle one-token outputs separately.


**Q453. What is inter-token latency?**

Time between consecutive streamed tokens or chunks. Its distribution exposes stalls hidden by average TPOT.


**Q454. What is request throughput?**

Completed requests per unit time. Interpret together with prompt/output length, error rate and concurrency.


**Q455. What is token throughput?**

Processed input or generated output tokens per second, measured over a defined time window. Specify whether throughput is aggregate or per request.


**Q456. What is goodput?**

Useful successful work completed within defined quality and latency objectives, rather than all completed work regardless of SLO violations.


**Q457. What is p95 latency?**

The 95th percentile of observed request latency: roughly 95% of samples are at or below it under the chosen quantile convention.


**Q458. Why not average p95 across replicas?**

Percentiles are nonlinear. Aggregate compatible histogram buckets or raw observations before estimating a fleet-wide percentile.


**Q459. What is an SLI?**

A service-level indicator: a defined measured quantity, such as fraction of successful requests completing within 2 seconds.


**Q460. What is an SLO?**

A target value for an SLI over a time window. It guides engineering reliability priorities.


**Q461. What is an SLA?**

A contractual service commitment, potentially with consequences for failing to meet defined terms. Not every internal SLO is an SLA.


**Q462. What is an error budget?**

The permitted unsuccessful fraction under an SLO over the specified window. It helps balance feature releases and reliability work.


**Q463. What is Little's law?**

For a stable system with consistent population boundaries, average in-system count L equals arrival/completion rate λ times average residence time W.


**Q464. What is a queueing saturation point?**

When offered demand approaches or exceeds sustainable service capacity, queues and tail latency grow. Actual behavior depends on workload and scheduler.


**Q465. What is capacity headroom?**

Unused capacity reserved for bursts, variability and failures. Choose based on measured workload, SLOs and failover requirements.


**Q466. What is open-loop load testing?**

Generate arrivals according to a schedule independent of completion times, revealing queue growth under offered load.


**Q467. What is closed-loop load testing?**

Clients submit new requests after previous ones complete, bounding concurrency. It can hide overload because arrival rate falls when latency increases.


**Q468. What is coordinated omission?**

A benchmark fails to generate or account for requests that would have arrived during stalls, underestimating latency tails.


**Q469. What is Prometheus?**

A time-series metrics system using scrape-based collection and a query language. Control label cardinality and histogram design.


**Q470. What is Grafana?**

A dashboard and visualization platform for metrics and other data sources, often used with Prometheus for operational monitoring.


**Q471. What is a high-cardinality metric label?**

A label with many possible values, such as request IDs. It can create excessive time series and memory usage; put unique IDs in logs/traces instead.


**Q472. What is cost per million output tokens?**

Total relevant serving cost divided by generated output tokens, multiplied by one million. Include idle resources and distinguish input workload.


**Q473. What is GPU scaling efficiency?**

Speedup divided by GPU count relative to a comparable one-GPU baseline, or generalized relative resource increase. Report workload and scaling regime.


**Q474. How do you investigate high p99 but acceptable median latency?**

Segment by queue time, prompt length, replica, batch, cache hit, failures and dependency timing; inspect traces and reproduce tail workload.


**Q475. How do you decide between a larger and smaller serving model?**

Compare task success, safety, SLOs and cost per successful outcome under actual traffic; a smaller model may require retries or escalation that erase savings.


## 20 — RAG, vector search and enterprise GenAI

**Q476. What is RAG?**

Retrieval-augmented generation retrieves relevant external evidence and provides it to a generator at inference time. It supports current knowledge and grounded responses without changing weights for each document update.


**Q477. When choose RAG over fine-tuning?**

Use retrieval when facts change, access controls or source attribution matter. Fine-tuning is useful for stable behavior, format and task adaptation. They can be combined.


**Q478. Why use an LLM if a vector database already returns documents?**

Retrieval selects evidence; a generator can synthesize, answer complex questions and format output. For exact lookups, a simpler deterministic response may be better.


**Q479. What is a retriever?**

A component selecting candidate evidence using lexical, dense, hybrid or structured queries.


**Q480. What is dense retrieval?**

Map queries and documents to vectors and rank by a similarity measure, enabling semantic matches beyond literal words.


**Q481. What is sparse retrieval?**

Rank documents using sparse term features such as BM25 or learned sparse representations. It is often strong for identifiers and exact terminology.


**Q482. What is hybrid retrieval?**

Combine lexical and semantic retrieval, often merging rankings or scores, to capture complementary evidence.


**Q483. What is BM25?**

A lexical ranking function using term frequency, inverse document frequency and document-length normalization with saturation.


**Q484. What is HNSW?**

Hierarchical navigable small world graphs support approximate nearest-neighbor search through layered graph traversal, trading memory and recall for speed.


**Q485. What is IVF indexing?**

Partition vectors into clusters and search selected partitions, trading search breadth, accuracy and memory/compute.


**Q486. What is product quantization?**

Compress vectors by quantizing subspaces independently, enabling approximate distance calculations with reduced memory.


**Q487. What is a reranker?**

A second-stage scorer reorders retrieved candidates, often using a cross-encoder jointly processing query and document for more precise relevance.


**Q488. What is chunking?**

Split documents into retrievable units. Size and overlap should preserve semantic context while controlling retrieval and generation token costs.


**Q489. What is metadata filtering?**

Restrict search candidates by attributes such as tenant, document type, time or authorization. Security-sensitive filters must be enforced independently of model instructions.


**Q490. What is top-k retrieval?**

Return up to k highest-ranked candidates. Tune k for recall, evidence precision, context capacity and latency.


**Q491. What is retrieval recall@k?**

Fraction of relevant items found in top-k, or a defined task-level hit criterion. State the relevance set and aggregation convention.


**Q492. What is MRR?**

Mean reciprocal rank, the mean of 1/rank of the first relevant result, with zero for no relevant result under common conventions.


**Q493. What is nDCG?**

Normalized discounted cumulative gain, rewarding highly ranked items with graded relevance relative to an ideal ranking.


**Q494. What is context precision?**

A measure of how much retrieved context is relevant, with definitions varying across frameworks. Specify the annotation and calculation method.


**Q495. What is groundedness?**

The degree to which answer claims are supported by supplied evidence. Groundedness is distinct from factual correctness when evidence itself is wrong.


**Q496. How do you reduce hallucinations in RAG?**

Improve retrieval and reranking, require evidence-aware responses, support abstention, validate citations, test unsupported claims and separate retrieved text from trusted instructions.


**Q497. How do you design RAG for millions of documents?**

Use versioned ingestion, deduplication, embeddings, scalable ANN with metadata filters, hybrid retrieval, reranking, caching, access controls, monitoring and incremental index updates.


**Q498. What is graph RAG?**

Retrieval using graph entities/relations or graph-derived summaries, potentially useful for multi-hop relationships. It adds extraction and maintenance complexity.


**Q499. What is vector pruning?**

Remove stale, duplicate or low-value indexed vectors using defined policies. Re-evaluate recall, deletion correctness and index health afterward.


**Q500. How do you evaluate RAG end to end?**

Measure retrieval recall/ranking, evidence coverage, groundedness, answer correctness, citation accuracy, latency, cost and security on representative queries.


## 21 — Agents, tool calling, safety and security

**Q501. What is an AI agent?**

A system using a model or policy to select actions, interact with tools or an environment and pursue tasks, often iteratively.


**Q502. What is agentic AI versus ordinary generation?**

Generation produces outputs from inputs; an agentic system can choose actions, observe results and revise plans. Degree of autonomy is a design property, not a universal ranking.


**Q503. What is function calling?**

Model outputs structured tool names and arguments. A trusted runtime validates authorization, schema and executes permitted actions.


**Q504. What is MCP?**

Model Context Protocol standardizes aspects of connecting AI applications with tools, resources and prompts. It does not itself grant blanket permission or eliminate security checks.


**Q505. What is tool schema validation?**

Check that generated arguments conform to types, bounds and allowed values before execution. Also validate semantics and user authorization.


**Q506. What is an agent state machine?**

Represent agent execution as states and transitions with explicit stopping, retry and error behavior, making workflows more predictable and testable.


**Q507. What is agent memory?**

Persist selected task state or past information for later use. Design scope, freshness, consent, retrieval and deletion rather than storing everything.


**Q508. What is a tool execution budget?**

Limits on actions, tokens, time and cost to prevent runaway loops and bound operational risk.


**Q509. What is human-in-the-loop approval?**

Require an authorized human confirmation before sensitive or irreversible operations or under low confidence.


**Q510. What is prompt injection?**

Untrusted content attempts to override intended model instructions or induce unauthorized actions. Treat external text as data, not executable authority.


**Q511. What is indirect prompt injection?**

Malicious instructions embedded in retrieved documents, webpages or tool outputs rather than directly supplied as a user request.


**Q512. What is a guardrail?**

A control enforcing or checking policy, schema, safety or business constraints before, during or after inference. It is not a guarantee of perfect safety.


**Q513. What is defense in depth?**

Combine independent controls such as authentication, least privilege, validation, isolation, output checks and auditing so one failure is not catastrophic.


**Q514. What is least privilege for AI tools?**

Give each operation only the permissions and data required for its task, with scoped credentials and enforced access controls outside the model.


**Q515. What is tenant isolation?**

Prevent users or organizations from accessing each other's data, cache, credentials, logs or resources, including during retrieval and shared inference.


**Q516. What is PII redaction?**

Identify and remove or transform personally identifiable information under a defined policy before storage, training or logging where appropriate.


**Q517. What is a secret-management system?**

A controlled service for storing, rotating and distributing credentials with access auditing. Do not embed keys in model prompts or public repositories.


**Q518. What is model supply-chain security?**

Verify sources, licenses, artifact integrity and dependencies; restrict unsafe deserialization, remote code and untrusted container images.


**Q519. What is sandboxing for code generation?**

Execute untrusted code in isolated, resource-limited environments with controlled filesystem, network and privileges. Containers alone may not provide sufficient isolation.


**Q520. What is an AI red-team evaluation?**

Systematically test misuse, security and policy failures using authorized adversarial scenarios, record findings and verify mitigations.


**Q521. Why is an output filter alone insufficient?**

It may miss harmful tool calls, data exfiltration or encoded content. Enforce permissions and policy at action boundaries, not just final text.


**Q522. What is a safe fallback?**

A lower-risk behavior when primary inference or tools fail, such as abstaining, using an approved model or routing to human review.


**Q523. What should an audit log record?**

Authorized action metadata, model/config version, decision outcome and relevant trace identifiers, with protected access and minimal sensitive content.


**Q524. How do you evaluate an agent?**

Measure task completion, action correctness, tool errors, cost, latency, safety, recovery and success under changed environments, using reproducible test cases.


**Q525. How do you prevent infinite agent loops?**

Use explicit terminal conditions, step/time/token limits, repeated-state detection, bounded retries and escalation when progress stops.


## 22 — Senior system design and production troubleshooting

**Q526. Design an end-to-end LLM post-training platform.**

Version data and base artifacts; orchestrate SFT, preference/RL and distillation jobs; track distributed resources and checkpoints; run independent release gates; register approved models and deploy with canaries, monitoring and rollback.


**Q527. Design a preference-data annotation service.**

Generate diverse candidate pairs, randomize order, apply rubrics, capture annotator agreement and provenance, adjudicate disagreements, protect sensitive content and version datasets with group-aware splits.


**Q528. Design a distributed RLHF platform.**

Separate or colocate rollout, reward, reference, critic and training roles based on memory and bandwidth. Track policy version per rollout, aggregate token-level statistics, checkpoint state and validate quality independently.


**Q529. Design a GRPO system for coding.**

Use a versioned problem bank, generate grouped completions, execute in hardened sandboxes, calculate verified rewards and group advantages, train with controlled ratios and evaluate held-out problem families.


**Q530. Design a distillation data factory.**

Sample diverse prompts, score teacher outputs, validate and filter, retain provenance and costs, cache permitted targets, train students, compare to baselines and gate deployment on quality/cost trade-offs.


**Q531. Design a multi-tenant inference gateway.**

Authenticate, authorize, validate request and token limits, enforce quotas, route by model and adapter, stream responses, propagate cancellation, isolate tenant caches and audit usage without leaking prompts.


**Q532. Design a 70B model serving solution.**

Estimate weight, KV and transient memory; select precision and TP/PP layout using interconnect topology; benchmark workload, choose replica count with headroom, secure internal ports and validate failure recovery.


**Q533. Design a model router using two model sizes.**

Route easy tasks to a small model using validated features or confidence, escalate hard cases to a larger model, track quality and cost conditional on route, and enforce deadlines and fallback limits.


**Q534. Design a RAG system for changing enterprise policies.**

Use document versioning, incremental indexing and deletions, access-filtered hybrid retrieval, reranking, citation-aware generation and abstention. Evaluate freshness, correctness, security and operational SLOs.


**Q535. Design a model registry with release approvals.**

Store immutable model/tokenizer/config digests, dataset lineage, evaluation results, approvals and signed deployment manifests; support reproducible promotion and rollback.


**Q536. Design an LLM evaluation pipeline in CI/CD.**

Run unit/smoke tests per change, scheduled representative benchmark suites, paired regressions against production, security checks and explicit acceptance gates before staged rollout.


**Q537. Design an autoscaler for inference workloads.**

Measure arrival and token distributions, queue delay, active tokens, cache pressure and SLO attainment; scale with warmup awareness, hysteresis and minimum capacity for failures.


**Q538. Design a streaming API for long responses.**

Use asynchronous streaming, bounded buffers, token deadlines, cancellation propagation, structured error events, usage accounting and consistent request tracing.


**Q539. Design a safe feedback-learning loop.**

Collect consented feedback, redact and review, assign provenance and quality labels, separate training and evaluation, version datasets and require offline gates before deploying updates.


**Q540. Design a capacity test for a production LLM.**

Replay realistic prompt/output distributions with open-loop arrivals, ramp load, capture TTFT/TPOT/p99/errors/goodput, test bursts and replica loss and identify maximum sustainable SLO-conforming load.


**Q541. Your SFT model emits user role tokens in answers. What do you check?**

Inspect chat template and generation prefix, special-token handling, EOS targets, assistant masks and training examples. Compare formatted inputs to the original model's template.


**Q542. Training loss is NaN immediately. What do you check?**

Check inputs, labels, all-masked batches, logits, precision overflow, invalid divisions, learning rate and gradient norms; reproduce in FP32 on a small batch.


**Q543. LoRA checkpoints reload but output is unchanged. What do you check?**

Verify adapter activation, base revision, saved target modules, merge status, nonzero deltas and deterministic output comparisons; test adapter-on versus adapter-off logits.


**Q544. DPO training improves preference accuracy but hurts factuality. What do you do?**

Audit preference labels and judge biases, compare independent factual tests and chosen likelihood, reduce update intensity or modify data, and reject the checkpoint if gates fail.


**Q545. RL reward rises while independent accuracy falls. What do you do?**

Investigate reward hacking, parser loopholes, length correlation and policy drift. Strengthen verifiers, add independent tests and revert to a validated checkpoint.


**Q546. GPU memory usage grows with longer generations. Why?**

KV cache typically grows with sequence length; concurrent requests and retained state amplify it. Check cache accounting, paging, cancellation cleanup and admission constraints.


**Q547. A distributed job hangs after one rank OOMs. What do you do?**

Detect the failed rank, stop the entire job coherently, collect logs, restore a known-good checkpoint and adjust memory limits or partitioning; avoid leaving other ranks blocked indefinitely.


**Q548. P99 TTFT regresses after a new deployment. How do you investigate?**

Compare arrival mix, queue time, prompt token lengths, prefill throughput, cache hit rate, graph compilation and warmup, then isolate model/config/runtime differences and roll back if necessary.


**Q549. A new quantized model is cheaper but task failure rate doubles. Ship it?**

Not automatically. Compare cost per successful task, quality and safety gates, fallback costs and segment-specific regressions. Keep the prior model until requirements are met.


**Q550. How do you communicate a failed research experiment in an interview?**

State hypothesis, controlled setup, measured result, suspected cause and what evidence supports it. Explain next experiment and limitations without inventing favorable metrics.


## 23 — Practical implementation and code-review questions

**Q551. How do you implement stable log-softmax in PyTorch?**

Use z−torch.logsumexp(z, dim=-1, keepdim=True), or the fused log_softmax. Avoid log(softmax(z)) because underflow can create negative infinity.


**Q552. How do you implement masked cross-entropy for causal language modeling?**

Shift logits left and targets right; flatten valid dimensions; call cross_entropy with ignore_index=-100. Reject or explicitly handle batches with zero valid targets.


**Q553. How do you calculate sequence response log probabilities?**

Shift logits/labels, create a valid mask, replace ignored IDs with a safe gather index, gather from log_softmax, zero masked positions and sum over tokens.


**Q554. How do you implement causal attention for equal query/key lengths?**

Compute scores=q @ k.transpose(-2,-1)/sqrt(d), mask strictly upper triangle to negative infinity, softmax over keys, multiply by v. Handle padding and fully masked rows explicitly.


**Q555. How do you implement RMSNorm?**

Compute x * rsqrt(mean(x.float()**2, dim=-1, keepdim=True)+eps), then apply learned scale and appropriate dtype. Compare reference forward and backward.


**Q556. How do you implement a minimal LoRA layer?**

Freeze base Linear; initialize A randomly and B to zero; return base(x)+(alpha/r)*((x @ A.T) @ B.T). Register trainable factors as Parameters.


**Q557. How do you verify a LoRA merge?**

Compute W_new=W+(alpha/r)*(B@A), compare merged and unmerged outputs on random inputs in eval mode within dtype tolerances, and ensure merge is applied exactly once.


**Q558. How do you implement the Bradley–Terry reward loss?**

Use torch.nn.functional.softplus(rejected_scores−chosen_scores).mean(), with paired scalar scores and gradients flowing to the reward model.


**Q559. How do you implement standard DPO loss?**

Compute policy margin minus fixed-reference margin, multiply by beta, then return −F.logsigmoid(margin).mean(). Test identical policy/reference gives ln2.


**Q560. How do you implement PPO clipping?**

r=exp(new_logp−old_logp.detach()); a=adv.detach(); loss=−minimum(r*a, clamp(r,1−eps,1+eps)*a). Aggregate only valid response positions.


**Q561. How do you implement GAE in a loop?**

Traverse time backward: delta=r+gamma*next_value*nonterminal−value; gae=delta+gamma*lambda*nonterminal*gae; store gae. Returns are advantage+value estimates.


**Q562. How do you implement GRPO advantages?**

For each prompt group, subtract its mean reward and divide by standard deviation plus epsilon where configured. Define population/sample variance convention and handle all-equal rewards.


**Q563. How do you implement a leave-one-out baseline?**

For G>1, baseline_i=(sum_rewards−r_i)/(G−1); advantage=r_i−baseline_i. Validate grouping and avoid division by zero.


**Q564. How do you implement masked logit distillation?**

Compute teacher softmax and student log_softmax at temperature T, use tokenwise KL(teacher||student), sum vocabulary dimension, average over valid response positions and multiply by T².


**Q565. How do you implement symmetric INT8 quantization?**

s=max(abs(x))/127 with a zero-range guard; q=round(x/s).clamp(-127,127).to(int8); reconstruct s*q. For channels, compute scales over appropriate axes.


**Q566. How do you implement pass@k without huge binomial integers?**

If n−c<k return 1; otherwise calculate 1−product((n−c−i)/(n−i) for i in range(k)). Validate 1≤k≤n and 0≤c≤n.


**Q567. How do you implement paired bootstrap confidence intervals?**

Compute per-example model score differences, resample common indices with replacement, calculate mean differences and take percentile bounds under the chosen bootstrap procedure.


**Q568. How do you implement cosine similarity robustly?**

Normalize each vector by a norm clamped to a small epsilon and take dot products. Decide explicit semantics for zero vectors and test batch axes.


**Q569. How do you implement top-p sampling?**

Sort probabilities descending, compute cumulative sums, keep tokens through the first threshold-crossing token, renormalize and sample, then map back to original IDs.


**Q570. How do you implement a token bucket limiter?**

Maintain capacity and refill rate; on request update tokens=min(capacity,tokens+elapsed*rate), consume requested tokens if available. Use atomic updates and a monotonic clock.


**Q571. How do you implement a bounded async worker queue?**

Use asyncio.Queue(maxsize=N), enqueue with timeout or reject on full, run a fixed worker pool, propagate cancellation and call task_done in finally blocks.


**Q572. How do you implement an LRU cache?**

Use an ordered mapping or hash map plus doubly linked list; move hits to most-recent position, evict least-recent on capacity overflow. Synchronize concurrent updates.


**Q573. How do you implement a simple paged KV allocator?**

Maintain free physical block IDs, per-sequence logical block tables and reference counts. Allocate blocks as needed, handle exhaustion and release blocks when no sequence references them.


**Q574. How do you time GPU operations correctly?**

Warm up, record CUDA events around the measured operations and synchronize before reading elapsed time, or use synchronized host timings for end-to-end latency.


**Q575. How do you implement DDP metric reduction?**

Accumulate local numerator and denominator, all-reduce both sums across the correct data-parallel group, then divide once. Do not average unequal-size per-rank means.


## 24 — Research ownership, project defense and consulting interviews

**Q576. How would you introduce your LLM post-training project?**

Describe the real problem and baseline, dataset and method, your contribution, measured quality and systems results, and limitations. Do not claim experiments you have not run.


**Q577. How would you justify your choice of base model?**

Explain license, baseline quality, tokenizer, architecture, available compute, deployment support and evaluation evidence. Model popularity alone is insufficient.


**Q578. How do you choose a fine-tuning dataset size?**

Start with a representative curated subset and plot validation quality versus data and compute. Add data where error analysis indicates coverage gaps.


**Q579. How do you justify your choice of SFT, DPO or GRPO?**

Match algorithm to feedback available: demonstrations, static preferences or interactive/verifiable rewards. Compare compute, stability and independent quality results.


**Q580. How would you present a model improvement to a business stakeholder?**

Translate benchmark gains into task success, time saved, error reductions and cost per task, with uncertainty, risks and deployment assumptions.


**Q581. What if stakeholders request a guaranteed hallucination-free model?**

Explain that unrestricted generation cannot guarantee this; define bounded tasks, trusted evidence, validation, abstention and risk-based human review.


**Q582. How do you prioritize accuracy versus latency?**

Define task-specific quality and latency requirements, measure Pareto trade-offs, use routing or smaller models only where quality gates remain satisfied.


**Q583. How do you handle a missing training-data license?**

Exclude or quarantine the source until usage rights are established; document provenance and substitute appropriately licensed data.


**Q584. How do you estimate an experiment budget?**

Calculate expected tokens, model FLOPs, measured throughput, rollout generation, scoring, evaluation and infrastructure overhead; include failed-run and tuning reserves.


**Q585. How do you decide whether to reproduce a paper?**

Check relevance, assumptions, available code/data/compute and measurable hypotheses. Begin with a small faithful experiment and disclose deviations.


**Q586. What makes an experimental comparison fair?**

Comparable data splits, model initialization, token/compute budgets where appropriate, tuning effort, decoding settings and evaluation; report unavoidable differences.


**Q587. How do you identify a meaningful research contribution?**

Demonstrate a clearly stated improvement or insight against credible baselines, supported by controlled experiments, limitations and reproducibility.


**Q588. How do you report a negative result?**

Describe the hypothesis, method, controls, uncertainty and evidence of failure. Negative results can guide design if the experiment is rigorous.


**Q589. How do you avoid overclaiming large-scale experience?**

State exactly which model sizes, GPU counts, token volumes and traffic you actually tested. Explain how the architecture could scale without claiming that it already has.


**Q590. How would you handle a production incident as a senior engineer?**

Protect users, stabilize service, establish incident ownership, communicate status, gather evidence, apply safe mitigation, verify recovery and conduct a blameless review.


**Q591. How do you review a teammate's training code?**

Check objective correctness, masks, gradient flow, data splits, numerical stability, resource use, checkpointing, reproducibility and tests. Explain issues with concrete reproductions.


**Q592. How do you select between open-weight and hosted models?**

Assess data governance, license, quality, latency, customization, reliability, operational burden and total cost; consider hybrid routing if justified.


**Q593. What is the difference between model and system performance?**

Model metrics evaluate a checkpoint on defined tasks; system metrics include prompts, retrieval, tools, serving, safety and user outcomes. Both require evaluation.


**Q594. How would you validate an enterprise AI proof of concept?**

Define representative tasks and acceptance criteria, compare baseline and candidate on held-out inputs, test risks and estimate cost/latency before scaling.


**Q595. How do you handle a requirement to use a specific cloud platform?**

Map requirements to available compute, storage, networking, managed serving and monitoring; verify regional, privacy and cost constraints rather than assuming a vendor service solves all problems.


**Q596. How would you explain model drift to a client?**

The deployed system may face changed inputs, knowledge, user behavior or outcomes. Monitor distribution and quality, investigate causes and update retrieval or model only when justified.


**Q597. How would you explain why model accuracy alone is insufficient?**

Production success also requires reliability, safety, response time, cost, accessibility, calibration and task relevance; high aggregate accuracy may hide severe slice failures.


**Q598. How would you answer a question about a technique you have not implemented?**

Explain the known principle, clearly distinguish theory from hands-on experience, discuss how you would validate it and identify gaps rather than inventing details.


**Q599. How do you choose what to build first in a new AI initiative?**

Define a narrow valuable task, establish an evaluation baseline, validate data and constraints, build the smallest end-to-end prototype, then optimize measured bottlenecks.


**Q600. How should a technical portfolio support senior-level claims?**

Publish reproducible code, tests, immutable configs, measured baselines and ablations, architecture, deployment runbooks and limitations, while avoiding proprietary data and credentials.


## 25 — Worked numerical drills: Cross-entropy

**Q601. A correct token has probability 0.05. Compute its negative log-likelihood.**

NLL = −ln(0.05) = 2.9957 nats. Lower loss means higher probability for this target.


**Q602. A correct token has probability 0.10. Compute its negative log-likelihood.**

NLL = −ln(0.10) = 2.3026 nats. Lower loss means higher probability for this target.


**Q603. A correct token has probability 0.15. Compute its negative log-likelihood.**

NLL = −ln(0.15) = 1.8971 nats. Lower loss means higher probability for this target.


**Q604. A correct token has probability 0.20. Compute its negative log-likelihood.**

NLL = −ln(0.20) = 1.6094 nats. Lower loss means higher probability for this target.


**Q605. A correct token has probability 0.25. Compute its negative log-likelihood.**

NLL = −ln(0.25) = 1.3863 nats. Lower loss means higher probability for this target.


**Q606. A correct token has probability 0.30. Compute its negative log-likelihood.**

NLL = −ln(0.30) = 1.2040 nats. Lower loss means higher probability for this target.


**Q607. A correct token has probability 0.35. Compute its negative log-likelihood.**

NLL = −ln(0.35) = 1.0498 nats. Lower loss means higher probability for this target.


**Q608. A correct token has probability 0.40. Compute its negative log-likelihood.**

NLL = −ln(0.40) = 0.9163 nats. Lower loss means higher probability for this target.


**Q609. A correct token has probability 0.45. Compute its negative log-likelihood.**

NLL = −ln(0.45) = 0.7985 nats. Lower loss means higher probability for this target.


**Q610. A correct token has probability 0.50. Compute its negative log-likelihood.**

NLL = −ln(0.50) = 0.6931 nats. Lower loss means higher probability for this target.


**Q611. A correct token has probability 0.55. Compute its negative log-likelihood.**

NLL = −ln(0.55) = 0.5978 nats. Lower loss means higher probability for this target.


**Q612. A correct token has probability 0.60. Compute its negative log-likelihood.**

NLL = −ln(0.60) = 0.5108 nats. Lower loss means higher probability for this target.


**Q613. A correct token has probability 0.65. Compute its negative log-likelihood.**

NLL = −ln(0.65) = 0.4308 nats. Lower loss means higher probability for this target.


**Q614. A correct token has probability 0.70. Compute its negative log-likelihood.**

NLL = −ln(0.70) = 0.3567 nats. Lower loss means higher probability for this target.


**Q615. A correct token has probability 0.75. Compute its negative log-likelihood.**

NLL = −ln(0.75) = 0.2877 nats. Lower loss means higher probability for this target.


## 26 — Worked numerical drills: Perplexity

**Q616. Mean token NLL is 0.2 nats. What is perplexity?**

PPL = exp(0.2) = 1.2214. Compare only under compatible tokenization and evaluation conditions.


**Q617. Mean token NLL is 0.4 nats. What is perplexity?**

PPL = exp(0.4) = 1.4918. Compare only under compatible tokenization and evaluation conditions.


**Q618. Mean token NLL is 0.6 nats. What is perplexity?**

PPL = exp(0.6) = 1.8221. Compare only under compatible tokenization and evaluation conditions.


**Q619. Mean token NLL is 0.8 nats. What is perplexity?**

PPL = exp(0.8) = 2.2255. Compare only under compatible tokenization and evaluation conditions.


**Q620. Mean token NLL is 1.0 nats. What is perplexity?**

PPL = exp(1.0) = 2.7183. Compare only under compatible tokenization and evaluation conditions.


**Q621. Mean token NLL is 1.2 nats. What is perplexity?**

PPL = exp(1.2) = 3.3201. Compare only under compatible tokenization and evaluation conditions.


**Q622. Mean token NLL is 1.4 nats. What is perplexity?**

PPL = exp(1.4) = 4.0552. Compare only under compatible tokenization and evaluation conditions.


**Q623. Mean token NLL is 1.6 nats. What is perplexity?**

PPL = exp(1.6) = 4.9530. Compare only under compatible tokenization and evaluation conditions.


**Q624. Mean token NLL is 1.8 nats. What is perplexity?**

PPL = exp(1.8) = 6.0496. Compare only under compatible tokenization and evaluation conditions.


**Q625. Mean token NLL is 2.0 nats. What is perplexity?**

PPL = exp(2.0) = 7.3891. Compare only under compatible tokenization and evaluation conditions.


**Q626. Mean token NLL is 2.2 nats. What is perplexity?**

PPL = exp(2.2) = 9.0250. Compare only under compatible tokenization and evaluation conditions.


**Q627. Mean token NLL is 2.4 nats. What is perplexity?**

PPL = exp(2.4) = 11.0232. Compare only under compatible tokenization and evaluation conditions.


**Q628. Mean token NLL is 2.6 nats. What is perplexity?**

PPL = exp(2.6) = 13.4637. Compare only under compatible tokenization and evaluation conditions.


**Q629. Mean token NLL is 2.8 nats. What is perplexity?**

PPL = exp(2.8) = 16.4446. Compare only under compatible tokenization and evaluation conditions.


**Q630. Mean token NLL is 3.0 nats. What is perplexity?**

PPL = exp(3.0) = 20.0855. Compare only under compatible tokenization and evaluation conditions.


## 27 — Worked numerical drills: Softmax

**Q631. For logits [0.25, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−0.25)) = 0.5622.


**Q632. For logits [0.50, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−0.50)) = 0.6225.


**Q633. For logits [0.75, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−0.75)) = 0.6792.


**Q634. For logits [1.00, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−1.00)) = 0.7311.


**Q635. For logits [1.25, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−1.25)) = 0.7773.


**Q636. For logits [1.50, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−1.50)) = 0.8176.


**Q637. For logits [1.75, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−1.75)) = 0.8520.


**Q638. For logits [2.00, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−2.00)) = 0.8808.


**Q639. For logits [2.25, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−2.25)) = 0.9047.


**Q640. For logits [2.50, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−2.50)) = 0.9241.


**Q641. For logits [2.75, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−2.75)) = 0.9399.


**Q642. For logits [3.00, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−3.00)) = 0.9526.


**Q643. For logits [3.25, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−3.25)) = 0.9627.


**Q644. For logits [3.50, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−3.50)) = 0.9707.


**Q645. For logits [3.75, 0], compute the first-token softmax probability.**

Subtract the maximum; p = 1/(1+exp(−3.75)) = 0.9770.


## 28 — Worked numerical drills: Cross-entropy gradient

**Q646. For binary logits with predicted target probability 0.05, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.05−1 = -0.95; gradient descent increases the target logit.


**Q647. For binary logits with predicted target probability 0.10, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.10−1 = -0.90; gradient descent increases the target logit.


**Q648. For binary logits with predicted target probability 0.15, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.15−1 = -0.85; gradient descent increases the target logit.


**Q649. For binary logits with predicted target probability 0.20, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.20−1 = -0.80; gradient descent increases the target logit.


**Q650. For binary logits with predicted target probability 0.25, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.25−1 = -0.75; gradient descent increases the target logit.


**Q651. For binary logits with predicted target probability 0.30, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.30−1 = -0.70; gradient descent increases the target logit.


**Q652. For binary logits with predicted target probability 0.35, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.35−1 = -0.65; gradient descent increases the target logit.


**Q653. For binary logits with predicted target probability 0.40, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.40−1 = -0.60; gradient descent increases the target logit.


**Q654. For binary logits with predicted target probability 0.45, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.45−1 = -0.55; gradient descent increases the target logit.


**Q655. For binary logits with predicted target probability 0.50, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.50−1 = -0.50; gradient descent increases the target logit.


**Q656. For binary logits with predicted target probability 0.55, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.55−1 = -0.45; gradient descent increases the target logit.


**Q657. For binary logits with predicted target probability 0.60, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.60−1 = -0.40; gradient descent increases the target logit.


**Q658. For binary logits with predicted target probability 0.65, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.65−1 = -0.35; gradient descent increases the target logit.


**Q659. For binary logits with predicted target probability 0.70, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.70−1 = -0.30; gradient descent increases the target logit.


**Q660. For binary logits with predicted target probability 0.75, what is the derivative of cross-entropy with respect to the target logit?**

For softmax cross-entropy, dL/dz = p−y. Target derivative = 0.75−1 = -0.25; gradient descent increases the target logit.


## 29 — Worked numerical drills: LoRA parameters

**Q661. A 4096 × 4096 projection uses LoRA rank 4. How many adapter weights are trained?**

r(d_in+d_out) = 4×8192 = 32,768; 0.195% of the original matrix, excluding bias and other modules.


**Q662. A 4096 × 4096 projection uses LoRA rank 8. How many adapter weights are trained?**

r(d_in+d_out) = 8×8192 = 65,536; 0.391% of the original matrix, excluding bias and other modules.


**Q663. A 4096 × 4096 projection uses LoRA rank 12. How many adapter weights are trained?**

r(d_in+d_out) = 12×8192 = 98,304; 0.586% of the original matrix, excluding bias and other modules.


**Q664. A 4096 × 4096 projection uses LoRA rank 16. How many adapter weights are trained?**

r(d_in+d_out) = 16×8192 = 131,072; 0.781% of the original matrix, excluding bias and other modules.


**Q665. A 4096 × 4096 projection uses LoRA rank 20. How many adapter weights are trained?**

r(d_in+d_out) = 20×8192 = 163,840; 0.977% of the original matrix, excluding bias and other modules.


**Q666. A 4096 × 4096 projection uses LoRA rank 24. How many adapter weights are trained?**

r(d_in+d_out) = 24×8192 = 196,608; 1.172% of the original matrix, excluding bias and other modules.


**Q667. A 4096 × 4096 projection uses LoRA rank 28. How many adapter weights are trained?**

r(d_in+d_out) = 28×8192 = 229,376; 1.367% of the original matrix, excluding bias and other modules.


**Q668. A 4096 × 4096 projection uses LoRA rank 32. How many adapter weights are trained?**

r(d_in+d_out) = 32×8192 = 262,144; 1.562% of the original matrix, excluding bias and other modules.


**Q669. A 4096 × 4096 projection uses LoRA rank 36. How many adapter weights are trained?**

r(d_in+d_out) = 36×8192 = 294,912; 1.758% of the original matrix, excluding bias and other modules.


**Q670. A 4096 × 4096 projection uses LoRA rank 40. How many adapter weights are trained?**

r(d_in+d_out) = 40×8192 = 327,680; 1.953% of the original matrix, excluding bias and other modules.


**Q671. A 4096 × 4096 projection uses LoRA rank 44. How many adapter weights are trained?**

r(d_in+d_out) = 44×8192 = 360,448; 2.148% of the original matrix, excluding bias and other modules.


**Q672. A 4096 × 4096 projection uses LoRA rank 48. How many adapter weights are trained?**

r(d_in+d_out) = 48×8192 = 393,216; 2.344% of the original matrix, excluding bias and other modules.


**Q673. A 4096 × 4096 projection uses LoRA rank 52. How many adapter weights are trained?**

r(d_in+d_out) = 52×8192 = 425,984; 2.539% of the original matrix, excluding bias and other modules.


**Q674. A 4096 × 4096 projection uses LoRA rank 56. How many adapter weights are trained?**

r(d_in+d_out) = 56×8192 = 458,752; 2.734% of the original matrix, excluding bias and other modules.


**Q675. A 4096 × 4096 projection uses LoRA rank 60. How many adapter weights are trained?**

r(d_in+d_out) = 60×8192 = 491,520; 2.930% of the original matrix, excluding bias and other modules.


## 30 — Worked numerical drills: LoRA scaling

**Q676. LoRA rank is 16 and alpha is 8. Compute standard adapter scaling.**

alpha/r = 8/16 = 0.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q677. LoRA rank is 16 and alpha is 16. Compute standard adapter scaling.**

alpha/r = 16/16 = 1.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q678. LoRA rank is 16 and alpha is 24. Compute standard adapter scaling.**

alpha/r = 24/16 = 1.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q679. LoRA rank is 16 and alpha is 32. Compute standard adapter scaling.**

alpha/r = 32/16 = 2.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q680. LoRA rank is 16 and alpha is 40. Compute standard adapter scaling.**

alpha/r = 40/16 = 2.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q681. LoRA rank is 16 and alpha is 48. Compute standard adapter scaling.**

alpha/r = 48/16 = 3.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q682. LoRA rank is 16 and alpha is 56. Compute standard adapter scaling.**

alpha/r = 56/16 = 3.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q683. LoRA rank is 16 and alpha is 64. Compute standard adapter scaling.**

alpha/r = 64/16 = 4.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q684. LoRA rank is 16 and alpha is 72. Compute standard adapter scaling.**

alpha/r = 72/16 = 4.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q685. LoRA rank is 16 and alpha is 80. Compute standard adapter scaling.**

alpha/r = 80/16 = 5.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q686. LoRA rank is 16 and alpha is 88. Compute standard adapter scaling.**

alpha/r = 88/16 = 5.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q687. LoRA rank is 16 and alpha is 96. Compute standard adapter scaling.**

alpha/r = 96/16 = 6.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q688. LoRA rank is 16 and alpha is 104. Compute standard adapter scaling.**

alpha/r = 104/16 = 6.50. This is standard LoRA scaling, not rank-stabilized scaling.


**Q689. LoRA rank is 16 and alpha is 112. Compute standard adapter scaling.**

alpha/r = 112/16 = 7.00. This is standard LoRA scaling, not rank-stabilized scaling.


**Q690. LoRA rank is 16 and alpha is 120. Compute standard adapter scaling.**

alpha/r = 120/16 = 7.50. This is standard LoRA scaling, not rank-stabilized scaling.


## 31 — Worked numerical drills: Gradient accumulation

**Q691. Microbatch size 2, 1 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×1×8 = 16 examples per update; count supervised tokens separately for variable-length sequences.


**Q692. Microbatch size 2, 2 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×2×8 = 32 examples per update; count supervised tokens separately for variable-length sequences.


**Q693. Microbatch size 2, 3 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×3×8 = 48 examples per update; count supervised tokens separately for variable-length sequences.


**Q694. Microbatch size 2, 4 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×4×8 = 64 examples per update; count supervised tokens separately for variable-length sequences.


**Q695. Microbatch size 2, 5 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×5×8 = 80 examples per update; count supervised tokens separately for variable-length sequences.


**Q696. Microbatch size 2, 6 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×6×8 = 96 examples per update; count supervised tokens separately for variable-length sequences.


**Q697. Microbatch size 2, 7 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×7×8 = 112 examples per update; count supervised tokens separately for variable-length sequences.


**Q698. Microbatch size 2, 8 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×8×8 = 128 examples per update; count supervised tokens separately for variable-length sequences.


**Q699. Microbatch size 2, 9 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×9×8 = 144 examples per update; count supervised tokens separately for variable-length sequences.


**Q700. Microbatch size 2, 10 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×10×8 = 160 examples per update; count supervised tokens separately for variable-length sequences.


**Q701. Microbatch size 2, 11 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×11×8 = 176 examples per update; count supervised tokens separately for variable-length sequences.


**Q702. Microbatch size 2, 12 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×12×8 = 192 examples per update; count supervised tokens separately for variable-length sequences.


**Q703. Microbatch size 2, 13 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×13×8 = 208 examples per update; count supervised tokens separately for variable-length sequences.


**Q704. Microbatch size 2, 14 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×14×8 = 224 examples per update; count supervised tokens separately for variable-length sequences.


**Q705. Microbatch size 2, 15 accumulation steps, and 8 data-parallel ranks: what is global batch size?**

2×15×8 = 240 examples per update; count supervised tokens separately for variable-length sequences.


## 32 — Worked numerical drills: Optimizer updates

**Q706. With 1024 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(1024/32) = 96 steps assuming complete batches, no skipped steps.


**Q707. With 2048 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(2048/32) = 192 steps assuming complete batches, no skipped steps.


**Q708. With 3072 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(3072/32) = 288 steps assuming complete batches, no skipped steps.


**Q709. With 4096 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(4096/32) = 384 steps assuming complete batches, no skipped steps.


**Q710. With 5120 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(5120/32) = 480 steps assuming complete batches, no skipped steps.


**Q711. With 6144 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(6144/32) = 576 steps assuming complete batches, no skipped steps.


**Q712. With 7168 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(7168/32) = 672 steps assuming complete batches, no skipped steps.


**Q713. With 8192 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(8192/32) = 768 steps assuming complete batches, no skipped steps.


**Q714. With 9216 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(9216/32) = 864 steps assuming complete batches, no skipped steps.


**Q715. With 10240 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(10240/32) = 960 steps assuming complete batches, no skipped steps.


**Q716. With 11264 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(11264/32) = 1056 steps assuming complete batches, no skipped steps.


**Q717. With 12288 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(12288/32) = 1152 steps assuming complete batches, no skipped steps.


**Q718. With 13312 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(13312/32) = 1248 steps assuming complete batches, no skipped steps.


**Q719. With 14336 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(14336/32) = 1344 steps assuming complete batches, no skipped steps.


**Q720. With 15360 examples, global batch 32 and 3 epochs, how many optimizer steps?**

3×(15360/32) = 1440 steps assuming complete batches, no skipped steps.


## 33 — Worked numerical drills: Reward model loss

**Q721. Chosen reward exceeds rejected reward by 0.2. Compute Bradley–Terry loss.**

−log sigmoid(0.2) = log(1+exp(−0.2)) = 0.5981.


**Q722. Chosen reward exceeds rejected reward by 0.4. Compute Bradley–Terry loss.**

−log sigmoid(0.4) = log(1+exp(−0.4)) = 0.5130.


**Q723. Chosen reward exceeds rejected reward by 0.6. Compute Bradley–Terry loss.**

−log sigmoid(0.6) = log(1+exp(−0.6)) = 0.4375.


**Q724. Chosen reward exceeds rejected reward by 0.8. Compute Bradley–Terry loss.**

−log sigmoid(0.8) = log(1+exp(−0.8)) = 0.3711.


**Q725. Chosen reward exceeds rejected reward by 1.0. Compute Bradley–Terry loss.**

−log sigmoid(1.0) = log(1+exp(−1.0)) = 0.3133.


**Q726. Chosen reward exceeds rejected reward by 1.2. Compute Bradley–Terry loss.**

−log sigmoid(1.2) = log(1+exp(−1.2)) = 0.2633.


**Q727. Chosen reward exceeds rejected reward by 1.4. Compute Bradley–Terry loss.**

−log sigmoid(1.4) = log(1+exp(−1.4)) = 0.2204.


**Q728. Chosen reward exceeds rejected reward by 1.6. Compute Bradley–Terry loss.**

−log sigmoid(1.6) = log(1+exp(−1.6)) = 0.1839.


**Q729. Chosen reward exceeds rejected reward by 1.8. Compute Bradley–Terry loss.**

−log sigmoid(1.8) = log(1+exp(−1.8)) = 0.1530.


**Q730. Chosen reward exceeds rejected reward by 2.0. Compute Bradley–Terry loss.**

−log sigmoid(2.0) = log(1+exp(−2.0)) = 0.1269.


**Q731. Chosen reward exceeds rejected reward by 2.2. Compute Bradley–Terry loss.**

−log sigmoid(2.2) = log(1+exp(−2.2)) = 0.1051.


**Q732. Chosen reward exceeds rejected reward by 2.4. Compute Bradley–Terry loss.**

−log sigmoid(2.4) = log(1+exp(−2.4)) = 0.0868.


**Q733. Chosen reward exceeds rejected reward by 2.6. Compute Bradley–Terry loss.**

−log sigmoid(2.6) = log(1+exp(−2.6)) = 0.0716.


**Q734. Chosen reward exceeds rejected reward by 2.8. Compute Bradley–Terry loss.**

−log sigmoid(2.8) = log(1+exp(−2.8)) = 0.0590.


**Q735. Chosen reward exceeds rejected reward by 3.0. Compute Bradley–Terry loss.**

−log sigmoid(3.0) = log(1+exp(−3.0)) = 0.0486.


## 34 — Worked numerical drills: DPO loss

**Q736. Policy log-probability margin is 0.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 0.5−1 = -0.5; loss = softplus(−0.2×Delta) = 0.7444.


**Q737. Policy log-probability margin is 1.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 1.0−1 = 0.0; loss = softplus(−0.2×Delta) = 0.6931.


**Q738. Policy log-probability margin is 1.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 1.5−1 = 0.5; loss = softplus(−0.2×Delta) = 0.6444.


**Q739. Policy log-probability margin is 2.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 2.0−1 = 1.0; loss = softplus(−0.2×Delta) = 0.5981.


**Q740. Policy log-probability margin is 2.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 2.5−1 = 1.5; loss = softplus(−0.2×Delta) = 0.5544.


**Q741. Policy log-probability margin is 3.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 3.0−1 = 2.0; loss = softplus(−0.2×Delta) = 0.5130.


**Q742. Policy log-probability margin is 3.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 3.5−1 = 2.5; loss = softplus(−0.2×Delta) = 0.4741.


**Q743. Policy log-probability margin is 4.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 4.0−1 = 3.0; loss = softplus(−0.2×Delta) = 0.4375.


**Q744. Policy log-probability margin is 4.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 4.5−1 = 3.5; loss = softplus(−0.2×Delta) = 0.4032.


**Q745. Policy log-probability margin is 5.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 5.0−1 = 4.0; loss = softplus(−0.2×Delta) = 0.3711.


**Q746. Policy log-probability margin is 5.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 5.5−1 = 4.5; loss = softplus(−0.2×Delta) = 0.3412.


**Q747. Policy log-probability margin is 6.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 6.0−1 = 5.0; loss = softplus(−0.2×Delta) = 0.3133.


**Q748. Policy log-probability margin is 6.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 6.5−1 = 5.5; loss = softplus(−0.2×Delta) = 0.2873.


**Q749. Policy log-probability margin is 7.0, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 7.0−1 = 6.0; loss = softplus(−0.2×Delta) = 0.2633.


**Q750. Policy log-probability margin is 7.5, reference margin is 1, beta is 0.2. Compute DPO loss.**

Delta = 7.5−1 = 6.5; loss = softplus(−0.2×Delta) = 0.2410.


## 35 — Worked numerical drills: PPO positive advantage

**Q751. PPO ratio is 0.1, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.1, 2×clip(0.1,0.8,1.2)) = 0.20. Minimize its negative in code.


**Q752. PPO ratio is 0.2, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.2, 2×clip(0.2,0.8,1.2)) = 0.40. Minimize its negative in code.


**Q753. PPO ratio is 0.3, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.3, 2×clip(0.3,0.8,1.2)) = 0.60. Minimize its negative in code.


**Q754. PPO ratio is 0.4, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.4, 2×clip(0.4,0.8,1.2)) = 0.80. Minimize its negative in code.


**Q755. PPO ratio is 0.5, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.5, 2×clip(0.5,0.8,1.2)) = 1.00. Minimize its negative in code.


**Q756. PPO ratio is 0.6, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.6, 2×clip(0.6,0.8,1.2)) = 1.20. Minimize its negative in code.


**Q757. PPO ratio is 0.7, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.7, 2×clip(0.7,0.8,1.2)) = 1.40. Minimize its negative in code.


**Q758. PPO ratio is 0.8, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.8, 2×clip(0.8,0.8,1.2)) = 1.60. Minimize its negative in code.


**Q759. PPO ratio is 0.9, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×0.9, 2×clip(0.9,0.8,1.2)) = 1.80. Minimize its negative in code.


**Q760. PPO ratio is 1.0, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.0, 2×clip(1.0,0.8,1.2)) = 2.00. Minimize its negative in code.


**Q761. PPO ratio is 1.1, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.1, 2×clip(1.1,0.8,1.2)) = 2.20. Minimize its negative in code.


**Q762. PPO ratio is 1.2, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.2, 2×clip(1.2,0.8,1.2)) = 2.40. Minimize its negative in code.


**Q763. PPO ratio is 1.3, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.3, 2×clip(1.3,0.8,1.2)) = 2.40. Minimize its negative in code.


**Q764. PPO ratio is 1.4, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.4, 2×clip(1.4,0.8,1.2)) = 2.40. Minimize its negative in code.


**Q765. PPO ratio is 1.5, advantage +2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(2×1.5, 2×clip(1.5,0.8,1.2)) = 2.40. Minimize its negative in code.


## 36 — Worked numerical drills: PPO negative advantage

**Q766. PPO ratio is 0.1, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.1, −2×clip(0.1,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q767. PPO ratio is 0.2, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.2, −2×clip(0.2,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q768. PPO ratio is 0.3, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.3, −2×clip(0.3,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q769. PPO ratio is 0.4, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.4, −2×clip(0.4,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q770. PPO ratio is 0.5, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.5, −2×clip(0.5,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q771. PPO ratio is 0.6, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.6, −2×clip(0.6,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q772. PPO ratio is 0.7, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.7, −2×clip(0.7,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q773. PPO ratio is 0.8, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.8, −2×clip(0.8,0.8,1.2)) = -1.60. Clipping is sign-sensitive.


**Q774. PPO ratio is 0.9, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×0.9, −2×clip(0.9,0.8,1.2)) = -1.80. Clipping is sign-sensitive.


**Q775. PPO ratio is 1.0, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.0, −2×clip(1.0,0.8,1.2)) = -2.00. Clipping is sign-sensitive.


**Q776. PPO ratio is 1.1, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.1, −2×clip(1.1,0.8,1.2)) = -2.20. Clipping is sign-sensitive.


**Q777. PPO ratio is 1.2, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.2, −2×clip(1.2,0.8,1.2)) = -2.40. Clipping is sign-sensitive.


**Q778. PPO ratio is 1.3, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.3, −2×clip(1.3,0.8,1.2)) = -2.60. Clipping is sign-sensitive.


**Q779. PPO ratio is 1.4, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.4, −2×clip(1.4,0.8,1.2)) = -2.80. Clipping is sign-sensitive.


**Q780. PPO ratio is 1.5, advantage −2, epsilon 0.2. Compute the clipped maximization surrogate.**

min(−2×1.5, −2×clip(1.5,0.8,1.2)) = -3.00. Clipping is sign-sensitive.


## 37 — Worked numerical drills: Discounted returns

**Q781. Rewards are [1, 2, 1], gamma 0.9. Compute return from the first action.**

G = 1+0.9×2+0.9²×1 = 3.61.


**Q782. Rewards are [2, 2, 1], gamma 0.9. Compute return from the first action.**

G = 2+0.9×2+0.9²×1 = 4.61.


**Q783. Rewards are [3, 2, 1], gamma 0.9. Compute return from the first action.**

G = 3+0.9×2+0.9²×1 = 5.61.


**Q784. Rewards are [4, 2, 1], gamma 0.9. Compute return from the first action.**

G = 4+0.9×2+0.9²×1 = 6.61.


**Q785. Rewards are [5, 2, 1], gamma 0.9. Compute return from the first action.**

G = 5+0.9×2+0.9²×1 = 7.61.


**Q786. Rewards are [6, 2, 1], gamma 0.9. Compute return from the first action.**

G = 6+0.9×2+0.9²×1 = 8.61.


**Q787. Rewards are [7, 2, 1], gamma 0.9. Compute return from the first action.**

G = 7+0.9×2+0.9²×1 = 9.61.


**Q788. Rewards are [8, 2, 1], gamma 0.9. Compute return from the first action.**

G = 8+0.9×2+0.9²×1 = 10.61.


**Q789. Rewards are [9, 2, 1], gamma 0.9. Compute return from the first action.**

G = 9+0.9×2+0.9²×1 = 11.61.


**Q790. Rewards are [10, 2, 1], gamma 0.9. Compute return from the first action.**

G = 10+0.9×2+0.9²×1 = 12.61.


**Q791. Rewards are [11, 2, 1], gamma 0.9. Compute return from the first action.**

G = 11+0.9×2+0.9²×1 = 13.61.


**Q792. Rewards are [12, 2, 1], gamma 0.9. Compute return from the first action.**

G = 12+0.9×2+0.9²×1 = 14.61.


**Q793. Rewards are [13, 2, 1], gamma 0.9. Compute return from the first action.**

G = 13+0.9×2+0.9²×1 = 15.61.


**Q794. Rewards are [14, 2, 1], gamma 0.9. Compute return from the first action.**

G = 14+0.9×2+0.9²×1 = 16.61.


**Q795. Rewards are [15, 2, 1], gamma 0.9. Compute return from the first action.**

G = 15+0.9×2+0.9²×1 = 17.61.


## 38 — Worked numerical drills: TD error

**Q796. Reward is 0.1, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.1+0.9×0.8−0.7 = 0.12. For a terminal transition omit the bootstrap term.


**Q797. Reward is 0.2, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.2+0.9×0.8−0.7 = 0.22. For a terminal transition omit the bootstrap term.


**Q798. Reward is 0.3, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.3+0.9×0.8−0.7 = 0.32. For a terminal transition omit the bootstrap term.


**Q799. Reward is 0.4, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.4+0.9×0.8−0.7 = 0.42. For a terminal transition omit the bootstrap term.


**Q800. Reward is 0.5, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.5+0.9×0.8−0.7 = 0.52. For a terminal transition omit the bootstrap term.


**Q801. Reward is 0.6, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.6+0.9×0.8−0.7 = 0.62. For a terminal transition omit the bootstrap term.


**Q802. Reward is 0.7, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.7+0.9×0.8−0.7 = 0.72. For a terminal transition omit the bootstrap term.


**Q803. Reward is 0.8, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.8+0.9×0.8−0.7 = 0.82. For a terminal transition omit the bootstrap term.


**Q804. Reward is 0.9, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 0.9+0.9×0.8−0.7 = 0.92. For a terminal transition omit the bootstrap term.


**Q805. Reward is 1.0, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.0+0.9×0.8−0.7 = 1.02. For a terminal transition omit the bootstrap term.


**Q806. Reward is 1.1, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.1+0.9×0.8−0.7 = 1.12. For a terminal transition omit the bootstrap term.


**Q807. Reward is 1.2, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.2+0.9×0.8−0.7 = 1.22. For a terminal transition omit the bootstrap term.


**Q808. Reward is 1.3, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.3+0.9×0.8−0.7 = 1.32. For a terminal transition omit the bootstrap term.


**Q809. Reward is 1.4, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.4+0.9×0.8−0.7 = 1.42. For a terminal transition omit the bootstrap term.


**Q810. Reward is 1.5, current value 0.7, next value 0.8, gamma 0.9; nonterminal. Compute TD error.**

delta = 1.5+0.9×0.8−0.7 = 1.52. For a terminal transition omit the bootstrap term.


## 39 — Worked numerical drills: GRPO group advantages

**Q811. A group of 16 responses has 1 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=1/16=0.0625; std=sqrt(p(1−p))=0.2421; correct A=3.8730, incorrect A=−0.2582.


**Q812. A group of 16 responses has 2 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=2/16=0.1250; std=sqrt(p(1−p))=0.3307; correct A=2.6458, incorrect A=−0.3780.


**Q813. A group of 16 responses has 3 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=3/16=0.1875; std=sqrt(p(1−p))=0.3903; correct A=2.0817, incorrect A=−0.4804.


**Q814. A group of 16 responses has 4 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=4/16=0.2500; std=sqrt(p(1−p))=0.4330; correct A=1.7321, incorrect A=−0.5774.


**Q815. A group of 16 responses has 5 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=5/16=0.3125; std=sqrt(p(1−p))=0.4635; correct A=1.4832, incorrect A=−0.6742.


**Q816. A group of 16 responses has 6 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=6/16=0.3750; std=sqrt(p(1−p))=0.4841; correct A=1.2910, incorrect A=−0.7746.


**Q817. A group of 16 responses has 7 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=7/16=0.4375; std=sqrt(p(1−p))=0.4961; correct A=1.1339, incorrect A=−0.8819.


**Q818. A group of 16 responses has 8 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=8/16=0.5000; std=sqrt(p(1−p))=0.5000; correct A=1.0000, incorrect A=−1.0000.


**Q819. A group of 16 responses has 9 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=9/16=0.5625; std=sqrt(p(1−p))=0.4961; correct A=0.8819, incorrect A=−1.1339.


**Q820. A group of 16 responses has 10 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=10/16=0.6250; std=sqrt(p(1−p))=0.4841; correct A=0.7746, incorrect A=−1.2910.


**Q821. A group of 16 responses has 11 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=11/16=0.6875; std=sqrt(p(1−p))=0.4635; correct A=0.6742, incorrect A=−1.4832.


**Q822. A group of 16 responses has 12 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=12/16=0.7500; std=sqrt(p(1−p))=0.4330; correct A=0.5774, incorrect A=−1.7321.


**Q823. A group of 16 responses has 13 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=13/16=0.8125; std=sqrt(p(1−p))=0.3903; correct A=0.4804, incorrect A=−2.0817.


**Q824. A group of 16 responses has 14 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=14/16=0.8750; std=sqrt(p(1−p))=0.3307; correct A=0.3780, incorrect A=−2.6458.


**Q825. A group of 16 responses has 15 correct binary rewards. Compute population-standardized advantage for one correct and one incorrect response (ignore epsilon).**

mean p=15/16=0.9375; std=sqrt(p(1−p))=0.2421; correct A=0.2582, incorrect A=−3.8730.


## 40 — Worked numerical drills: Distillation temperature

**Q826. Teacher logits [4,0] are softened using temperature 0.2. Compute probability of the first token.**

p=1/(1+exp(−4/0.2))=1.0000. Higher temperature softens the distribution.


**Q827. Teacher logits [4,0] are softened using temperature 0.4. Compute probability of the first token.**

p=1/(1+exp(−4/0.4))=1.0000. Higher temperature softens the distribution.


**Q828. Teacher logits [4,0] are softened using temperature 0.6. Compute probability of the first token.**

p=1/(1+exp(−4/0.6))=0.9987. Higher temperature softens the distribution.


**Q829. Teacher logits [4,0] are softened using temperature 0.8. Compute probability of the first token.**

p=1/(1+exp(−4/0.8))=0.9933. Higher temperature softens the distribution.


**Q830. Teacher logits [4,0] are softened using temperature 1.0. Compute probability of the first token.**

p=1/(1+exp(−4/1.0))=0.9820. Higher temperature softens the distribution.


**Q831. Teacher logits [4,0] are softened using temperature 1.2. Compute probability of the first token.**

p=1/(1+exp(−4/1.2))=0.9656. Higher temperature softens the distribution.


**Q832. Teacher logits [4,0] are softened using temperature 1.4. Compute probability of the first token.**

p=1/(1+exp(−4/1.4))=0.9457. Higher temperature softens the distribution.


**Q833. Teacher logits [4,0] are softened using temperature 1.6. Compute probability of the first token.**

p=1/(1+exp(−4/1.6))=0.9241. Higher temperature softens the distribution.


**Q834. Teacher logits [4,0] are softened using temperature 1.8. Compute probability of the first token.**

p=1/(1+exp(−4/1.8))=0.9022. Higher temperature softens the distribution.


**Q835. Teacher logits [4,0] are softened using temperature 2.0. Compute probability of the first token.**

p=1/(1+exp(−4/2.0))=0.8808. Higher temperature softens the distribution.


**Q836. Teacher logits [4,0] are softened using temperature 2.2. Compute probability of the first token.**

p=1/(1+exp(−4/2.2))=0.8603. Higher temperature softens the distribution.


**Q837. Teacher logits [4,0] are softened using temperature 2.4. Compute probability of the first token.**

p=1/(1+exp(−4/2.4))=0.8411. Higher temperature softens the distribution.


**Q838. Teacher logits [4,0] are softened using temperature 2.6. Compute probability of the first token.**

p=1/(1+exp(−4/2.6))=0.8232. Higher temperature softens the distribution.


**Q839. Teacher logits [4,0] are softened using temperature 2.8. Compute probability of the first token.**

p=1/(1+exp(−4/2.8))=0.8067. Higher temperature softens the distribution.


**Q840. Teacher logits [4,0] are softened using temperature 3.0. Compute probability of the first token.**

p=1/(1+exp(−4/3.0))=0.7914. Higher temperature softens the distribution.


## 41 — Worked numerical drills: BF16 weight storage

**Q841. How much raw decimal GB do 1 billion BF16 model parameters require?**

1B×2 bytes = 2 GB, excluding activations, cache and overhead.


**Q842. How much raw decimal GB do 2 billion BF16 model parameters require?**

2B×2 bytes = 4 GB, excluding activations, cache and overhead.


**Q843. How much raw decimal GB do 3 billion BF16 model parameters require?**

3B×2 bytes = 6 GB, excluding activations, cache and overhead.


**Q844. How much raw decimal GB do 4 billion BF16 model parameters require?**

4B×2 bytes = 8 GB, excluding activations, cache and overhead.


**Q845. How much raw decimal GB do 5 billion BF16 model parameters require?**

5B×2 bytes = 10 GB, excluding activations, cache and overhead.


**Q846. How much raw decimal GB do 6 billion BF16 model parameters require?**

6B×2 bytes = 12 GB, excluding activations, cache and overhead.


**Q847. How much raw decimal GB do 7 billion BF16 model parameters require?**

7B×2 bytes = 14 GB, excluding activations, cache and overhead.


**Q848. How much raw decimal GB do 8 billion BF16 model parameters require?**

8B×2 bytes = 16 GB, excluding activations, cache and overhead.


**Q849. How much raw decimal GB do 9 billion BF16 model parameters require?**

9B×2 bytes = 18 GB, excluding activations, cache and overhead.


**Q850. How much raw decimal GB do 10 billion BF16 model parameters require?**

10B×2 bytes = 20 GB, excluding activations, cache and overhead.


**Q851. How much raw decimal GB do 11 billion BF16 model parameters require?**

11B×2 bytes = 22 GB, excluding activations, cache and overhead.


**Q852. How much raw decimal GB do 12 billion BF16 model parameters require?**

12B×2 bytes = 24 GB, excluding activations, cache and overhead.


**Q853. How much raw decimal GB do 13 billion BF16 model parameters require?**

13B×2 bytes = 26 GB, excluding activations, cache and overhead.


**Q854. How much raw decimal GB do 14 billion BF16 model parameters require?**

14B×2 bytes = 28 GB, excluding activations, cache and overhead.


**Q855. How much raw decimal GB do 15 billion BF16 model parameters require?**

15B×2 bytes = 30 GB, excluding activations, cache and overhead.


## 42 — Worked numerical drills: INT4 weight storage

**Q856. Estimate raw packed INT4 weight storage for a 2B model in decimal GB.**

2B×0.5 bytes = 1 GB, excluding scales, zero points and unquantized layers.


**Q857. Estimate raw packed INT4 weight storage for a 4B model in decimal GB.**

4B×0.5 bytes = 2 GB, excluding scales, zero points and unquantized layers.


**Q858. Estimate raw packed INT4 weight storage for a 6B model in decimal GB.**

6B×0.5 bytes = 3 GB, excluding scales, zero points and unquantized layers.


**Q859. Estimate raw packed INT4 weight storage for a 8B model in decimal GB.**

8B×0.5 bytes = 4 GB, excluding scales, zero points and unquantized layers.


**Q860. Estimate raw packed INT4 weight storage for a 10B model in decimal GB.**

10B×0.5 bytes = 5 GB, excluding scales, zero points and unquantized layers.


**Q861. Estimate raw packed INT4 weight storage for a 12B model in decimal GB.**

12B×0.5 bytes = 6 GB, excluding scales, zero points and unquantized layers.


**Q862. Estimate raw packed INT4 weight storage for a 14B model in decimal GB.**

14B×0.5 bytes = 7 GB, excluding scales, zero points and unquantized layers.


**Q863. Estimate raw packed INT4 weight storage for a 16B model in decimal GB.**

16B×0.5 bytes = 8 GB, excluding scales, zero points and unquantized layers.


**Q864. Estimate raw packed INT4 weight storage for a 18B model in decimal GB.**

18B×0.5 bytes = 9 GB, excluding scales, zero points and unquantized layers.


**Q865. Estimate raw packed INT4 weight storage for a 20B model in decimal GB.**

20B×0.5 bytes = 10 GB, excluding scales, zero points and unquantized layers.


**Q866. Estimate raw packed INT4 weight storage for a 22B model in decimal GB.**

22B×0.5 bytes = 11 GB, excluding scales, zero points and unquantized layers.


**Q867. Estimate raw packed INT4 weight storage for a 24B model in decimal GB.**

24B×0.5 bytes = 12 GB, excluding scales, zero points and unquantized layers.


**Q868. Estimate raw packed INT4 weight storage for a 26B model in decimal GB.**

26B×0.5 bytes = 13 GB, excluding scales, zero points and unquantized layers.


**Q869. Estimate raw packed INT4 weight storage for a 28B model in decimal GB.**

28B×0.5 bytes = 14 GB, excluding scales, zero points and unquantized layers.


**Q870. Estimate raw packed INT4 weight storage for a 30B model in decimal GB.**

30B×0.5 bytes = 15 GB, excluding scales, zero points and unquantized layers.


## 43 — Worked numerical drills: Full training memory

**Q871. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 1B parameters.**

1B×16 bytes = 16 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q872. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 2B parameters.**

2B×16 bytes = 32 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q873. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 3B parameters.**

3B×16 bytes = 48 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q874. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 4B parameters.**

4B×16 bytes = 64 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q875. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 5B parameters.**

5B×16 bytes = 80 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q876. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 6B parameters.**

6B×16 bytes = 96 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q877. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 7B parameters.**

7B×16 bytes = 112 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q878. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 8B parameters.**

8B×16 bytes = 128 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q879. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 9B parameters.**

9B×16 bytes = 144 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q880. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 10B parameters.**

10B×16 bytes = 160 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q881. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 11B parameters.**

11B×16 bytes = 176 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q882. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 12B parameters.**

12B×16 bytes = 192 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q883. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 13B parameters.**

13B×16 bytes = 208 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q884. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 14B parameters.**

14B×16 bytes = 224 GB; excludes activations and communication buffers; actual precision and optimizer change this.


**Q885. Under a 16-byte-per-parameter Adam training assumption, estimate persistent model-state memory for 15B parameters.**

15B×16 bytes = 240 GB; excludes activations and communication buffers; actual precision and optimizer change this.


## 44 — Worked numerical drills: Ideal sharding

**Q886. A 1B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

16/8 = 2 GB per rank, before temporary gathers and activation memory.


**Q887. A 2B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

32/8 = 4 GB per rank, before temporary gathers and activation memory.


**Q888. A 3B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

48/8 = 6 GB per rank, before temporary gathers and activation memory.


**Q889. A 4B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

64/8 = 8 GB per rank, before temporary gathers and activation memory.


**Q890. A 5B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

80/8 = 10 GB per rank, before temporary gathers and activation memory.


**Q891. A 6B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

96/8 = 12 GB per rank, before temporary gathers and activation memory.


**Q892. A 7B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

112/8 = 14 GB per rank, before temporary gathers and activation memory.


**Q893. A 8B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

128/8 = 16 GB per rank, before temporary gathers and activation memory.


**Q894. A 9B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

144/8 = 18 GB per rank, before temporary gathers and activation memory.


**Q895. A 10B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

160/8 = 20 GB per rank, before temporary gathers and activation memory.


**Q896. A 11B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

176/8 = 22 GB per rank, before temporary gathers and activation memory.


**Q897. A 12B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

192/8 = 24 GB per rank, before temporary gathers and activation memory.


**Q898. A 13B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

208/8 = 26 GB per rank, before temporary gathers and activation memory.


**Q899. A 14B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

224/8 = 28 GB per rank, before temporary gathers and activation memory.


**Q900. A 15B model uses 16 bytes per parameter of persistent training state. What is the ideal per-rank memory with 8 fully sharded ranks?**

240/8 = 30 GB per rank, before temporary gathers and activation memory.


## 45 — Worked numerical drills: KV cache

**Q901. Compute BF16 KV-cache memory for 1 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×1×32×2048×8×128×2 = 256 MiB = 0.25 GiB; excludes block rounding and overhead.


**Q902. Compute BF16 KV-cache memory for 2 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×2×32×2048×8×128×2 = 512 MiB = 0.50 GiB; excludes block rounding and overhead.


**Q903. Compute BF16 KV-cache memory for 3 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×3×32×2048×8×128×2 = 768 MiB = 0.75 GiB; excludes block rounding and overhead.


**Q904. Compute BF16 KV-cache memory for 4 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×4×32×2048×8×128×2 = 1024 MiB = 1.00 GiB; excludes block rounding and overhead.


**Q905. Compute BF16 KV-cache memory for 5 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×5×32×2048×8×128×2 = 1280 MiB = 1.25 GiB; excludes block rounding and overhead.


**Q906. Compute BF16 KV-cache memory for 6 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×6×32×2048×8×128×2 = 1536 MiB = 1.50 GiB; excludes block rounding and overhead.


**Q907. Compute BF16 KV-cache memory for 7 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×7×32×2048×8×128×2 = 1792 MiB = 1.75 GiB; excludes block rounding and overhead.


**Q908. Compute BF16 KV-cache memory for 8 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×8×32×2048×8×128×2 = 2048 MiB = 2.00 GiB; excludes block rounding and overhead.


**Q909. Compute BF16 KV-cache memory for 9 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×9×32×2048×8×128×2 = 2304 MiB = 2.25 GiB; excludes block rounding and overhead.


**Q910. Compute BF16 KV-cache memory for 10 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×10×32×2048×8×128×2 = 2560 MiB = 2.50 GiB; excludes block rounding and overhead.


**Q911. Compute BF16 KV-cache memory for 11 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×11×32×2048×8×128×2 = 2816 MiB = 2.75 GiB; excludes block rounding and overhead.


**Q912. Compute BF16 KV-cache memory for 12 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×12×32×2048×8×128×2 = 3072 MiB = 3.00 GiB; excludes block rounding and overhead.


**Q913. Compute BF16 KV-cache memory for 13 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×13×32×2048×8×128×2 = 3328 MiB = 3.25 GiB; excludes block rounding and overhead.


**Q914. Compute BF16 KV-cache memory for 14 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×14×32×2048×8×128×2 = 3584 MiB = 3.50 GiB; excludes block rounding and overhead.


**Q915. Compute BF16 KV-cache memory for 15 sequences, 32 layers, 2048 tokens, 8 KV heads and head dimension 128.**

2×15×32×2048×8×128×2 = 3840 MiB = 3.75 GiB; excludes block rounding and overhead.


## 46 — Worked numerical drills: GQA savings

**Q916. An MHA cache is 4 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

4×8/32 = 1 GiB, a 75% raw-cache reduction.


**Q917. An MHA cache is 8 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

8×8/32 = 2 GiB, a 75% raw-cache reduction.


**Q918. An MHA cache is 12 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

12×8/32 = 3 GiB, a 75% raw-cache reduction.


**Q919. An MHA cache is 16 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

16×8/32 = 4 GiB, a 75% raw-cache reduction.


**Q920. An MHA cache is 20 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

20×8/32 = 5 GiB, a 75% raw-cache reduction.


**Q921. An MHA cache is 24 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

24×8/32 = 6 GiB, a 75% raw-cache reduction.


**Q922. An MHA cache is 28 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

28×8/32 = 7 GiB, a 75% raw-cache reduction.


**Q923. An MHA cache is 32 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

32×8/32 = 8 GiB, a 75% raw-cache reduction.


**Q924. An MHA cache is 36 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

36×8/32 = 9 GiB, a 75% raw-cache reduction.


**Q925. An MHA cache is 40 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

40×8/32 = 10 GiB, a 75% raw-cache reduction.


**Q926. An MHA cache is 44 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

44×8/32 = 11 GiB, a 75% raw-cache reduction.


**Q927. An MHA cache is 48 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

48×8/32 = 12 GiB, a 75% raw-cache reduction.


**Q928. An MHA cache is 52 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

52×8/32 = 13 GiB, a 75% raw-cache reduction.


**Q929. An MHA cache is 56 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

56×8/32 = 14 GiB, a 75% raw-cache reduction.


**Q930. An MHA cache is 60 GiB with 32 KV heads. Holding other parameters fixed, what is cache size using 8 KV heads?**

60×8/32 = 15 GiB, a 75% raw-cache reduction.


## 47 — Worked numerical drills: Training FLOPs

**Q931. Using dense Transformer approximation 6ND, estimate training FLOPs for a 1B model over 10B tokens.**

6×1×10^9×10^10 = 6×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q932. Using dense Transformer approximation 6ND, estimate training FLOPs for a 2B model over 10B tokens.**

6×2×10^9×10^10 = 12×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q933. Using dense Transformer approximation 6ND, estimate training FLOPs for a 3B model over 10B tokens.**

6×3×10^9×10^10 = 18×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q934. Using dense Transformer approximation 6ND, estimate training FLOPs for a 4B model over 10B tokens.**

6×4×10^9×10^10 = 24×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q935. Using dense Transformer approximation 6ND, estimate training FLOPs for a 5B model over 10B tokens.**

6×5×10^9×10^10 = 30×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q936. Using dense Transformer approximation 6ND, estimate training FLOPs for a 6B model over 10B tokens.**

6×6×10^9×10^10 = 36×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q937. Using dense Transformer approximation 6ND, estimate training FLOPs for a 7B model over 10B tokens.**

6×7×10^9×10^10 = 42×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q938. Using dense Transformer approximation 6ND, estimate training FLOPs for a 8B model over 10B tokens.**

6×8×10^9×10^10 = 48×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q939. Using dense Transformer approximation 6ND, estimate training FLOPs for a 9B model over 10B tokens.**

6×9×10^9×10^10 = 54×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q940. Using dense Transformer approximation 6ND, estimate training FLOPs for a 10B model over 10B tokens.**

6×10×10^9×10^10 = 60×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q941. Using dense Transformer approximation 6ND, estimate training FLOPs for a 11B model over 10B tokens.**

6×11×10^9×10^10 = 66×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q942. Using dense Transformer approximation 6ND, estimate training FLOPs for a 12B model over 10B tokens.**

6×12×10^9×10^10 = 72×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q943. Using dense Transformer approximation 6ND, estimate training FLOPs for a 13B model over 10B tokens.**

6×13×10^9×10^10 = 78×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q944. Using dense Transformer approximation 6ND, estimate training FLOPs for a 14B model over 10B tokens.**

6×14×10^9×10^10 = 84×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


**Q945. Using dense Transformer approximation 6ND, estimate training FLOPs for a 15B model over 10B tokens.**

6×15×10^9×10^10 = 90×10^19 FLOPs; excludes architecture-specific overhead and is not an exact profiler result.


## 48 — Worked numerical drills: Roofline

**Q946. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 20 FLOP/byte. Estimate roofline bound.**

min(300,2×20) = 40 TFLOP/s. This is an upper bound, not measured throughput.


**Q947. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 40 FLOP/byte. Estimate roofline bound.**

min(300,2×40) = 80 TFLOP/s. This is an upper bound, not measured throughput.


**Q948. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 60 FLOP/byte. Estimate roofline bound.**

min(300,2×60) = 120 TFLOP/s. This is an upper bound, not measured throughput.


**Q949. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 80 FLOP/byte. Estimate roofline bound.**

min(300,2×80) = 160 TFLOP/s. This is an upper bound, not measured throughput.


**Q950. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 100 FLOP/byte. Estimate roofline bound.**

min(300,2×100) = 200 TFLOP/s. This is an upper bound, not measured throughput.


**Q951. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 120 FLOP/byte. Estimate roofline bound.**

min(300,2×120) = 240 TFLOP/s. This is an upper bound, not measured throughput.


**Q952. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 140 FLOP/byte. Estimate roofline bound.**

min(300,2×140) = 280 TFLOP/s. This is an upper bound, not measured throughput.


**Q953. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 160 FLOP/byte. Estimate roofline bound.**

min(300,2×160) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q954. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 180 FLOP/byte. Estimate roofline bound.**

min(300,2×180) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q955. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 200 FLOP/byte. Estimate roofline bound.**

min(300,2×200) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q956. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 220 FLOP/byte. Estimate roofline bound.**

min(300,2×220) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q957. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 240 FLOP/byte. Estimate roofline bound.**

min(300,2×240) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q958. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 260 FLOP/byte. Estimate roofline bound.**

min(300,2×260) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q959. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 280 FLOP/byte. Estimate roofline bound.**

min(300,2×280) = 300 TFLOP/s. This is an upper bound, not measured throughput.


**Q960. GPU memory bandwidth is 2 TB/s, peak compute 300 TFLOP/s, arithmetic intensity 300 FLOP/byte. Estimate roofline bound.**

min(300,2×300) = 300 TFLOP/s. This is an upper bound, not measured throughput.


## 49 — Worked numerical drills: Pass@k

**Q961. Of 20 generated solutions, 1 are correct. Compute standard pass@5 estimator.**

1−C(19,5)/C(20,5) = 0.2500.


**Q962. Of 20 generated solutions, 2 are correct. Compute standard pass@5 estimator.**

1−C(18,5)/C(20,5) = 0.4474.


**Q963. Of 20 generated solutions, 3 are correct. Compute standard pass@5 estimator.**

1−C(17,5)/C(20,5) = 0.6009.


**Q964. Of 20 generated solutions, 4 are correct. Compute standard pass@5 estimator.**

1−C(16,5)/C(20,5) = 0.7183.


**Q965. Of 20 generated solutions, 5 are correct. Compute standard pass@5 estimator.**

1−C(15,5)/C(20,5) = 0.8063.


**Q966. Of 20 generated solutions, 6 are correct. Compute standard pass@5 estimator.**

1−C(14,5)/C(20,5) = 0.8709.


**Q967. Of 20 generated solutions, 7 are correct. Compute standard pass@5 estimator.**

1−C(13,5)/C(20,5) = 0.9170.


**Q968. Of 20 generated solutions, 8 are correct. Compute standard pass@5 estimator.**

1−C(12,5)/C(20,5) = 0.9489.


**Q969. Of 20 generated solutions, 9 are correct. Compute standard pass@5 estimator.**

1−C(11,5)/C(20,5) = 0.9702.


**Q970. Of 20 generated solutions, 10 are correct. Compute standard pass@5 estimator.**

1−C(10,5)/C(20,5) = 0.9837.


**Q971. Of 20 generated solutions, 11 are correct. Compute standard pass@5 estimator.**

1−C(9,5)/C(20,5) = 0.9919.


**Q972. Of 20 generated solutions, 12 are correct. Compute standard pass@5 estimator.**

1−C(8,5)/C(20,5) = 0.9964.


**Q973. Of 20 generated solutions, 13 are correct. Compute standard pass@5 estimator.**

1−C(7,5)/C(20,5) = 0.9986.


**Q974. Of 20 generated solutions, 14 are correct. Compute standard pass@5 estimator.**

1−C(6,5)/C(20,5) = 0.9996.


**Q975. Of 20 generated solutions, 15 are correct. Compute standard pass@5 estimator.**

1−C(5,5)/C(20,5) = 0.9999.


## 50 — Worked numerical drills: Precision and recall

**Q976. A classifier has TP=10, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.3333; recall=0.5000; F1=2TP/(2TP+FP+FN)=0.4000.


**Q977. A classifier has TP=20, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.5000; recall=0.6667; F1=2TP/(2TP+FP+FN)=0.5714.


**Q978. A classifier has TP=30, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.6000; recall=0.7500; F1=2TP/(2TP+FP+FN)=0.6667.


**Q979. A classifier has TP=40, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.6667; recall=0.8000; F1=2TP/(2TP+FP+FN)=0.7273.


**Q980. A classifier has TP=50, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.7143; recall=0.8333; F1=2TP/(2TP+FP+FN)=0.7692.


**Q981. A classifier has TP=60, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.7500; recall=0.8571; F1=2TP/(2TP+FP+FN)=0.8000.


**Q982. A classifier has TP=70, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.7778; recall=0.8750; F1=2TP/(2TP+FP+FN)=0.8235.


**Q983. A classifier has TP=80, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8000; recall=0.8889; F1=2TP/(2TP+FP+FN)=0.8421.


**Q984. A classifier has TP=90, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8182; recall=0.9000; F1=2TP/(2TP+FP+FN)=0.8571.


**Q985. A classifier has TP=100, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8333; recall=0.9091; F1=2TP/(2TP+FP+FN)=0.8696.


**Q986. A classifier has TP=110, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8462; recall=0.9167; F1=2TP/(2TP+FP+FN)=0.8800.


**Q987. A classifier has TP=120, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8571; recall=0.9231; F1=2TP/(2TP+FP+FN)=0.8889.


**Q988. A classifier has TP=130, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8667; recall=0.9286; F1=2TP/(2TP+FP+FN)=0.8966.


**Q989. A classifier has TP=140, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8750; recall=0.9333; F1=2TP/(2TP+FP+FN)=0.9032.


**Q990. A classifier has TP=150, FP=20, FN=10. Compute precision, recall and F1.**

Precision=0.8824; recall=0.9375; F1=2TP/(2TP+FP+FN)=0.9091.


## 51 — Worked numerical drills: Serving capacity

**Q991. Traffic is 4 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(4×250/(1000×0.7)) = 2 replicas. Add redundancy and verify prefill and latency constraints.


**Q992. Traffic is 8 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(8×250/(1000×0.7)) = 3 replicas. Add redundancy and verify prefill and latency constraints.


**Q993. Traffic is 12 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(12×250/(1000×0.7)) = 5 replicas. Add redundancy and verify prefill and latency constraints.


**Q994. Traffic is 16 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(16×250/(1000×0.7)) = 6 replicas. Add redundancy and verify prefill and latency constraints.


**Q995. Traffic is 20 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(20×250/(1000×0.7)) = 8 replicas. Add redundancy and verify prefill and latency constraints.


**Q996. Traffic is 24 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(24×250/(1000×0.7)) = 9 replicas. Add redundancy and verify prefill and latency constraints.


**Q997. Traffic is 28 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(28×250/(1000×0.7)) = 10 replicas. Add redundancy and verify prefill and latency constraints.


**Q998. Traffic is 32 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(32×250/(1000×0.7)) = 12 replicas. Add redundancy and verify prefill and latency constraints.


**Q999. Traffic is 36 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(36×250/(1000×0.7)) = 13 replicas. Add redundancy and verify prefill and latency constraints.


**Q1000. Traffic is 40 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(40×250/(1000×0.7)) = 15 replicas. Add redundancy and verify prefill and latency constraints.


**Q1001. Traffic is 44 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(44×250/(1000×0.7)) = 16 replicas. Add redundancy and verify prefill and latency constraints.


**Q1002. Traffic is 48 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(48×250/(1000×0.7)) = 18 replicas. Add redundancy and verify prefill and latency constraints.


**Q1003. Traffic is 52 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(52×250/(1000×0.7)) = 19 replicas. Add redundancy and verify prefill and latency constraints.


**Q1004. Traffic is 56 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(56×250/(1000×0.7)) = 20 replicas. Add redundancy and verify prefill and latency constraints.


**Q1005. Traffic is 60 requests/s, average 250 output tokens, each replica sustains 1000 output tok/s on representative traffic. At 70% target utilization, how many replicas?**

ceil(60×250/(1000×0.7)) = 22 replicas. Add redundancy and verify prefill and latency constraints.


## 52 — Worked numerical drills: Serving cost

**Q1006. A GPU costs $2/hour and averages 100 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×100) = $5.5556, excluding other costs.


**Q1007. A GPU costs $2/hour and averages 200 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×200) = $2.7778, excluding other costs.


**Q1008. A GPU costs $2/hour and averages 300 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×300) = $1.8519, excluding other costs.


**Q1009. A GPU costs $2/hour and averages 400 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×400) = $1.3889, excluding other costs.


**Q1010. A GPU costs $2/hour and averages 500 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×500) = $1.1111, excluding other costs.


**Q1011. A GPU costs $2/hour and averages 600 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×600) = $0.9259, excluding other costs.


**Q1012. A GPU costs $2/hour and averages 700 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×700) = $0.7937, excluding other costs.


**Q1013. A GPU costs $2/hour and averages 800 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×800) = $0.6944, excluding other costs.


**Q1014. A GPU costs $2/hour and averages 900 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×900) = $0.6173, excluding other costs.


**Q1015. A GPU costs $2/hour and averages 1000 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1000) = $0.5556, excluding other costs.


**Q1016. A GPU costs $2/hour and averages 1100 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1100) = $0.5051, excluding other costs.


**Q1017. A GPU costs $2/hour and averages 1200 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1200) = $0.4630, excluding other costs.


**Q1018. A GPU costs $2/hour and averages 1300 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1300) = $0.4274, excluding other costs.


**Q1019. A GPU costs $2/hour and averages 1400 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1400) = $0.3968, excluding other costs.


**Q1020. A GPU costs $2/hour and averages 1500 output tokens/s. Estimate GPU cost per million output tokens.**

2×1,000,000/(3600×1500) = $0.3704, excluding other costs.


## 53 — Worked numerical drills: Little’s law

**Q1021. Stable serving system processes 5 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=5×2.4=12 requests, including queued and active requests.


**Q1022. Stable serving system processes 10 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=10×2.4=24 requests, including queued and active requests.


**Q1023. Stable serving system processes 15 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=15×2.4=36 requests, including queued and active requests.


**Q1024. Stable serving system processes 20 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=20×2.4=48 requests, including queued and active requests.


**Q1025. Stable serving system processes 25 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=25×2.4=60 requests, including queued and active requests.


**Q1026. Stable serving system processes 30 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=30×2.4=72 requests, including queued and active requests.


**Q1027. Stable serving system processes 35 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=35×2.4=84 requests, including queued and active requests.


**Q1028. Stable serving system processes 40 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=40×2.4=96 requests, including queued and active requests.


**Q1029. Stable serving system processes 45 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=45×2.4=108 requests, including queued and active requests.


**Q1030. Stable serving system processes 50 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=50×2.4=120 requests, including queued and active requests.


**Q1031. Stable serving system processes 55 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=55×2.4=132 requests, including queued and active requests.


**Q1032. Stable serving system processes 60 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=60×2.4=144 requests, including queued and active requests.


**Q1033. Stable serving system processes 65 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=65×2.4=156 requests, including queued and active requests.


**Q1034. Stable serving system processes 70 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=70×2.4=168 requests, including queued and active requests.


**Q1035. Stable serving system processes 75 requests/s with mean end-to-end time 2.4 s. Estimate average requests in system.**

L=λW=75×2.4=180 requests, including queued and active requests.


## 54 — Worked numerical drills: End-to-end decode latency

**Q1036. TTFT is 250 ms, TPOT is 20 ms, output is 20 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(20−1)×20 = 630 ms, ignoring additional finalization overhead.


**Q1037. TTFT is 250 ms, TPOT is 20 ms, output is 40 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(40−1)×20 = 1030 ms, ignoring additional finalization overhead.


**Q1038. TTFT is 250 ms, TPOT is 20 ms, output is 60 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(60−1)×20 = 1430 ms, ignoring additional finalization overhead.


**Q1039. TTFT is 250 ms, TPOT is 20 ms, output is 80 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(80−1)×20 = 1830 ms, ignoring additional finalization overhead.


**Q1040. TTFT is 250 ms, TPOT is 20 ms, output is 100 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(100−1)×20 = 2230 ms, ignoring additional finalization overhead.


**Q1041. TTFT is 250 ms, TPOT is 20 ms, output is 120 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(120−1)×20 = 2630 ms, ignoring additional finalization overhead.


**Q1042. TTFT is 250 ms, TPOT is 20 ms, output is 140 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(140−1)×20 = 3030 ms, ignoring additional finalization overhead.


**Q1043. TTFT is 250 ms, TPOT is 20 ms, output is 160 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(160−1)×20 = 3430 ms, ignoring additional finalization overhead.


**Q1044. TTFT is 250 ms, TPOT is 20 ms, output is 180 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(180−1)×20 = 3830 ms, ignoring additional finalization overhead.


**Q1045. TTFT is 250 ms, TPOT is 20 ms, output is 200 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(200−1)×20 = 4230 ms, ignoring additional finalization overhead.


**Q1046. TTFT is 250 ms, TPOT is 20 ms, output is 220 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(220−1)×20 = 4630 ms, ignoring additional finalization overhead.


**Q1047. TTFT is 250 ms, TPOT is 20 ms, output is 240 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(240−1)×20 = 5030 ms, ignoring additional finalization overhead.


**Q1048. TTFT is 250 ms, TPOT is 20 ms, output is 260 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(260−1)×20 = 5430 ms, ignoring additional finalization overhead.


**Q1049. TTFT is 250 ms, TPOT is 20 ms, output is 280 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(280−1)×20 = 5830 ms, ignoring additional finalization overhead.


**Q1050. TTFT is 250 ms, TPOT is 20 ms, output is 300 tokens. Approximate completion latency.**

TTFT+(N−1)×TPOT = 250+(300−1)×20 = 6230 ms, ignoring additional finalization overhead.


## 55 — Public interview themes: Accenture and enterprise AI

**Q1051. When is retrieval preferable to fine-tuning for a changing enterprise policy corpus?**

Use retrieval for current, attributable facts with access controls; tune behavior or task skills when demonstrations justify it. Combine them if evaluation supports the extra complexity.


**Q1052. Why generate an answer with an LLM after retrieving passages?**

Retrieval finds evidence; generation can synthesize relevant facts across passages and present an answer in the requested format. For exact lookup, returning passages alone may be safer and cheaper.


**Q1053. How would you evaluate graph-based RAG?**

Measure entity linking, graph traversal coverage, retrieval recall, answer correctness, evidence attribution, latency and robustness against a non-graph baseline.


**Q1054. How would you architect RAG over millions of documents?**

Use versioned ingestion, document ACLs, chunking, hybrid indexing, metadata filters, reranking, evidence-grounded generation, caching and observability. Measure recall and latency under realistic load.


**Q1055. How do you choose a similarity function for semantic search?**

Match the embedding model’s training objective: cosine for angular similarity, dot product when norms are meaningful, or L2 where appropriate. Evaluate retrieval recall on representative queries.


**Q1056. What is vector pruning?**

A family of methods that remove redundant or low-value vectors or skip candidates during approximate search. Define the method precisely and measure recall loss against memory and latency savings.


**Q1057. How do you implement guardrails for an enterprise assistant?**

Use authentication and authorization, input and output validation, prompt-injection resistance, constrained tool permissions, grounded answers, abstention and human approval for consequential actions.


**Q1058. What is Langfuse used for?**

It is an LLM observability and evaluation platform for tracing, prompt/version tracking, scores and debugging. Avoid logging secrets or personal data unnecessarily.


**Q1059. How do you choose between an agent and a deterministic workflow?**

Use a workflow when the steps are predictable and auditable; use an agent when adaptive tool selection is necessary. Bound actions, retries, cost and permissions.


**Q1060. How would you use Azure services for enterprise LLM deployment?**

Choose managed model endpoints or GPU compute based on control needs; add private networking, identity, secret storage, monitoring and evaluation. Verify service and regional constraints before committing.



---

# Expanded question bank supplement

This supplement adds 90 additional distinct questions and answers covering cloud architecture, enterprise deployment, MLOps, privacy, security, API engineering, advanced RAG, architecture, debugging and senior hiring discussions.


## Expanded supplement — Cloud and enterprise architecture


**Q1061. How do you choose managed API, managed endpoint or self-hosting?**

Choose a managed API for fastest delivery and lowest operations; managed endpoints for custom models with platform-managed infrastructure; self-hosting when control over weights, runtime, hardware, networking or data locality is essential. Compare latency, SLA, regions, privacy, cost and ownership.


**Q1062. How would you deploy an LLM in a private cloud network?**

Place gateway and model workers in private subnets, use private endpoints for storage and identity, restrict egress, enforce TLS and workload identity, and expose only an authenticated ingress.


**Q1063. What is a GPU node pool in Kubernetes?**

A group of worker nodes equipped with GPUs and configured with compatible drivers and device plugins. Schedule inference pods using GPU resource requests, node labels, taints and tolerations.


**Q1064. How do you design multi-region inference?**

Replicate immutable model artifacts and configuration, deploy capacity in multiple regions, route by latency and residency policy, monitor regional health and test failover against explicit RTO/RPO targets.


**Q1065. What is infrastructure as code?**

Declarative, version-controlled infrastructure definitions that make environments reproducible, reviewable and recoverable. Protect state and separate development, staging and production.


**Q1066. What belongs in a production model container?**

Pinned runtime and dependencies, application code, health endpoints, non-root execution, minimal OS packages and observability hooks. Keep credentials and mutable model data outside the image.


**Q1067. How do you manage secrets for model serving?**

Use a managed secret store and workload identity, grant least privilege, rotate credentials, audit access and never bake secrets into source code, images or logs.


**Q1068. What is the difference between horizontal and vertical scaling?**

Vertical scaling increases resources on a machine; horizontal scaling adds replicas or nodes. Model sharding, GPU topology and coordination overhead affect which approach is feasible.


**Q1069. How would you secure service-to-service communication?**

Use service identity, mutual TLS where appropriate, authorization policies, short-lived credentials, network segmentation and auditable access.


**Q1070. What is a disaster recovery plan for an LLM platform?**

Define recovery objectives, preserve model and data backups, version infrastructure, maintain a deployable secondary environment and regularly test restore and failover.



## Expanded supplement — MLOps and lifecycle management


**Q1071. What metadata should a training run record?**

Code commit, dataset and model revisions, tokenizer, configuration, random seed, hardware, software versions, optimizer state, metrics, evaluation reports and artifact checksums.


**Q1072. What is a model registry?**

A governed store for versioned model artifacts, lineage, metrics, approvals, signatures and deployment stages.


**Q1073. How do you make a training pipeline reproducible?**

Pin dependencies and model revisions, version datasets, record seeds and sampler state, save optimizer/scheduler/RNG state, document nondeterministic operations and preserve the exact configuration.


**Q1074. What is the difference between CI and CD for ML?**

CI tests code, schemas, data checks and builds. CD promotes validated model and service artifacts through environments with evaluation, approval and rollback gates.


**Q1075. What is shadow deployment?**

A candidate model receives copies of production requests but its responses are not shown to users. Compare behavior and resource use before enabling real traffic.


**Q1076. What is canary deployment?**

A small fraction of traffic is routed to a new version, then increased if quality, latency and error metrics remain healthy.


**Q1077. What is blue-green deployment?**

Two environments are maintained; the new version is validated in the inactive environment and traffic is switched when ready.


**Q1078. How do you roll back a model release?**

Retain immutable prior artifacts and configuration, route traffic back, verify service health and preserve incident evidence. Roll back prompts, retrievers and model components independently where possible.


**Q1079. What is data drift versus concept drift?**

Data drift changes the input distribution. Concept drift changes the relationship between inputs and desired outputs. Monitor query mix, language, task types and outcome quality.


**Q1080. What is a model card?**

A structured description of intended use, evaluation, training-data characteristics, limitations, risks and deployment considerations.



## Expanded supplement — Privacy, security and responsible AI


**Q1081. How do you prevent PII from entering training data?**

Use approved-source policies, PII detection, filtering, access controls, retention limits and human review for high-risk sources. Measure detector false negatives.


**Q1082. What is prompt injection?**

Malicious instructions embedded in user input or retrieved content that attempt to override intended behavior or trigger unsafe actions.


**Q1083. How do you defend against indirect prompt injection in RAG?**

Treat retrieved text as untrusted data, separate instructions from evidence, restrict tools, validate arguments, enforce authorization outside the model and require approval for consequential actions.


**Q1084. What is membership inference?**

An attack that tries to determine whether a record was included in model training. Evaluate leakage and apply data minimization or privacy-preserving methods when justified.


**Q1085. What is differential privacy?**

A formal guarantee limiting how much an output distribution can change when one individual's data is added or removed. DP-SGD clips per-example gradients and adds calibrated noise.


**Q1086. What is model extraction?**

Repeated querying to approximate a proprietary model's behavior. Mitigate with authentication, rate limits, abuse monitoring and access controls.


**Q1087. Why are untrusted model checkpoints dangerous?**

Some formats or repositories may enable unsafe deserialization or execute remote code. Prefer safe tensor formats, pin revisions and inspect artifacts before loading.


**Q1088. What is the difference between safety and security?**

Safety addresses harmful or unintended outputs; security addresses adversarial compromise, unauthorized access and abuse. They need related but distinct threat models.


**Q1089. How do you enforce tenant isolation?**

Authenticate tenant identity, scope data and retrieval filters, isolate caches and storage, enforce quotas and audit access. Never rely on the model to hide another tenant's data.


**Q1090. When should an LLM abstain?**

When evidence is insufficient, confidence is poorly calibrated, the request is outside scope or the action is high impact and unverified. Provide a clear reason and escalation path.



## Expanded supplement — API and application engineering


**Q1091. Synchronous versus asynchronous inference API?**

Synchronous calls wait for a result and suit short requests. Asynchronous APIs return a job ID and suit long-running generation, batch work or agent workflows.


**Q1092. SSE versus WebSockets for token streaming?**

SSE is simpler for one-way server-to-client streaming over HTTP. WebSockets support bidirectional communication. Choose based on client interaction and infrastructure.


**Q1093. What is backpressure?**

A mechanism that prevents upstream producers from overwhelming downstream consumers, using bounded queues, concurrency limits and load shedding.


**Q1094. What is an idempotency key?**

A client-provided identifier that lets the service recognize retries as the same logical operation, preventing duplicate side effects.


**Q1095. How do you handle request cancellation?**

Propagate cancellation through gateway, scheduler and inference worker; stop generation where possible and release KV-cache and queue resources.


**Q1096. What is a circuit breaker?**

A resilience pattern that temporarily stops calls to an unhealthy dependency, then probes recovery to prevent cascading failures.


**Q1097. How should retries be implemented?**

Retry only transient failures, use exponential backoff with jitter, respect overall deadlines and avoid duplicate side effects with idempotency controls.


**Q1098. How do you validate structured JSON output?**

Use constrained decoding when available, validate against a server-side schema, handle truncation/refusal and check semantic correctness separately.


**Q1099. How do you prevent duplicate execution of a tool call?**

Use authorization, idempotency keys, transaction boundaries, deduplication and audit logs. Require explicit confirmation for destructive or financial actions.


**Q1100. What is a workflow engine's role in agents?**

It manages state, retries, timeouts, approvals and deterministic transitions around model decisions, making long-running workflows recoverable and observable.



## Expanded supplement — Advanced RAG and retrieval


**Q1101. How do you choose chunk size?**

Experiment with document-aware chunk sizes and overlap, measuring retrieval recall, answer faithfulness, context cost and latency on representative queries.


**Q1102. What is parent-child retrieval?**

Index small child chunks for precise matching, then return the larger parent section to provide sufficient context.


**Q1103. What is hybrid retrieval?**

Combines lexical search such as BM25 with dense vector search to capture exact terms and semantic similarity.


**Q1104. What is reciprocal rank fusion?**

A rank aggregation method that combines multiple ranked lists, commonly using a score proportional to 1/(k + rank).


**Q1105. What is a cross-encoder reranker?**

A model that jointly scores query-document pairs. It is often more accurate than bi-encoder retrieval but costs more per candidate.


**Q1106. What is retrieval recall@k?**

The fraction of relevant evidence items found within the top k retrieved results. It measures retrieval coverage, not final answer correctness.


**Q1107. How do you evaluate citation correctness?**

Check whether each citation supports its associated claim, points to the right passage and covers all claims that need evidence.


**Q1108. How do you enforce document ACLs in vector search?**

Apply identity-aware authorization filters before returning content. Do not retrieve unauthorized passages and rely on the model to conceal them.


**Q1109. How do you handle document deletion in RAG?**

Use stable document IDs, version metadata and deletion events; remove or tombstone all associated chunks and verify stale content is no longer retrievable.


**Q1110. When should you not use RAG?**

When the task is deterministic computation, a structured database/API is more appropriate, knowledge is stable and already encoded, or retrieval costs exceed its benefit.



## Expanded supplement — Architecture and training stability


**Q1111. Pre-norm versus post-norm Transformer?**

Pre-norm applies normalization before attention/MLP sublayers and often improves optimization stability in deep networks. Post-norm applies it after residual addition.


**Q1112. What is RMSNorm?**

A normalization method that scales activations by their root-mean-square magnitude without subtracting the mean.


**Q1113. What is RoPE?**

Rotary positional embedding rotates query and key vectors by position, encoding relative position information in attention dot products.


**Q1114. What is SwiGLU?**

A gated feed-forward activation using a SiLU-based gate multiplied by another projection.


**Q1115. What is Mixture of Experts?**

A model architecture with multiple expert networks and a router that activates a subset of experts for each token.


**Q1116. Why is MoE load balancing important?**

Without it, some experts can be overloaded while others are underused, causing compute imbalance and dropped or delayed tokens.


**Q1117. What causes exploding gradients?**

Large repeated gradient products, poor initialization, high learning rates or numerical instability. Diagnose norms and use clipping or more stable settings.


**Q1118. What is gradient clipping?**

It limits gradient magnitude, commonly by rescaling the global norm when it exceeds a threshold.


**Q1119. What is AdamW?**

An adaptive optimizer that decouples weight decay from the gradient-based parameter update.


**Q1120. What is learning-rate warmup?**

A schedule that gradually increases the learning rate at training start to reduce early instability.



## Expanded supplement — Hands-on debugging and PyTorch


**Q1121. model.eval() versus torch.no_grad()?**

eval() changes behavior of modules such as dropout; no_grad() disables autograd recording. They solve different problems and are often used together for inference.


**Q1122. What is torch.inference_mode()?**

An inference-focused context that disables autograd and additional tensor tracking overhead, with stricter restrictions than no_grad().


**Q1123. Why are CUDA timings misleading without synchronization?**

GPU kernels launch asynchronously, so CPU wall-clock timing may measure launch time rather than completion. Use CUDA events or synchronize.


**Q1124. How do you detect NaNs during training?**

Check inputs, logits, loss, gradients and optimizer states for finite values; inspect precision, masks, learning rate and corrupted examples.


**Q1125. How do you profile a PyTorch training step?**

Use torch.profiler with CPU/CUDA activities and inspect kernel time, memory, synchronization, communication and data-loader stalls.


**Q1126. What is pinned memory?**

Page-locked host memory that can improve asynchronous host-to-device transfers, at the cost of consuming non-pageable system memory.


**Q1127. Why detach tensors before storing metrics?**

To avoid retaining computation graphs and consuming memory. Store detached CPU scalars for logging.


**Q1128. How do you test a custom loss?**

Compare against a trusted implementation, test edge cases, verify gradients and use numerical gradcheck where applicable.


**Q1129. How do you debug a distributed hang?**

Verify all ranks enter collectives in the same order, compare shapes and process groups, inspect rank logs and create a minimal reproducer.


**Q1130. How do you make checkpoint writes robust?**

Write to a temporary location, verify files and checksums, atomically publish a manifest, and retain a previous known-good checkpoint.



## Expanded supplement — Senior behavioral and project defense


**Q1131. Walk me through an LLM system you built end to end.**

Explain the problem, constraints, architecture, your personal ownership, data/model decisions, evaluation, deployment, measured outcomes and failures.


**Q1132. Why do you want an LLM post-training role?**

Connect interest in adapting foundation models to measurable behavior with ownership across data, objectives, experiments, evaluation and deployment.


**Q1133. Fine-tuning versus prompting versus RAG?**

Prompting changes task instructions; RAG supplies external/current knowledge; fine-tuning changes model behavior or task adaptation. Benchmark combinations for the use case.


**Q1134. Describe a failed training experiment.**

State the hypothesis, evidence, root cause, corrective action and lesson. Be candid and distinguish measured results from assumptions.


**Q1135. How would you challenge an unusually strong research result?**

Audit splits and contamination, reproduce baselines, inspect metric definitions, validate evaluation code and run multiple seeds and out-of-distribution tests.


**Q1136. How do you prioritize quality against inference cost?**

Define quality and SLOs, measure cost per successful task, profile bottlenecks and test routing, compression or caching while tracking regressions.


**Q1137. What would you do in your first 30 days?**

Map architecture and ownership, reproduce key evaluations, inspect production SLOs and incidents, identify the largest gap and propose a prioritized plan.


**Q1138. How do you mentor model-training engineers?**

Teach objectives and systems fundamentals, standardize reproducible experiments, require tests and evaluation reports, and delegate bounded ownership.


**Q1139. How do you present uncertainty to executives?**

Separate facts, assumptions and unknowns; show confidence ranges and risks; recommend the experiment that most reduces decision uncertainty.


**Q1140. What makes an LLM system production-ready?**

Validated quality, security and privacy controls, predictable latency and cost, observability, recovery, versioned artifacts, tested deployment and clear ownership.



## Expanded supplement — Hiring manager, role scope and compensation


**Q1141. LLM engineer versus LLM research engineer?**

An LLM engineer emphasizes reliable product and platform delivery. A research engineer also implements and investigates training methods, reproduces papers and scales research ideas. Responsibilities overlap.


**Q1142. What demonstrates senior-level ownership?**

End-to-end decisions, measurable impact, sound trade-offs, incident ownership, reproducible experiments, mentoring and cross-team architecture influence.


**Q1143. What if you have not trained a billion-parameter model?**

Be transparent. Demonstrate small-scale experiments, memory/FLOP calculations, distributed design understanding and a credible scaling plan.


**Q1144. How should you present use of an open-source trainer?**

Explain what the library handled, what you modified, which internals you inspected, how you validated the objective and what experiments you ran.


**Q1145. How do you assess whether a role is genuinely research-led?**

Ask about research questions, data ownership, compute, evaluation infrastructure, publication/IP expectations, model release authority and production responsibilities.


**Q1146. How do you estimate an unfamiliar LLM project?**

Break it into data, model, evaluation, infrastructure, security and deployment; identify unknowns; run a time-boxed feasibility experiment; revise estimates from evidence.


**Q1147. What questions should you ask the interviewer?**

Ask about lifecycle ownership, training data, compute, alignment methods, evaluation standards, deployment scale, research autonomy and first-six-month expectations.


**Q1148. How do you discuss salary expectations?**

Research role level and total compensation; clarify fixed, variable and equity; give a reasoned range tied to scope and demonstrated impact.


**Q1149. What if benchmark scores improve but user trust declines?**

Do not ship on aggregate scores alone. Investigate failure slices, add release gates and human review, and constrain or roll back the model.


**Q1150. How do you define first-six-month success?**

Agree on a shipped capability, measurable quality or reliability improvement, reproducible training/evaluation pipeline and clear operational ownership.

## Sources and further reading
- [Accenture candidate report: GenAI developer themes](https://www.glassdoor.com/Interview/I-had-appplied-for-Gen-AI-developer-position-Below-were-the-question-asked-What-is-agentic-ai-and-ai-agents-Which-is-b-QTN_8348946.htm)
- [Accenture candidate report: AI/ML Bengaluru](https://www.jointaro.com/interviews/companies/accenture/experiences/aiml-engineer-bengaluru-karnataka-july-31-2026-accepted-offer-positive-a81c8c97/)
- [Accenture candidate report: fine-tuning vs RAG](https://www.interviewquery.com/guides/accenture-ai-engineer/experiences/36512)
- [Accenture candidate report: LLM operations](https://www.geeksforgeeks.org/interview-experiences/accenture-interview-experience-for-llm-operations-engineer-experienced/)
- [Accenture candidate report: retrieval and generation](https://www.jointaro.com/interviews/companies/accenture/experiences/aiml-engineer-india-september-1-2024-accepted-offer-neutral-83290aeb/)
- [Community interview guide (not verified company questions)](https://github.com/bnovik0v/llm-interview-questions)
- [TRL documentation](https://huggingface.co/docs/trl/en/index)
- [PyTorch documentation](https://docs.pytorch.org/)
- [vLLM documentation](https://docs.vllm.ai/)
- [LoRA paper](https://arxiv.org/abs/2106.09685)
- [InstructGPT paper](https://arxiv.org/abs/2203.02155)
- [DPO paper](https://arxiv.org/abs/2305.18290)
- [PPO paper](https://arxiv.org/abs/1707.06347)
- [DeepSeekMath paper (GRPO)](https://arxiv.org/abs/2402.03300)
- [Knowledge distillation paper](https://arxiv.org/abs/1503.02531)
- [PagedAttention paper](https://arxiv.org/abs/2309.06180)
