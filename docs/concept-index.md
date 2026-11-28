# Concept index

The book teaches each idea once and then uses it wherever it is needed. That is right
for a reference and confusing on arrival, because landing on *calibration* in a design
chapter tells you nothing about whether you have found the full treatment or a
three-line restatement.

This index says which it is. Every concept has exactly one page where it is **derived**;
everywhere else it is either **drilled** for recall or **applied** to a problem.

* **Derived** is where to go to actually learn it. Start here if it is new or rusty.
* **Drilled** is the coding canon and the breadth review: recall under time pressure,
  not explanation.
* **Applied** is a design, company or project chapter using it in anger. These restate
  only the part they need, and they add the context that makes it matter.

A concept is listed under a page only when that page gives it a heading of its own, so
passing mentions are not counted.

| Concept | Derived | Drilled | Applied |
|---|---|---|---|
| **Attention (scaled dot-product)** | [05. attention mathematics](part05-sequence-transformers/03-attention-mathematics.md) | [19. deep learning transformers](part19-breadth-review/03-deep-learning-transformers.md) · [19. rapid fire](part19-breadth-review/06-rapid-fire.md) | [01. linear algebra](part01-math/01-linear-algebra.md) · [01. calculus matrix calculus](part01-math/02-calculus-matrix-calculus.md) · [02. kernel methods svm](part02-classical/07-kernel-methods-svm.md) · [05. seq2seq attention](part05-sequence-transformers/02-seq2seq-attention.md) · [06. pretraining data objective](part06-llm-training/01-pretraining-data-objective.md) · [06. efficient attention kv cache](part06-llm-training/04-efficient-attention-kv-cache.md) · [08. vision transformers](part08-multimodal/01-vision-transformers.md) |
| **Backpropagation and the chain rule** | [03. backpropagation](part03-neural-nets/02-backpropagation.md) | [19. deep learning transformers](part19-breadth-review/03-deep-learning-transformers.md) | [01. calculus matrix calculus](part01-math/02-calculus-matrix-calculus.md) · [05. rnn lstm gru](part05-sequence-transformers/01-rnn-lstm-gru.md) |
| **Cross-entropy and the softmax gradient** | [01. information theory](part01-math/05-information-theory.md) | [16. timed drills](part16-coding-canon/03-timed-drills.md) · [19. basics losses models](part19-breadth-review/01-basics-losses-models.md) | [01. tensor shapes broadcasting](part01-math/07-tensor-shapes-broadcasting.md) · [02. logistic softmax regression](part02-classical/02-logistic-softmax-regression.md) · [03. mlp and activations](part03-neural-nets/01-mlp-and-activations.md) · [03. backpropagation](part03-neural-nets/02-backpropagation.md) · [23. math](part23-derivations/01-math.md) |
| **KL divergence** | [01. information theory](part01-math/05-information-theory.md) | none | [09. gans](part09-generative/02-gans.md) |
| **Calibration and ECE** | [13. uncertainty reliability](part13-retrieval-eval-reliability/03-uncertainty-reliability.md) | [19. evaluation debugging](part19-breadth-review/02-evaluation-debugging.md) | [01. statistics](part01-math/04-statistics.md) · [02. logistic softmax regression](part02-classical/02-logistic-softmax-regression.md) · [17. ads ctr prediction](part17-ml-system-design/03-ads-ctr-prediction.md) · [21. deliverability system design](part21-zipline-offboard/05-deliverability-system-design.md) · [21. evaluation and scaling](part21-zipline-offboard/06-evaluation-and-scaling.md) |
| **KV cache** | [06. efficient attention kv cache](part06-llm-training/04-efficient-attention-kv-cache.md) | [16. timed drills](part16-coding-canon/03-timed-drills.md) | [05. transformer architectures](part05-sequence-transformers/04-transformer-architectures.md) · [06. large model architecture](part06-llm-training/03-large-model-architecture.md) · [06. quantization](part06-llm-training/05-quantization.md) |
| **LoRA and low-rank adaptation** | [06. fine tuning lora](part06-llm-training/06-fine-tuning-lora.md) | [16. shape drills](part16-coding-canon/02-shape-drills.md) · [16. timed drills](part16-coding-canon/03-timed-drills.md) · [19. llms multimodal](part19-breadth-review/04-llms-multimodal.md) | [01. linear algebra](part01-math/01-linear-algebra.md) |
| **Normalization (LayerNorm, RMSNorm)** | [03. normalization](part03-neural-nets/05-normalization.md) | [16. timed drills](part16-coding-canon/03-timed-drills.md) · [19. deep learning transformers](part19-breadth-review/03-deep-learning-transformers.md) · [19. llms multimodal](part19-breadth-review/04-llms-multimodal.md) | [01. linear algebra](part01-math/01-linear-algebra.md) · [05. transformer architectures](part05-sequence-transformers/04-transformer-architectures.md) |
| **Positional encodings and RoPE** | [05. positional encodings](part05-sequence-transformers/05-positional-encodings.md) | [19. deep learning transformers](part19-breadth-review/03-deep-learning-transformers.md) · [19. llms multimodal](part19-breadth-review/04-llms-multimodal.md) | [06. mid training](part06-llm-training/07-mid-training.md) · [08. vlm architecture](part08-multimodal/04-vlm-architecture.md) |
| **IoU and non-maximum suppression** | [04. detection](part04-vision/04-detection.md) | [16. shape drills](part16-coding-canon/02-shape-drills.md) · [16. timed drills](part16-coding-canon/03-timed-drills.md) | [13. evaluation](part13-retrieval-eval-reliability/02-evaluation.md) · [21. evaluation and scaling](part21-zipline-offboard/06-evaluation-and-scaling.md) · [21. coding drills](part21-zipline-offboard/coding-drills.md) |
| **Bird's-eye-view lifting** | [11. multi camera bev](part11-perception-autonomy/02-multi-camera-bev.md) | [16. shape drills](part16-coding-canon/02-shape-drills.md) | [17. perception system av](part17-ml-system-design/05-perception-system-av.md) · [17. novel object 3d detection](part17-ml-system-design/13-novel-object-3d-detection.md) · [18. tesla](part18-company-deep-dives/tesla.md) |
| **Approximate nearest neighbours** | [13. retrieval and rag](part13-retrieval-eval-reliability/01-retrieval-and-rag.md) | none | [17. visual search image retrieval](part17-ml-system-design/06-visual-search-image-retrieval.md) · [18. netflix spotify](part18-company-deep-dives/netflix-spotify.md) |
| **Contrastive learning and InfoNCE** | [08. clip contrastive](part08-multimodal/03-clip-contrastive.md) | [19. llms multimodal](part19-breadth-review/04-llms-multimodal.md) | [01. information theory](part01-math/05-information-theory.md) · [10. self supervised learning](part10-self-supervised/01-self-supervised-learning.md) |
| **The Kalman filter** | [11. tracking](part11-perception-autonomy/04-tracking.md) | none | none |
| **PPO and the clipped objective** | [12. policy gradients ppo](part12-rl/04-policy-gradients-ppo.md) | [16. timed drills](part16-coding-canon/03-timed-drills.md) | [07. rlhf ppo](part07-post-training/03-rlhf-ppo.md) |
| **Diffusion forward and reverse process** | [09. diffusion](part09-generative/03-diffusion.md) | none | none |
| **Quantization** | [06. quantization](part06-llm-training/05-quantization.md) | none | [14. training systems](part14-systems/02-training-systems.md) · [20. edge perception deep dive](part20-project-deep-dive/03-edge-perception-deep-dive.md) |
| **Bias and variance** | [02. linear regression](part02-classical/01-linear-regression.md) | none | none |

## Using this with the rest of the book

If a concept is new, read its **derived** page, which now opens with a picture and a
worked example before any algebra, and follow the link to
[Part XXIII](part23-derivations/index.md) when you want the proof.

If it is rusty, read the **derived** page's interview card and then one **applied**
row, which is usually faster than re-reading the derivation.

If you are a week out from a loop, work the **drilled** entries with a timer and use
the derived pages only to repair what you get wrong.

*Generated by `scripts/build_concept_index.py`. Edit the concept list there, not here.*
