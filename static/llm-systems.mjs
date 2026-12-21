export default [
  {
    title: 'LLM systems',
    intro: 'Why can a model read a long prompt in one pass but take several seconds to finish a sentence? Follow the work across tokens, memory and processors.',
    step: 7,
    topics: [
      [
        'Prefill and decoding',
        'During prefill, the model processes prompt positions in parallel and scores the first output token. During ordinary autoregressive decoding, each new token becomes input for the next prediction. A long prompt can delay the first word, while a long answer adds sequential steps.',
        'Total time ≈ time to first token + (output tokens − 1) × average time per later token',
        'If the first token takes 200 ms and each later token takes 30 ms, a 21-token answer takes about 800 ms.'
      ],
      [
        'KV cache and prompt caching',
        'A causal Transformer stores keys and values for earlier tokens at each layer. A new query can read them without recomputing them. Prompt caching can also reuse a matching prefix across requests to the same model. Keeping more prefixes saves work but consumes memory.',
        'New prompt tokens to process = prompt length − reusable prefix length',
        'Two questions start with the same 800-token game report. If all 800 tokens are cached, a 920-token second prompt needs only 120 new positions processed.'
      ],
      [
        'FlashAttention',
        'FlashAttention moves small tiles from GPU high-bandwidth memory (HBM) into fast on-chip memory (SRAM). It tracks a running maximum and rescales the weighted sum and its denominator as each tile arrives. This computes exact attention without storing the full score matrix in HBM. Dense attention still does quadratic work.',
        'Attention output = Σ exp(score − max) × value / Σ exp(score − max)',
        'At 4,096 tokens, a full square score matrix has about 16.8 million entries per head. A 128 × 128 tile holds just 16,384 scores at a time.'
      ],
      [
        'PagedAttention',
        'PagedAttention divides the KV cache into fixed-size blocks that can sit anywhere in memory. A block table restores token order. Requests can share identical prefix blocks and allocate new ones as they diverge. Smaller blocks reduce unused space in the last block but require more bookkeeping.',
        'Blocks needed = ⌈token count / tokens per block⌉',
        'With 16 slots per block, 35 tokens need 3 blocks and leave 13 slots unused. A second sequence with the same first 32 tokens can share the first 2 blocks.'
      ],
      [
        'Distributed parallelism',
        'Data parallelism splits examples across model replicas. Tensor parallelism divides operations within a layer, while pipeline parallelism assigns groups of layers to different devices. Expert parallelism spreads specialized networks across devices and routes tokens to them. More devices can fit larger models, but exchanging results and waiting for busy devices costs time.',
        'Workers in one simple layout = data replicas × pipeline stages × tensor partitions',
        'Two replicas, each with 4 stages and 2 GPUs per stage, use 16 GPUs. In an expert layer, 8 experts could be divided among 4 GPUs with 2 experts each.'
      ],
      [
        'Speculative decoding',
        'A smaller model drafts several tokens. The target model verifies them in one pass, accepting in order. At the first rejection, discard the remaining draft and sample from the normalized positive difference between target and draft probabilities. This preserves the target distribution, but frequent rejections erode the speedup.',
        'Accept with min(1, target / draft)  ·  Correction weight = max(target − draft, 0)',
        'If the draft assigns “win” 60% and the target assigns it 45%, accept “win” 75% of the time. After rejection, only tokens the draft underweighted can replace it.'
      ]
    ]
  },
  {
    title: 'Diffusion models',
    intro: 'An autoregressive model extends the text it already has. A diffusion model learns to repair a noisy version of the text. The difference changes which words can help predict a missing one.',
    step: 7,
    topics: [
      [
        'Autoregressive or diffusion?',
        'An autoregressive model (ARM) predicts each token from the prefix to its left. A masked diffusion language model (dLLM) can propose tokens for several gaps using visible context on both sides. Parallel proposals can reduce the number of passes, but each pass may revisit the whole sequence.',
        'ARM   The team → The team will     ·     dLLM   The □ □ win → The team will win',
        'Four new tokens normally require 4 successive ARM predictions. A dLLM might fill 2 gaps per round in 2 rounds, though those rounds may take longer.'
      ],
      [
        'Continuous and discrete noise',
        'Continuous text diffusion adds noise to numerical embeddings, then maps denoised vectors back to words. Discrete masked diffusion replaces selected token IDs with a mask symbol. The discrete version keeps visible tokens intact, while the continuous version can make small changes to every coordinate.',
        'Continuous   z = √a × embedding + √(1 − a) × noise     ·     Discrete   token → □',
        'If a = 0.64, a coordinate of 1 with noise −0.5 becomes 0.8 × 1 + 0.6 × (−0.5) = 0.5. A masked token simply becomes a gap.'
      ],
      [
        'Forward corruption',
        'During masked diffusion training, sample a noise level and hide each eligible token with that probability. A low noise level leaves strong clues. A high level forces the model to reconstruct more of the sentence with less context.',
        'Expected gaps = eligible tokens × mask probability',
        'With 8 eligible tokens and a mask probability of 0.25, expect 2 gaps on average. Any individual example can have more or fewer.'
      ],
      [
        'Learning to denoise',
        'The model predicts the original token at each hidden position. Training penalizes low probability for the correct answer and can weight the penalty by the noise level. Sampling different levels teaches the model to handle both nearly blank sequences and small repairs.',
        'Masked loss at level t = weight(t) × Σ over gaps [−ln P(original token | noisy text)]',
        'With weight 1, probabilities of 0.8 and 0.5 for two correct tokens give a combined loss of about 0.916 nats.'
      ],
      [
        'Inference and infilling',
        'At inference, keep the prompt visible and begin with masked answer positions. Each round predicts missing tokens using visible ones. A model trained for arbitrary-order infilling can also keep a known ending fixed and fill the middle. This helps with edits, though the decoder must decide how much space to leave.',
        'The □ will □ → The □ will win → The team will win',
        'With 2 gaps, the model can choose “win” first. That choice then helps it choose “team” instead of “fans” for the earlier gap.'
      ],
      [
        'Acceptance and remasking',
        'A decoding schedule sets how many guesses to keep each round. One strategy accepts the most confident proposals and masks the others again so they can use updated context. Keeping more at once saves passes but can lock in early mistakes. Some decoders allow earlier choices to be revised.',
        'Gaps left after a round = previous gaps − newly accepted tokens',
        'With 6 gaps and a schedule of 3, then 2, then 1 acceptance, the remaining gaps fall from 6 to 3 to 1 to 0. This assumes accepted tokens stay fixed.'
      ]
    ]
  }
]
