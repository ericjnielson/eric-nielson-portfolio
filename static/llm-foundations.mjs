export default [
  {
    title: 'Foundations',
    intro: 'Follow a word from its spelling to a point in space, then see how a search engine finds related plays.',
    step: 0,
    topics: [
      [
        'How small should a token be?',
        'Whole words keep sequences short but require a large vocabulary. Individual characters make unfamiliar names easier to spell at the cost of more steps. A byte tokenizer can cover any UTF-8 text with 256 base symbols, though a single character can take several bytes. Subwords reuse common chunks while keeping many familiar words intact.',
        'playoff → play + off → p l a y o f f',
        'A tokenizer could read “playoff” as 1 word, 2 subwords or 7 characters. Its 7 ASCII letters also take 7 bytes.',
      ],
      [
        'Vocabulary, unknowns and padding',
        'A vocabulary assigns each token an integer ID. If a tokenizer cannot represent a string, it may replace it with [UNK], losing the original spelling. [PAD] fills empty positions so sequences can share a batch. An attention mask keeps those filler positions out of the calculation.',
        'padding needed = batch width − sequence length',
        'A batch holds two play descriptions of 5 and 8 tokens. The shorter one needs 3 padding positions.',
      ],
      [
        'Byte-pair encoding',
        'During training, byte-pair encoding (BPE) repeatedly joins a frequent adjacent pair and adds the new piece to the vocabulary. At inference, it follows the learned merge order. Frequent strings take fewer steps to read, but each new piece needs a vocabulary entry.',
        'g o a l → go a l → go al → goal',
        'With these three merge rules, “goal” goes from 4 pieces to 1. The model now looks up one ID for the entire word.',
      ],
      [
        'Unigram tokenization',
        'A unigram tokenizer assigns a probability to each piece. To find the most likely split, it compares products of piece probabilities across possible ways to spell the same text. This can favor a longer split, even when a single token exists.',
        'P(split) = P(piece₁) × … × P(pieceₙ)',
        'Suppose “play” and “off” have probabilities 0.04 and 0.03. Their product of 0.0012 beats the single token “playoff” at 0.0005.',
      ],
      [
        'Embeddings and cosine similarity',
        'An embedding maps a token or document to a vector of numbers. Cosine similarity measures how closely two nonzero vectors point in the same direction. A score of 1 means identical direction, 0 means perpendicular and −1 means opposite. Ignoring length helps compare patterns but discards differences in magnitude.',
        'cos θ = (a · b) ÷ (‖a‖ × ‖b‖)',
        'Imagine a vector counting runs and passes. Two teams with [12, 18] and [20, 30] have cosine similarity 1 because both pass on 60% of plays.',
      ],
      [
        'Finding similar plays quickly',
        'Approximate nearest neighbor (ANN) search trades some accuracy for speed by checking likely matches first. One approach, locality-sensitive hashing (LSH), groups vectors using short codes. For cosine similarity, random dividing planes give nearby directions a higher chance of sharing a code. A close match can still fall into a different bucket.',
        'one code bit = 1 if vector · plane normal ≥ 0, else 0',
        'A coach could search 100,000 play descriptions by comparing only the 400 candidates in matching buckets. Some relevant plays may be missing.',
      ],
    ],
  },
  {
    title: 'Transformers',
    intro: 'See how a Transformer decides which words can interact, how much information they exchange and what each layer keeps.',
    step: 3,
    topics: [
      [
        'Queries, keys and values',
        'Three projections turn a token’s features into a query, a key and a value (QKV). A query scores the available keys. Dividing by the square root of the key width keeps scores from growing too large as the width increases. Softmax turns the scores into shares that weight the values.',
        'attention = softmax(QKᵀ ÷ √d) V',
        'When “will” assigns “team” 83.6% attention in head A, a value of 1.397 contributes about 1.167 to the first feature.',
      ],
      [
        'Why use multiple heads?',
        'Multi-head attention (MHA) runs several comparisons in parallel, then mixes the joined results with an output projection. Grouped-query attention (GQA) shares keys and values within groups of query heads. Multi-query attention (MQA) shares one set across all heads. Sharing reduces memory during generation but gives the model fewer distinct keys and values.',
        'output = concat(head₁, …, headₕ) Wₒ',
        'For a football recap with 8 query heads, ordinary multi-head attention stores 8 key–value pairs per token per layer. GQA might store 2 and MQA stores 1.',
      ],
      [
        'How word order enters the model',
        'A Transformer can add a fixed pattern of sine and cosine waves or a learned position vector to each token. A learned table can adapt to training examples but has a fixed range. Rotary position embeddings (RoPE) rotate query and key pairs so their dot products depend on relative position.',
        'relative rotation = (query position − key position) × frequency',
        'In “The team will”, “will” is at position 2 and “team” at 1. At 1 radian per position, the difference is 1 radian.',
      ],
      [
        'What survives each layer?',
        'Attention mixes information across positions. A feed-forward network (FFN) then applies the same nonlinear transformation to each position separately. Residual connections add each proposed change to the incoming features, giving gradients a direct route through many layers. RMSNorm rescales features before each transformation in this model.',
        'h = x + attention(norm(x)) → y = h + FFN(norm(h))',
        'For “will” in the team prompt, the first feature starts at 0. Attention adds about 0.9647 and the FFN adds about 0.1736, leaving 1.1383 before final scaling.',
      ],
      [
        'Who can read which words?',
        'An encoder builds representations of an input. With bidirectional self-attention, each word can read the whole input. A causal decoder uses masked self-attention to block future tokens as it writes. In an encoder–decoder model, cross-attention also lets decoder queries read the encoder’s keys and values.',
        'self-attention uses one sequence → cross-attention connects two',
        'In a 5-token play description, a bidirectional encoder lets position 2 see all 5 tokens. Counting positions from 1, a causal decoder lets it see only the first 2.',
      ],
      [
        'BERT, T5 and GPT',
        'Encoder-only BERT can classify a passage using the [CLS] token at its start. Encoder–decoder T5 reads a source sentence and translates it one token at a time. Decoder-only models such as GPT, DeepSeek-V3, Mistral 7B and Gemma 2 predict the next token from prior text. Some use a beginning-of-sequence marker such as [BOS].',
        'BERT → label     T5 → translated text     GPT → continuation',
        'BERT could label a recap as 1 of 3 sports. T5 could translate “We won” into “Ganamos”, while GPT could complete “We won by” with “two”.',
      ],
    ],
  },
  {
    title: 'Language models',
    intro: 'Connect the small model in this simulator to larger systems, from the number of weights they use to the way they choose an answer.',
    step: 7,
    topics: [
      [
        'What makes a language model large?',
        'A large language model (LLM) learns patterns from extensive training data using adjustable parameters that often number in the billions. There is no fixed parameter threshold. An autoregressive language model assigns probabilities to sequences by predicting one token at a time. More parameters can increase capacity while raising memory and computing costs.',
        'P(a, b, c) = P(a) × P(b | a) × P(c | a, b)',
        'If the next three tokens of a sports headline have successive probabilities of 0.5, 0.4 and 0.2, that exact continuation has probability 0.04, or 4%.',
      ],
      [
        'Dense models and sparse experts',
        'A dense layer applies the same feed-forward network to every token. A sparse mixture of experts (MoE) uses a learned gate to select a few networks and weight their outputs. This increases total capacity while limiting computation per token. Keeping all experts available still costs memory, and uneven routing can slow a batch.',
        'output = Σ gate weightᵢ × expertᵢ(input) over selected experts',
        'For “touchdown”, a router might select 2 of 8 experts. If their first features are 4 and 2, weights of 0.7 and 0.3 give 3.4.',
      ],
      [
        'Prompting with examples',
        'A prompt can specify the task, supply evidence and show the desired answer format. Zero-shot prompting gives no worked examples. Few-shot prompting includes a small set of demonstrations. These examples guide the current prediction without changing model weights, but they take space in the context window.',
        'prompt = instructions + examples + new input',
        'To classify a play, show 2 examples labeled “run” and “pass”. Then ask for one label for “The quarterback throws deep”.',
      ],
      [
        'Context length and context rot',
        'A context window limits how many tokens a model can process together. In a shared window, the prompt and generated answer compete for space. Even when text fits, a model can miss details buried among distractions. This decline in effective use of longer inputs is sometimes called context rot.',
        'room for an answer = window size − all input tokens',
        'An 8,192-token window with 7,000 input tokens leaves at most 1,192 for the answer. Try comparing a full season log with a short list of relevant injuries.',
      ],
      [
        'Decoding and temperature',
        'Greedy decoding picks the highest score, while sampling draws from a distribution. For positive temperature T, dividing scores by T before softmax changes their spread without changing their ranking. Lower temperatures concentrate probability on the leaders. Higher temperatures give less likely alternatives more chances.',
        'P(next token) = softmax(scores ÷ T)',
        'Suppose only “win” and “lose” compete with scores 2 and 1. Lowering T from 1 to 0.5 raises the chance of “win” from 73.1% to 88.1%.',
      ],
    ],
  },
];
