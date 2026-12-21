export default [
  {
    title: 'Training and reasoning',
    intro: 'The simulator updates one layer for one answer. A full training run starts with ordinary text, then uses examples, preferences or feedback to shape how the model responds.',
    step: 8,
    topics: [
      [
        'Pretraining and cross-entropy',
        'Slide the prediction target one token ahead of the input. Each position supplies its own label, so a game recap becomes many training examples. Cross-entropy (CE) averages the surprise of the actual tokens. A confident mistake costs much more than a hesitant one.',
        'Loss = mean of −ln P(actual token | earlier tokens)',
        'If “win” occurs, assigning it 80% probability costs 0.223 nats. Assigning it just 10% costs 2.303 nats.',
      ],
      [
        'Scaling laws and the training budget',
        'Scaling laws estimate how validation loss changes with parameter count N and training tokens D. Researchers fit the constants to smaller runs. A larger model costs more per token, so a fixed budget forces a choice between extra capacity and more examples.',
        'Loss ≈ baseline + A / Nᵅ + B / Dᵝ',
        'If α is 0.5, quadrupling N halves the model-size term. The baseline and data term stay the same if D stays fixed.',
      ],
      [
        'Supervised fine-tuning and instructions',
        'Supervised fine-tuning (SFT) trains an existing model on selected examples. Instruction tuning pairs requests with demonstrations of useful answers. A common setup gives the model the entire conversation but scores only the assistant’s reply, so example quality matters.',
        'SFT loss = sum of reply token losses / reply token count',
        'A coach asks for a two-sentence recap. If the request uses 12 tokens and the reply uses 30, only those 30 reply tokens contribute directly to this loss.',
      ],
      [
        'Parameter-efficient fine-tuning',
        'Parameter-efficient fine-tuning (PEFT) freezes most weights. Low-rank adaptation (LoRA) adds a product of two small matrices to a weight matrix. Prefix tuning learns virtual context vectors, while adapter layers add small trainable networks. These methods reduce storage per task but restrict what the update can change.',
        'LoRA update = B × A, with shapes (m × r) and (r × n)',
        'For a 512 × 512 matrix and rank 8, train 512 × 8 + 8 × 512 = 8,192 values instead of 262,144. That is 3.125% of the original count.',
      ],
      [
        'Reward models, best-of-N and RLHF',
        'A reward model (RM) can learn to score answers from human rankings. Best-of-N (BoN) generates several answers and keeps the highest scorer. This form of rejection sampling costs extra at each request. Reinforcement learning from human feedback (RLHF) can use those scores to update the generator, so the learned preference carries into later requests.',
        'Best-of-N choice = answer with maximum reward among N samples',
        'Four recaps score 0.4, 0.9, 0.7 and 0.2. The second wins, even if the scorer overlooked a wrong final score.',
      ],
      [
        'Direct preference optimization',
        'Direct preference optimization (DPO) trains on a preferred and a rejected answer to the same prompt. Divide their probability ratio under the current model by their ratio under a frozen reference to get M. The pair loss falls as M rises. This skips a separate reward model but relies on good comparisons.',
        'DPO loss = ln(1 + M⁻ᵝ)',
        'The reference favors the preferred recap by 2 to 1. If the current model favors it by 6 to 1, M = 3 and the loss at β = 1 is 0.288.',
      ],
      [
        'Reasoning models and compute budgets',
        'Chain-of-thought (CoT) reasoning uses intermediate steps to solve a problem. Train-time scaling can spend more compute rewarding strategies that lead to correct answers. Test-time scaling allows more reasoning steps. Budget forcing can end a solution early or prompt another check. Extra tokens cost time and can introduce new errors.',
        'Training → update weights     Test time → vary reasoning tokens',
        'A model checks whether three touchdowns with extra points and two field goals sum to 27. Allowing 128 reasoning tokens instead of 32 gives it four times the space to check.',
      ],
      [
        'On-policy distillation',
        'In on-policy distillation (OPD), a student model generates the text. A teacher scores next-token choices at the prefixes the student actually reaches, including mistakes. One approach minimizes reverse KL divergence at each step. This supplies detailed feedback but requires extra teacher evaluations.',
        'KL(student ∥ teacher) = Σ pₛ × ln(pₛ / pₜ)',
        'For two possible verbs, the student gives 60% and 40% while the teacher gives 80% and 20%. Their reverse KL at this position is about 0.105 nats.',
      ],
    ],
  },
  {
    title: 'Reinforcement learning',
    intro: 'Suppose a model writes a scoreboard summary and earns a score only after finishing. How can that final score change the earlier choices that produced the answer?',
    step: 8,
    topics: [
      [
        'Agent, state, action and return',
        'In reinforcement learning (RL) for text, the model is the agent. Its state is the prompt plus tokens so far. Its policy gives a probability for each next action, or token. A reward scores an outcome. Return G adds future rewards, with discount γ controlling how much later feedback counts.',
        'G = r₁ + γr₂ + γ²r₃ + …',
        'A three-token answer earns 0, 0 and 1. With γ = 1 its return is 1, while γ = 0.9 gives the first decision a return of 0.81.',
      ],
      [
        'Value and advantage',
        'A value function estimates the return the current policy can expect from a state. Subtract that baseline from the observed return to estimate advantage. This helps distinguish a strong decision on a hard prompt from an ordinary decision on an easy one. A learned value model takes extra training.',
        'V(s) = E[G | s]     A ≈ G − V(s)',
        'A recap scoring 0.8 against an expectation of 0.5 earns an advantage of +0.3. Against an expectation of 0.9, the same answer earns −0.1.',
      ],
      [
        'Policy gradients and REINFORCE',
        'REINFORCE samples actions, then raises the log probability of choices that beat a baseline and lowers it for those that fall short. An action-independent baseline can reduce noise without changing the expected gradient. A single outcome still makes it hard to isolate which token helped.',
        'Gradient estimate = Σ (Gₜ − b(sₜ)) × ∇ log π(aₜ | sₜ)',
        'A correct answer earning 1 against a baseline of 0.6 gives its token gradients a multiplier of +0.4. A failed answer earning 0 gets −0.6.',
      ],
      [
        'Proximal policy optimization',
        'Proximal policy optimization (PPO) compares the current probability of a sampled action to its probability under the policy that collected it. Call this ratio ρ. Clipping limits the incentive for a large favorable change. In RLHF, a separate KL penalty can discourage drifting too far from a frozen reference model.',
        'PPO term = min(ρA, clip(ρ, 1 − ε, 1 + ε) × A)',
        'A token moves from 20% to 30%, so ρ = 1.5. With advantage +1 and ε = 0.2, the objective term stops growing at 1.2 even though the ratio reached 1.5.',
      ],
      [
        'Verifiable rewards and reward hacking',
        'A verifier can check a numerical answer or run tests and return a reward. Reward hacking happens when the model satisfies the scoring rule while missing the real goal. Stronger checks help on tasks with clear answers, but writing quality or sound judgment is harder to verify automatically.',
        'Reward = 1 if the check passes, otherwise 0',
        'If the checker searches for “27” anywhere, a recap that says “27 or 24” gets full credit. Checking a single final numerical answer closes this loophole.',
      ],
      [
        'Group relative policy optimization',
        'Group relative policy optimization (GRPO) samples several answers to one prompt and compares each reward with its group. This replaces a learned value baseline with extra generations. The original objective uses clipped policy ratios and a KL penalty to a reference. Equal rewards provide no relative preference signal.',
        'Aᵢ = (rewardᵢ − group mean) / group standard deviation',
        'Rewards of 1, 1, 0 and 0 have mean 0.5 and population standard deviation 0.5. The advantages are +1, +1, −1 and −1.',
      ],
      [
        'Dr. GRPO and response length',
        'Dr. GRPO removes the division by group reward spread and replaces each answer’s length divisor with a shared constant. This reduces biases from prompt difficulty and answer length. Longer responses can now contribute more token terms, so it still matters how many tokens the model generates.',
        'Aᵢ = rewardᵢ − group mean     Token weight = Aᵢ / constant',
        'For equal advantages, dividing by answer length gives each token in a 20-token reply four times the weight of one in an 80-token reply. A common divisor gives them equal weight.',
      ],
      [
        'DAPO and dynamic sampling',
        'Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO) uses different clipping limits for increases and decreases. A higher upper limit gives promising rare tokens more room to gain probability. Dynamic sampling replaces groups with identical outcomes, spending more generations to collect informative comparisons.',
        'Clip range = [1 − εlow, 1 + εhigh]',
        'Limits of 0.20 and 0.28 give a range of 0.80 to 1.28. With four attempts, keep a group with two correct answers and resample after four correct or four wrong.',
      ],
    ],
  },
];
