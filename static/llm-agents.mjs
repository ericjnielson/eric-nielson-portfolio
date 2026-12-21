export default [
  {
    title: 'AI agents',
    intro: 'Suppose you want a matchup report before kickoff. Follow how a model can find evidence, respond to missing information and decide when the report is ready.',
    step: 7,
    topics: [
      [
        'Goals, chains and agents',
        'A chain follows a fixed sequence of tasks. An agent chooses its next action based on a goal and what happened so far. A chain is easier to test when the steps are predictable. An agent can change course when an expected source is missing.',
        'Goal + current state → next action or stop',
        'A chain fetches two rosters and summarizes them. If one roster is outdated, an agent can look for a newer release or flag the gap.',
      ],
      [
        'ReAct and tool calls',
        'ReAct alternates reasoning and acting. The agent observes the current state, plans a useful check and requests an action. The application can call an API, a defined interface to another service, and return the result as a new observation. Each extra check takes time.',
        'Observe → plan → act → observe again',
        'A report lists three players as questionable. The agent requests the final inactive list through an API and learns that two of the three are out.',
      ],
      [
        'What the agent harness controls',
        'An agent harness is the software around the model in tools such as Codex, Claude Code and Pi. It tracks state between turns, selects what goes into the next prompt, checks tool permissions and runs the loop. Stopping rules limit cost but can leave work incomplete.',
        'Stop on completion, a blocked action or a budget limit',
        'With four calls allowed, the agent uses three on rosters and one on weather. If a starter’s status is still unknown, the report says so.',
      ],
      [
        'Sparse, dense and hybrid retrieval',
        'A sparse retriever scores matching terms and works well for exact names. Dense search compares meaning through numerical vectors and can find paraphrases. Hybrid search combines the rankings, gaining coverage at the cost of running both searches.',
        'Hybrid candidates = lexical matches ∪ semantic matches',
        'A name search returns 10 passages and a search for “left the field injured” returns 10. With four passages in common, 16 unique candidates remain.',
      ],
      [
        'Reranking the evidence',
        'A reranker reads each candidate alongside the question and scores how directly it answers it. Joint scoring costs more than a fast search, so it usually runs on a shortlist. It cannot recover a passage the first search missed.',
        'Retrieved passages → relevance scores → top k passages',
        'Of 16 candidates, a roster announcement ranks 12th by keyword match. The reranker moves it to second, so it makes the top four.',
      ],
      [
        'Retrieval-augmented generation (RAG)',
        'RAG splits documents into searchable chunks and places selected passages in the model’s context with the instructions and question. Larger chunks preserve surrounding details but leave less room for other evidence. Check dates and citations because an outdated index can supply convincing old information.',
        'Evidence budget ≈ k × tokens per chunk',
        'Four 250-token chunks use 1,000 tokens before instructions. An index last refreshed at noon will miss an afternoon roster change.',
      ],
    ],
  },
  {
    title: 'Evaluation',
    intro: 'A polished report can still name the wrong starter. Test the evidence, the final answer and the work needed to produce it separately.',
    step: 7,
    topics: [
      [
        'LLM-as-a-Judge (LaaJ)',
        'A second model grades an answer against a rubric. It can work without a reference answer. Ask for a brief rationale tied to supporting evidence so reviewers can check the score. Automated grading scales to many answers, but the judge can miss the same errors as the writer.',
        'Score = factual accuracy + evidence + completeness',
        'Award up to two points per criterion. A report scoring 2 + 1 + 2 earns 5 of 6, with one point lost for an unsupported injury claim.',
      ],
      [
        'Reference overlap with ROUGE',
        'ROUGE compares generated text with a reference answer. ROUGE-1 recall measures how many reference words appear in the output, counting repeated words only up to their reference counts. This is reproducible, but overlap can miss paraphrases and reward a reversed fact.',
        'ROUGE-1 recall = matched word counts ÷ reference word count',
        '“The starter will not play” contains all four words of “The starter will play.” Recall is 100% even though the meaning is reversed.',
      ],
      [
        'Position and verbosity bias',
        'A judge can favor the first answer or the longer one. Swap the order and flag inconsistent winners. To control verbosity bias, give both writers the same word budget and penalize unnecessary length. Average scores across randomized orders.',
        'Order sensitivity = changed winners ÷ pairs tested twice',
        'If the winning report changes in 3 of 20 reversed pairs, order sensitivity is 15%. Send those three pairs to a human reviewer.',
      ],
      [
        'Self-enhancement and human alignment',
        'A judge can favor answers from its own model family. Hide author labels and cross-check scores with a different model family. Compare the judge’s choices against independent human ratings on held-out examples, including close calls. Agreement measures alignment with these reviewers, who can also make mistakes.',
        'Human agreement = matching decisions ÷ reviewed decisions',
        'The judge agrees with reviewers on 42 of 50 reports, or 84%. Inspect the eight disagreements for preference toward a particular writer.',
      ],
      [
        'Accuracy, precision and recall',
        'Component-level evaluation checks one task, such as flagging outdated reports. Accuracy counts all correct decisions. Precision asks how many flags are justified. Recall asks how many outdated reports were caught. Lowering the threshold may catch more errors while sending more good reports for review.',
        'Precision = hits ÷ flags    ·    Recall = hits ÷ actual issues',
        'Of 100 reports, 10 are outdated. Catching six with two false alarms gives 94% accuracy, 75% precision and 60% recall.',
      ],
      [
        'Tool results and the full trajectory',
        'Trajectory-level evaluation follows every action from the request to the final answer. Measure tool success and error rates per call, then check task success per request. Track calls, latency and cost per request too. Retries can improve completion while making the agent slower and more expensive.',
        'Task success = correct final reports ÷ requested reports',
        'With 19 of 20 calls successful, the error rate is 5%, yet only eight of 10 reports are correct. Each request averages two calls, $0.04 and three seconds.',
      ],
    ],
  },
]
