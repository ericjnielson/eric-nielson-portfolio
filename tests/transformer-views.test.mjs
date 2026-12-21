// Run from the portfolio root with node --test tests/transformer-views.test.mjs.
import assert from 'node:assert/strict';
import test from 'node:test';
import { forward, sample, tokenize, train, vocab } from '../static/transformer-model.mjs';
import { explain } from '../static/transformer-explanations.mjs';
import { scene } from '../static/transformer-scenes.mjs';
import foundations from '../static/llm-foundations.mjs';
import learning from '../static/llm-learning.mjs';
import systems from '../static/llm-systems.mjs';
import agents from '../static/llm-agents.mjs';
import { demos, groups, findTopics } from '../static/transformer-guide.mjs';

const lastFrame = [10, 36, 30, 4, 5, 4, 3, 3, 20];
const decimal = x => x.toFixed(3).replace('-', '−');
const percent = x => (100 * x).toFixed(1) + '%';
const contains = (text, value) => assert.ok(text.includes(value), 'Missing ' + value);

test('guide search recognizes technical names and common abbreviations', () => {
  const names = 'BPE Unigram ANN LSH QKV MHA GQA MQA RoPE FFN BERT CLS T5 BOS GPT MoE PEFT LoRA SFT RLHF DPO CoT OPD RL REINFORCE PPO GRPO DAPO KL ReAct RAG ROUGE LaaJ ARM dLLM';
  for(const term of [...names.split(' '), 'flash attention', 'paged attention', 'fine-tuning', 'context rot']){
    assert.ok(findTopics(term).flat().length, term);
  }
  assert.equal(findTopics('RAG').flat().length, 1);
  assert.equal(findTopics('no such entry').flat().length, 0);
  assert.equal(findTopics('').flat().length, 57);
});

test('all nine guide experiments render at every slider setting', () => {
  assert.equal(demos.length, 9);
  assert.equal(demos.length, groups.length);
  for(const [name, min, max, step, initial, render] of demos){
    assert.ok(initial >= min && initial <= max && step > 0, name);
    for(let i=0; i<=Math.round((max-min)/step); i++){
      const result = render(min + i*step);
      assert.equal(result.length, 4);
      assert.doesNotMatch(result.join(' '), /NaN|Infinity|undefined/);
    }
  }
});

function state(noun) {
  const { ids, stages } = tokenize(noun);
  const f = forward(ids);
  const second = forward([...ids, f.greedy.at(-1)]);
  const third = forward([...second.ids, second.greedy.at(-1)]);
  return {
    noun, stages, f, second, third, head: 0, coord: 0, focus: f.greedy[2],
    mode: 'greedy', angle: 0.65, elevation: 0.42, target: 4, rate: 0.15,
    training: train(f, 4, 0.15),
  };
}

// Verify every intermediate frame, including the rewind state and the last frame.
function render(model, step, options = {}) {
  const current = { ...model, step, ...options };
  const stop = step === 7 && current.mode === 'sample' ? 2 : lastFrame[step];
  const info = explain(current);
  for (const key of ['title', 'intuition', 'math', 'calculation', 'handoff']) {
    assert.ok(info[key].trim());
    assert.doesNotMatch(info[key], /NaN|Infinity|undefined|<end>/);
  }
  assert.match(info.math, /<code>.+<\/code>/);
  assert.match(info.calculation, /<code>.*\d.*<\/code>/);
  let graph, caption;
  for (let frame = 0; frame <= stop; frame++) {
    [graph, caption] = scene({ ...current, frame });
    assert.doesNotMatch(graph + caption, /NaN|Infinity|undefined|<end>/);
    assert.ok(caption.trim());
    if (step === 6) {
      assert.equal(graph.match(/data-focus=/g).length, vocab.length);
      assert.equal(graph.match(/aria-pressed="true"/g).length, 1);
    } else {
      assert.match(graph, /^<svg [^>]*role="img"[^>]*aria-label="[^"]+"/);
      assert.ok(graph.endsWith('</svg>'));
    }
  }
  return { graph, caption, ...info };
}

for (const noun of ['team', 'fans']) {
  const model = state(noun);
  const { f } = model;

  test(noun + ' token IDs, embeddings and rotated pairs match their calculations', () => {
    const tokens = render(model, 0);
    contains(tokens.graph, '_' + noun);
    contains(tokens.calculation, '[' + f.ids.join(', ') + ']');
    const embedding = render(model, 1);
    contains(embedding.caption, '[' + f.X[1].join(', ') + ']');
    contains(embedding.calculation, decimal(f.N[1][0]));
    const position = render(model, 2);
    for (const pair of [f.QR[2], f.KR[1]]) {
      const projected = pair.slice(0, 2).map(decimal).join(', ');
      contains(position.graph.replaceAll('-', '−'), projected);
      contains(position.calculation, projected);
    }
  });

  test(noun + ' attention, mixing and gating follow the selected features', () => {
    for (const head of [0, 1]) {
      const view = render(model, 3, { head });
      const share = f.heads[head].weights[2][1];
      contains(view.graph, percent(share));
      contains(view.calculation, decimal(share * f.V[1][2 * head]));
      contains(view.caption, decimal(f.heads[head].context[2][0]));
    }
    for (const coord of [0, 1, 2, 3]) {
      const view = render(model, 4, { coord });
      contains(view.graph, 'Weight ' + (coord + 1));
      contains(view.graph, decimal(f.R[2][coord]));
      contains(view.calculation, decimal(f.O[2][coord]));
    }
    const network = render(model, 5);
    contains(network.graph, decimal(f.Z[2][0]));
    contains(network.calculation, decimal(f.F[2][0]));
  });

  test(noun + ' softmax changes the inspected candidate and greedy decoding stops', () => {
    for (const focus of vocab.keys()) {
      const view = render(model, 6, { focus });
      contains(view.graph, 'data-focus="' + focus + '" aria-pressed="true"');
      contains(view.calculation, decimal(f.logits[2][focus]));
      contains(view.calculation, percent(f.probs[2][focus]));
    }
    const view = render(model, 7);
    contains(view.graph, noun === 'team' ? 'The team will win.' : 'The fans will cheer.');
    const path = f.probs[2][f.greedy[2]] * model.second.probs[3][7] * model.third.probs[4][8];
    contains(view.caption, percent(path));
    contains(view.calculation, percent(path));
  });

  test(noun + ' sampling respects the selected interval and the filtered share', () => {
    for (const [temp, k, topP, draw] of [[1, 9, 0.9, 0.68], [0.1, 1, 0.1, 0], [3, 9, 1, 0.9999]]) {
      const pick = sample(f.logits[2], temp, k, topP, draw);
      const view = render(model, 7, { mode: 'sample', sample: pick, temp, k, topP, draw });
      const word = pick.id === 8 ? 'end' : vocab[pick.id].trim();
      contains(view.graph.replace(/\s+/g, ' '), 'Selected ' + word);
      contains(view.calculation, draw.toFixed(4) + ' → ' + word);
      contains(view.calculation, percent(pick.probs[pick.id]));
    }
  });

  test(noun + ' training curve and example agree for every target, including zero rate', () => {
    for (const target of [4, 5, 6]) {
      for (const rate of [0, 0.15, 1]) {
        const training = train(f, target, rate);
        const view = render(model, 8, { target, rate, training });
        contains(view.graph, 'P(' + vocab[target].trim() + ')');
        contains(view.graph, decimal(training.afterLoss));
        contains(view.caption, percent(training.probs[target]));
        contains(view.calculation, decimal(training.weights[target][0]));
        contains(view.calculation, decimal(training.afterLoss));
      }
    }
  });
}

test('each guide group links to a simulator stage and has four plain-text fields per topic', () => {
  const titles = new Set();
  for (const section of [foundations, learning, systems, agents]) {
    assert.ok(Array.isArray(section) && section.length > 0);
    for (const { title, intro, step, topics } of section) {
      assert.ok(!titles.has(title), title);
      titles.add(title);
      assert.ok(Number.isInteger(step) && step >= 0 && step < lastFrame.length);
      assert.ok(Array.isArray(topics) && topics.length > 0);
      for (const topic of topics) {
        assert.ok(Array.isArray(topic));
        assert.equal(topic.length, 4);
        for (const field of [title, intro, ...topic]) {
          assert.equal(typeof field, 'string');
          assert.ok(field.trim());
          assert.doesNotMatch(field, /<\/?[a-z][^>]*>/i);
        }
      }
    }
  }
});
