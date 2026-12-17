// These functions mirror the Python forward pass. No server is required.
const vocab = bigram.vocab;

function recentSymbols(text, width) {
  const symbols = Array.from(text).filter(letter => vocab.includes(letter));
  return symbols.slice(-width).join("").padStart(width, "\n");
}

function linear(inputs, weights, bias) {
  const scores = bias.slice();
  for (let i = 0; i < inputs.length; i++) {
    for (let j = 0; j < scores.length; j++) {
      scores[j] += inputs[i] * weights[i][j];
    }
  }
  return scores;
}

function normalize(values) {
  const total = values.reduce((sum, value) => sum + value, 0);
  return values.map(value => value / total);
}

function mlpChances(text) {
  const windowText = recentSymbols(text, mlp.context);
  const inputs = [];
  for (const symbol of windowText) {
    inputs.push(...mlp.embeddings[vocab.indexOf(symbol)]);
  }
  const hidden = linear(inputs, mlp.hidden_weights, mlp.hidden_bias).map(Math.tanh);
  const scores = linear(hidden, mlp.output_weights, mlp.output_bias);
  const highest = Math.max(...scores);
  return normalize(scores.map(score => Math.exp(score - highest)));
}

const models = [{
  name: "ARYA-nano 1.5", stage: "Baby",
  description: "Arya now sees eight characters. Compare hell and ball, or see what she adds to chai.",
  score: mlp.score,
  chances: mlpChances
}, {
  name: "ARYA-nano 1.0", stage: "Baby",
  description: "Arya learned from mistakes using gradient descent. She still sees only the last character. Try hell and ball to compare.",
  score: neural.score,
  chances: text => neural.probabilities[vocab.indexOf(recentSymbols(text, 1))]
}, {
  name: "ARYA-nano 0.5", stage: "Baby",
  description: "Arya uses just the last character to guess what comes next. Try q or hell, then send the same prompt again.",
  score: bigram.score,
  chances: text => normalize(bigram.counts[vocab.indexOf(recentSymbols(text, 1))])
}, {
  name: "ARYA-nano 0.1", stage: "Newborn",
  description: "Arya ignores the prompt and picks from 73 symbols at random. Each one has the same chance.",
  score: Math.log(vocab.length),
  chances: () => Array(vocab.length).fill(1 / vocab.length)
}];

function sample(probabilities) {
  let ticket = Math.random();
  for (let i = 0; i < probabilities.length; i++) {
    ticket -= probabilities[i];
    if (ticket < 0) return vocab[i];
  }
  return vocab[vocab.length - 1];
}
