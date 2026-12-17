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
  name: "ARYA-nano 1.5", stage: "Baby", width: mlp.context,
  description: "Arya now sees eight characters. Compare hell and ball, or see what she adds to chai.",
  score: mlp.score,
  chances: mlpChances
}, {
  name: "ARYA-nano 1.0", stage: "Baby", width: 1,
  description: "Arya learns from mistakes using gradient descent. Only the final character affects her guess.",
  score: neural.score,
  chances: text => neural.probabilities[vocab.indexOf(recentSymbols(text, 1))]
}, {
  name: "ARYA-nano 0.5", stage: "Baby", width: 1,
  description: "Arya counts pairs of characters. Try q to see which letter usually follows it.",
  score: bigram.score,
  chances: text => normalize(bigram.counts[vocab.indexOf(recentSymbols(text, 1))])
}, {
  name: "ARYA-nano 0.1", stage: "Newborn", width: 0,
  description: "Arya ignores the prompt. All 73 characters have an equal chance.",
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
