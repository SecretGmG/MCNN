export async function loadModel(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.json();
}

export function infer(model, input) {
  let values = input;
  for (const layer of model.layers) {
    const next = new Array(layer.weights.length);
    for (let output = 0; output < layer.weights.length; output += 1) {
      const weights = layer.weights[output];
      let sum = 0;
      for (let inputIndex = 0; inputIndex < values.length; inputIndex += 1) {
        sum += weights[inputIndex] * values[inputIndex];
      }
      let activation = 0;
      for (const threshold of layer.thresholds[output]) {
        if (sum > threshold) activation += 1;
      }
      next[output] = activation;
    }
    values = next;
  }
  return values;
}
