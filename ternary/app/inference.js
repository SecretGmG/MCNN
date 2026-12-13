export async function loadModel(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  const model = await response.json();
  if (model.format !== "mcnn.portable.v1" || !model.layers?.length)
    throw new Error("Invalid model file");
  let width = model.input_size;
  for (const layer of model.layers) {
    if (
      !layer.weights.length ||
      layer.weights.length !== layer.thresholds.length ||
      layer.weights.some((row) => row.length !== width)
    )
      throw new Error("Invalid layer dimensions");
    width = layer.weights.length;
  }
  return model;
}

export function infer(model, input) {
  if (input.length !== model.input_size) throw new Error("Input size mismatch");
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
