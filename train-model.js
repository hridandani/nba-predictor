import { loadHistoricalGames, trainModel, TRAINED_MODEL_PATH } from "./src/ml.js";

const games = await loadHistoricalGames();

if (!games.length) {
  console.log("No historical games found to train on.");
  process.exit(0);
}

const model = await trainModel(games);

console.log("Model trained.");
console.log(`Samples: ${model.sampleSize}`);
console.log(`Accuracy: ${model.accuracy}`);
console.log(`Saved to: ${TRAINED_MODEL_PATH}`);
