import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const DATA_DIR = path.resolve(process.cwd(), "data");
const HISTORICAL_GAMES_PATH = path.join(DATA_DIR, "historical-games.json");
const TRAINED_MODEL_PATH = path.join(DATA_DIR, "trained-model.json");

export const FEATURE_KEYS = [
  "offenseDiff",
  "defenseDiff",
  "paceDiff",
  "effectiveFgDiff",
  "reboundRateDiff",
  "turnoverRateDiff",
  "freeThrowRateDiff",
  "assistDiff",
  "reboundDiff",
  "defensiveActivityDiff",
  "turnoverCountDiff",
  "lastFiveMarginDiff",
  "lastFiveWinsDiff",
  "venueDiff",
  "injuryDiff",
  "headToHeadDiff",
  "starDiff",
  "restDiff",
  "backToBackDiff",
  "threeInFourDiff",
  "gamesLastSevenDiff",
  "minutesLoadDiff",
  "recentPointsForDiff",
  "recentPointsAgainstDiff",
  "recentTotalDiff",
  "scoringVolatilityDiff"
];

const DEFAULT_MODEL = {
  intercept: 0,
  weights: Object.fromEntries(FEATURE_KEYS.map((key) => [key, 0])),
  trainedAt: null,
  sampleSize: 0,
  accuracy: null
};

async function ensureDataDir() {
  await mkdir(DATA_DIR, { recursive: true });
}

async function readJsonFile(filePath, fallback) {
  try {
    const content = await readFile(filePath, "utf8");
    return JSON.parse(content);
  } catch {
    return fallback;
  }
}

async function writeJsonFile(filePath, value) {
  await ensureDataDir();
  await writeFile(filePath, JSON.stringify(value, null, 2));
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function dot(weights, features) {
  return FEATURE_KEYS.reduce((sum, key) => sum + (weights[key] ?? 0) * (features[key] ?? 0), 0);
}

function normalizeFeatures(rawFeatures) {
  return {
    offenseDiff: (rawFeatures.offenseDiff ?? 0) / 10,
    defenseDiff: (rawFeatures.defenseDiff ?? 0) / 10,
    paceDiff: (rawFeatures.paceDiff ?? 0) / 10,
    effectiveFgDiff: (rawFeatures.effectiveFgDiff ?? 0) / 8,
    reboundRateDiff: (rawFeatures.reboundRateDiff ?? 0) / 8,
    turnoverRateDiff: (rawFeatures.turnoverRateDiff ?? 0) / 5,
    freeThrowRateDiff: (rawFeatures.freeThrowRateDiff ?? 0) / 0.2,
    assistDiff: (rawFeatures.assistDiff ?? 0) / 8,
    reboundDiff: (rawFeatures.reboundDiff ?? 0) / 8,
    defensiveActivityDiff: (rawFeatures.defensiveActivityDiff ?? 0) / 6,
    turnoverCountDiff: (rawFeatures.turnoverCountDiff ?? 0) / 5,
    lastFiveMarginDiff: (rawFeatures.lastFiveMarginDiff ?? 0) / 15,
    lastFiveWinsDiff: (rawFeatures.lastFiveWinsDiff ?? 0) / 5,
    venueDiff: (rawFeatures.venueDiff ?? 0) / 0.5,
    injuryDiff: (rawFeatures.injuryDiff ?? 0) / 12,
    headToHeadDiff: (rawFeatures.headToHeadDiff ?? 0) / 5,
    starDiff: (rawFeatures.starDiff ?? 0) / 10,
    restDiff: (rawFeatures.restDiff ?? 0) / 5,
    backToBackDiff: rawFeatures.backToBackDiff ?? 0,
    threeInFourDiff: (rawFeatures.threeInFourDiff ?? 0) / 3,
    gamesLastSevenDiff: (rawFeatures.gamesLastSevenDiff ?? 0) / 5,
    minutesLoadDiff: (rawFeatures.minutesLoadDiff ?? 0) / 60,
    recentPointsForDiff: (rawFeatures.recentPointsForDiff ?? 0) / 15,
    recentPointsAgainstDiff: (rawFeatures.recentPointsAgainstDiff ?? 0) / 15,
    recentTotalDiff: (rawFeatures.recentTotalDiff ?? 0) / 25,
    scoringVolatilityDiff: (rawFeatures.scoringVolatilityDiff ?? 0) / 10
  };
}

function evaluateAccuracy(model, examples) {
  if (!examples.length) {
    return null;
  }

  let correct = 0;

  for (const example of examples) {
    const probability = predictHomeWinProbability(model, example.features);
    const prediction = probability >= 0.5 ? 1 : 0;
    if (prediction === example.homeWin) {
      correct += 1;
    }
  }

  return Number((correct / examples.length).toFixed(3));
}

export function predictHomeWinProbability(model, rawFeatures) {
  const features = normalizeFeatures(rawFeatures);
  return sigmoid((model.intercept ?? 0) + dot(model.weights ?? {}, features));
}

export async function loadHistoricalGames() {
  return readJsonFile(HISTORICAL_GAMES_PATH, []);
}

export async function appendHistoricalGame(example) {
  const games = await loadHistoricalGames();
  games.push(example);
  await writeJsonFile(HISTORICAL_GAMES_PATH, games);
  return games;
}

export async function loadTrainedModel() {
  return readJsonFile(TRAINED_MODEL_PATH, DEFAULT_MODEL);
}

export async function saveTrainedModel(model) {
  await writeJsonFile(TRAINED_MODEL_PATH, model);
}

export async function trainModel(examples, options = {}) {
  const learningRate = options.learningRate ?? 0.035;
  const epochs = options.epochs ?? 1200;
  const regularization = options.regularization ?? 0.003;
  const weights = { ...DEFAULT_MODEL.weights };
  let intercept = 0;

  for (let epoch = 0; epoch < epochs; epoch += 1) {
    for (const example of examples) {
      const features = normalizeFeatures(example.features);
      const prediction = sigmoid(intercept + dot(weights, features));
      const error = prediction - example.homeWin;

      intercept -= learningRate * error;

      for (const key of FEATURE_KEYS) {
        weights[key] -= learningRate * (error * (features[key] ?? 0) + regularization * (weights[key] ?? 0));
      }
    }
  }

  const model = {
    intercept: Number(intercept.toFixed(6)),
    weights: Object.fromEntries(
      FEATURE_KEYS.map((key) => [key, Number((weights[key] ?? 0).toFixed(6))])
    ),
    trainedAt: new Date().toISOString(),
    sampleSize: examples.length,
    accuracy: evaluateAccuracy({ intercept, weights }, examples)
  };

  await saveTrainedModel(model);
  return model;
}

export async function ensureTrainedModel() {
  const existing = await loadTrainedModel();
  if (existing?.trainedAt && existing?.sampleSize) {
    return existing;
  }

  const examples = await loadHistoricalGames();
  if (!examples.length) {
    return DEFAULT_MODEL;
  }

  return trainModel(examples);
}

export { HISTORICAL_GAMES_PATH, TRAINED_MODEL_PATH };
