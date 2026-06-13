import { extractPdfTokens } from "./pdf.js";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import path from "node:path";
import {
  HISTORICAL_GAMES_PATH,
  TRAINED_MODEL_PATH,
  appendHistoricalGame,
  ensureTrainedModel,
  loadHistoricalGames,
  loadTrainedModel,
  predictHomeWinProbability,
  trainModel
} from "./ml.js";

const SEASON_CONTEXT_DATE = "2026-05-18";
const SCHEDULE_SOURCE = "https://www.nba.com/news/2026-nba-playoffs-schedule";
const INJURY_REPORT_PAGE = "https://official.nba.com/nba-injury-report-2025-26-season/";
const LEAGUE_AVG_OFF_RTG = 115;
const ML_PYTHON_BIN = process.env.ML_PYTHON_BIN || path.resolve(process.cwd(), ".venv-ml/bin/python");

const TEAM_PROFILES = {
  OKC: {
    code: "OKC",
    name: "Oklahoma City Thunder",
    aliases: ["oklahoma city", "okc", "thunder"],
    conference: "West",
    seed: 1,
    offense: 119.4,
    defense: 111.2,
    pace: 100.3,
    efg: 57.4,
    reboundRate: 49.8,
    turnoverRate: 11.8,
    homeWinPct: 0.805,
    awayWinPct: 0.659,
    recentMargin: 10.8,
    lastTenWins: 8,
    homeRecord: "33-8",
    awayRecord: "27-14",
    recentGames: [
      { opponent: "DEN", result: "W", margin: 8 },
      { opponent: "MIN", result: "W", margin: 5 },
      { opponent: "LAL", result: "W", margin: 11 },
      { opponent: "PHX", result: "L", margin: -6 },
      { opponent: "DAL", result: "W", margin: 12 }
    ],
    starPlayers: [
      { name: "Shai Gilgeous-Alexander", points: 31.4, rebounds: 5.5, assists: 6.6 },
      { name: "Jalen Williams", points: 21.2, rebounds: 5.1, assists: 4.8 }
    ],
    players: {
      "Gilgeous-Alexander, Shai": 9.8,
      "Williams, Jalen": 7.1,
      "Holmgren, Chet": 7.0,
      "Hartenstein, Isaiah": 5.2,
      "Dort, Luguentz": 4.8,
      "Caruso, Alex": 4.2,
      "Sorber, Thomas": 1.2
    }
  },
  SAS: {
    code: "SAS",
    name: "San Antonio Spurs",
    aliases: ["san antonio", "spurs", "sas"],
    conference: "West",
    seed: 2,
    offense: 116.8,
    defense: 111.0,
    pace: 99.1,
    efg: 56.1,
    reboundRate: 50.7,
    turnoverRate: 12.9,
    homeWinPct: 0.732,
    awayWinPct: 0.634,
    recentMargin: 8.6,
    lastTenWins: 7,
    homeRecord: "30-11",
    awayRecord: "26-15",
    recentGames: [
      { opponent: "MIN", result: "W", margin: 30 },
      { opponent: "MIN", result: "W", margin: 17 },
      { opponent: "MIN", result: "L", margin: -5 },
      { opponent: "POR", result: "W", margin: 19 },
      { opponent: "POR", result: "W", margin: 11 }
    ],
    starPlayers: [
      { name: "Victor Wembanyama", points: 27.8, rebounds: 11.4, assists: 4.7 },
      { name: "De'Aaron Fox", points: 24.9, rebounds: 4.2, assists: 6.3 }
    ],
    players: {
      "Wembanyama, Victor": 10.0,
      "Fox, De'Aaron": 8.1,
      "Vassell, Devin": 5.4,
      "Castle, Stephon": 4.6,
      "Sochan, Jeremy": 4.2,
      "Kornet, Luke": 1.5
    }
  },
  CLE: {
    code: "CLE",
    name: "Cleveland Cavaliers",
    aliases: ["cleveland", "cavs", "cavaliers", "cle"],
    conference: "East",
    seed: 4,
    offense: 116.2,
    defense: 111.1,
    pace: 96.5,
    efg: 55.8,
    reboundRate: 51.0,
    turnoverRate: 12.2,
    homeWinPct: 0.707,
    awayWinPct: 0.573,
    recentMargin: 5.9,
    lastTenWins: 6,
    homeRecord: "29-12",
    awayRecord: "22-19",
    recentGames: [
      { opponent: "DET", result: "W", margin: 31 },
      { opponent: "DET", result: "L", margin: -21 },
      { opponent: "DET", result: "W", margin: 4 },
      { opponent: "DET", result: "W", margin: 9 },
      { opponent: "DET", result: "L", margin: -5 }
    ],
    starPlayers: [
      { name: "Donovan Mitchell", points: 28.6, rebounds: 5.2, assists: 6.1 },
      { name: "Evan Mobley", points: 19.8, rebounds: 10.1, assists: 3.3 }
    ],
    players: {
      "Mitchell, Donovan": 9.4,
      "Mobley, Evan": 7.5,
      "Garland, Darius": 6.8,
      "Allen, Jarrett": 6.4,
      "Hunter, De'Andre": 4.4
    }
  },
  NYK: {
    code: "NYK",
    name: "New York Knicks",
    aliases: ["new york", "knicks", "ny", "nyk"],
    conference: "East",
    seed: 3,
    offense: 117.1,
    defense: 112.0,
    pace: 95.9,
    efg: 55.5,
    reboundRate: 52.5,
    turnoverRate: 11.9,
    homeWinPct: 0.756,
    awayWinPct: 0.585,
    recentMargin: 7.4,
    lastTenWins: 7,
    homeRecord: "31-10",
    awayRecord: "24-17",
    recentGames: [
      { opponent: "PHI", result: "W", margin: 30 },
      { opponent: "PHI", result: "W", margin: 16 },
      { opponent: "PHI", result: "W", margin: 14 },
      { opponent: "ATL", result: "W", margin: 29 },
      { opponent: "ATL", result: "L", margin: -1 }
    ],
    starPlayers: [
      { name: "Jalen Brunson", points: 29.1, rebounds: 3.8, assists: 7.0 },
      { name: "Karl-Anthony Towns", points: 24.4, rebounds: 10.2, assists: 3.5 }
    ],
    players: {
      "Brunson, Jalen": 9.5,
      "Towns, Karl-Anthony": 8.4,
      "Anunoby, OG": 6.0,
      "Hart, Josh": 5.7,
      "Bridges, Mikal": 5.6
    }
  },
  LAL: {
    code: "LAL",
    name: "Los Angeles Lakers",
    aliases: ["lakers", "la lakers", "los angeles lakers", "lal"],
    conference: "West",
    seed: 4,
    offense: 116.0,
    defense: 114.5,
    pace: 98.2,
    efg: 55.0,
    reboundRate: 50.3,
    turnoverRate: 13.2,
    homeWinPct: 0.671,
    awayWinPct: 0.524,
    recentMargin: 2.8,
    lastTenWins: 6,
    homeRecord: "27-14",
    awayRecord: "21-20",
    recentGames: [
      { opponent: "HOU", result: "W", margin: 20 },
      { opponent: "HOU", result: "L", margin: -6 },
      { opponent: "HOU", result: "L", margin: -6 },
      { opponent: "OKC", result: "L", margin: -5 },
      { opponent: "OKC", result: "L", margin: -18 }
    ],
    starPlayers: [
      { name: "Luka Doncic", points: 31.0, rebounds: 8.4, assists: 8.9 },
      { name: "LeBron James", points: 25.7, rebounds: 7.3, assists: 8.1 }
    ],
    players: {
      "James, LeBron": 8.7,
      "Doncic, Luka": 9.6,
      "Reaves, Austin": 6.2,
      "Hachimura, Rui": 4.1
    }
  },
  GSW: {
    code: "GSW",
    name: "Golden State Warriors",
    aliases: ["warriors", "golden state", "gs", "gsw"],
    conference: "West",
    seed: 10,
    offense: 117.1,
    defense: 115.2,
    pace: 100.7,
    efg: 55.9,
    reboundRate: 50.0,
    turnoverRate: 13.8,
    homeWinPct: 0.634,
    awayWinPct: 0.488,
    recentMargin: 1.4,
    lastTenWins: 5,
    homeRecord: "26-15",
    awayRecord: "20-21",
    recentGames: [
      { opponent: "PHX", result: "L", margin: -15 },
      { opponent: "LAC", result: "W", margin: 5 },
      { opponent: "LAL", result: "W", margin: 5 },
      { opponent: "POR", result: "L", margin: -4 },
      { opponent: "MEM", result: "W", margin: 16 }
    ],
    starPlayers: [
      { name: "Stephen Curry", points: 28.3, rebounds: 4.5, assists: 6.1 },
      { name: "Jimmy Butler", points: 22.8, rebounds: 6.0, assists: 5.4 }
    ],
    players: {
      "Curry, Stephen": 9.4,
      "Butler, Jimmy": 7.3,
      "Green, Draymond": 5.5,
      "Podziemski, Brandin": 3.9
    }
  }
};

const HEAD_TO_HEAD = {
  "CLE-NYK": { CLE: 1, NYK: 3 },
  "OKC-SAS": { OKC: 2, SAS: 2 },
  "GSW-LAL": { GSW: 1, LAL: 3 }
};

const REMAINING_GAMES = [
  { date: "2026-05-18", timeEt: "8:30 PM ET", away: "SAS", home: "OKC", label: "West Finals Game 1", ifNecessary: false, restDays: { SAS: 2, OKC: 5 } },
  { date: "2026-05-19", timeEt: "8:00 PM ET", away: "CLE", home: "NYK", label: "East Finals Game 1", ifNecessary: false, restDays: { CLE: 3, NYK: 6 } },
  { date: "2026-05-20", timeEt: "8:30 PM ET", away: "SAS", home: "OKC", label: "West Finals Game 2", ifNecessary: false, restDays: { SAS: 1, OKC: 1 } },
  { date: "2026-05-21", timeEt: "8:00 PM ET", away: "CLE", home: "NYK", label: "East Finals Game 2", ifNecessary: false, restDays: { CLE: 1, NYK: 1 } },
  { date: "2026-05-22", timeEt: "8:30 PM ET", away: "OKC", home: "SAS", label: "West Finals Game 3", ifNecessary: false, restDays: { OKC: 1, SAS: 1 } },
  { date: "2026-05-23", timeEt: "8:00 PM ET", away: "NYK", home: "CLE", label: "East Finals Game 3", ifNecessary: false, restDays: { NYK: 1, CLE: 1 } },
  { date: "2026-05-24", timeEt: "8:00 PM ET", away: "OKC", home: "SAS", label: "West Finals Game 4", ifNecessary: false, restDays: { OKC: 1, SAS: 1 } },
  { date: "2026-05-25", timeEt: "8:00 PM ET", away: "NYK", home: "CLE", label: "East Finals Game 4", ifNecessary: false, restDays: { NYK: 1, CLE: 1 } },
  { date: "2026-05-26", timeEt: "8:30 PM ET", away: "SAS", home: "OKC", label: "West Finals Game 5", ifNecessary: true, restDays: { SAS: 1, OKC: 1 } },
  { date: "2026-05-27", timeEt: "8:00 PM ET", away: "CLE", home: "NYK", label: "East Finals Game 5", ifNecessary: true, restDays: { CLE: 1, NYK: 1 } },
  { date: "2026-05-28", timeEt: "8:30 PM ET", away: "OKC", home: "SAS", label: "West Finals Game 6", ifNecessary: true, restDays: { OKC: 1, SAS: 1 } },
  { date: "2026-05-29", timeEt: "8:00 PM ET", away: "NYK", home: "CLE", label: "East Finals Game 6", ifNecessary: true, restDays: { NYK: 1, CLE: 1 } },
  { date: "2026-05-30", timeEt: "8:00 PM ET", away: "SAS", home: "OKC", label: "West Finals Game 7", ifNecessary: true, restDays: { SAS: 1, OKC: 1 } },
  { date: "2026-05-31", timeEt: "8:00 PM ET", away: "CLE", home: "NYK", label: "East Finals Game 7", ifNecessary: true, restDays: { CLE: 1, NYK: 1 } },
  { date: "2026-06-03", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 1", ifNecessary: false },
  { date: "2026-06-05", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 2", ifNecessary: false },
  { date: "2026-06-08", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 3", ifNecessary: false },
  { date: "2026-06-10", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 4", ifNecessary: false },
  { date: "2026-06-13", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 5", ifNecessary: true },
  { date: "2026-06-16", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 6", ifNecessary: true },
  { date: "2026-06-19", timeEt: "8:30 PM ET", away: null, home: null, label: "NBA Finals Game 7", ifNecessary: true }
];

const STATUS_WEIGHT = {
  Out: 1,
  Doubtful: 0.75,
  Questionable: 0.45,
  Probable: 0.15
};

const DATA_DIR = path.resolve(process.cwd(), "data");
const PREDICTION_HISTORY_PATH = path.join(DATA_DIR, "prediction-history.json");

const COMMAND_HELP = [
  "NBA Game Predictor",
  "",
  "Use one of these:",
  "/today",
  "/model",
  "/predict spurs vs thunder",
  "then reply with a date like 5/18/2026",
  "/result spurs 108 vs thunder 114",
  "/warriors vs lakers",
  "knicks vs cavaliers",
  "",
  "The schedule snapshot is based on the official NBA playoffs page updated May 18, 2026.",
  "Game-day injuries come from the official NBA injury report."
].join("\n");

function cleanTeamKey(input) {
  return input
    .toLowerCase()
    .replace(/^\/+/, "")
    .replace(/@[\w_]+$/, "")
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeDateInput(input) {
  const match = input.trim().match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})$/);

  if (!match) {
    return null;
  }

  const month = match[1].padStart(2, "0");
  const day = match[2].padStart(2, "0");
  const year = match[3];
  return `${year}-${month}-${day}`;
}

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

async function loadPredictionHistory() {
  return readJsonFile(PREDICTION_HISTORY_PATH, []);
}

async function savePrediction(prediction) {
  const history = await loadPredictionHistory();
  const filtered = history.filter((entry) => entry.gameKey !== prediction.gameKey);
  filtered.push(prediction);
  await writeJsonFile(PREDICTION_HISTORY_PATH, filtered);
}

async function updateModelFromResult(result) {
  const history = await loadPredictionHistory();
  const matchingPrediction = history.find((entry) => entry.gameKey === result.gameKey);

  if (!matchingPrediction) {
    return { ok: false, message: "No stored prediction found for that game." };
  }

  const actualWinner = result.homeScore > result.awayScore ? matchingPrediction.homeTeamCode : matchingPrediction.awayTeamCode;
  const predictedWinner = matchingPrediction.predictedWinnerCode;
  const correct = actualWinner === predictedWinner;
  await appendHistoricalGame({
    id: `learned-${matchingPrediction.gameKey}`,
    awayTeam: matchingPrediction.awayTeamCode,
    homeTeam: matchingPrediction.homeTeamCode,
    homeWin: result.homeScore > result.awayScore ? 1 : 0,
    actualAwayScore: result.awayScore,
    actualHomeScore: result.homeScore,
    features: matchingPrediction.features
  });
  const allExamples = await loadHistoricalGames();
  const trainedModel = await trainModel(allExamples);

  const updatedHistory = history.map((entry) =>
    entry.gameKey === result.gameKey
      ? {
          ...entry,
          actualWinnerCode: actualWinner,
          actualHomeScore: result.homeScore,
          actualAwayScore: result.awayScore,
          learnedAt: new Date().toISOString(),
          wasCorrect: correct
        }
      : entry
  );

  await writeJsonFile(PREDICTION_HISTORY_PATH, updatedHistory);

  return {
    ok: true,
    correct,
    predictedWinner,
    actualWinner,
    trainedModel
  };
}

function resolveTeam(input) {
  const cleaned = cleanTeamKey(input);

  for (const team of Object.values(TEAM_PROFILES)) {
    if (team.aliases.includes(cleaned) || team.name.toLowerCase() === cleaned) {
      return team;
    }
  }

  return null;
}

function parseMatchupRequest(text) {
  const trimmed = text.trim();

  if (/^\/(?:start|help)(?:@\w+)?$/i.test(trimmed)) {
    return { type: "help" };
  }

  if (/^\/today(?:@\w+)?$/i.test(trimmed)) {
    return { type: "today" };
  }

  if (/^\/model(?:@\w+)?$/i.test(trimmed)) {
    return { type: "model" };
  }

  const resultMatch = trimmed.match(
    /^\/result(?:@\w+)?\s+(.+?)\s+(\d+)\s+(?:vs|v|at)\.?\s+(.+?)\s+(\d+)$/i
  );

  if (resultMatch) {
    const left = resolveTeam(resultMatch[1]);
    const right = resolveTeam(resultMatch[3]);

    if (!left || !right) {
      return { type: "unknown-team" };
    }

    return {
      type: "result",
      leftTeam: left,
      leftScore: Number(resultMatch[2]),
      rightTeam: right,
      rightScore: Number(resultMatch[4])
    };
  }

  const body = trimmed.replace(/^\/predict(?:@\w+)?\s+/i, "").replace(/^\/+/, "");
  const matchup = body.match(/^(.+?)\s+(?:vs|v|at)\.?\s+(.+)$/i);

  if (!matchup) {
    return null;
  }

  const left = resolveTeam(matchup[1]);
  const right = resolveTeam(matchup[2]);

  if (!left || !right) {
    return { type: "unknown-team" };
  }

  if (left.code === right.code) {
    return { type: "same-team" };
  }

  return { type: "matchup", awayHint: left, homeHint: right };
}

export function parsePredictMatchup(text) {
  const parsed = parseMatchupRequest(text);
  return parsed?.type === "matchup" ? parsed : null;
}

export function parseUserDate(text) {
  return normalizeDateInput(text);
}

function getRemainingGamesText() {
  const datedGames = REMAINING_GAMES.filter((game) => game.away && game.home);

  return [
    "Remaining scheduled games snapshot",
    "",
    ...datedGames.map((game) => {
      const away = TEAM_PROFILES[game.away].name;
      const home = TEAM_PROFILES[game.home].name;
      const note = game.ifNecessary ? " (if necessary)" : "";
      return `${game.date}: ${away} at ${home} - ${game.label}, ${game.timeEt}${note}`;
    }),
    "",
    "NBA Finals dates are also seeded, but the finalists are still TBD in this snapshot.",
    `Source: ${SCHEDULE_SOURCE}`
  ].join("\n");
}

function findScheduledGame(teamA, teamB) {
  return REMAINING_GAMES.find((game) => {
    if (!game.away || !game.home) {
      return false;
    }

    return (
      (game.away === teamA.code && game.home === teamB.code) ||
      (game.away === teamB.code && game.home === teamA.code)
    );
  });
}

function findScheduledGameByDate(teamA, teamB, normalizedDate) {
  return REMAINING_GAMES.find((game) => {
    if (!game.away || !game.home || game.date !== normalizedDate) {
      return false;
    }

    return (
      (game.away === teamA.code && game.home === teamB.code) ||
      (game.away === teamB.code && game.home === teamA.code)
    );
  });
}

function computeBaseStrength(team, isHome, weights) {
  return (
    team.offense * (weights.offenseWeight ?? 0.33) +
    (125 - team.defense) * (weights.defenseWeight ?? 0.31) +
    team.pace * (weights.paceWeight ?? 0.06) +
    team.efg * 0.14 +
    team.reboundRate * 0.08 +
    (100 - team.turnoverRate * 3.2) * 0.08 +
    (isHome ? team.homeWinPct : team.awayWinPct) * (weights.venueWeight ?? 12)
  );
}

function recentFormLabel(team) {
  const lastFiveWins = team.recentGames.filter((game) => game.result === "W").length;
  const lastFiveMargin = average(team.recentGames.map((game) => game.margin));
  return `${lastFiveWins}-${team.recentGames.length - lastFiveWins} in last 5, ${lastFiveMargin >= 0 ? "+" : ""}${lastFiveMargin.toFixed(1)} average margin`;
}

function buildHeadlineIdea(prediction) {
  const confidence = Number(prediction.winnerProbability);
  const awayScore = prediction.score.away;
  const homeScore = prediction.score.home;
  const spread = Math.abs(homeScore - awayScore);
  const paceWord = spread >= 10 ? "pull away from" : spread >= 6 ? "hold off" : "edge";
  const dominantWord = confidence >= 64 ? "take control against" : confidence >= 57 ? "handle" : "slip past";
  const scoreboardWord = confidence >= 64 ? "in strong model call" : "in close projection";
  const templates = [
    `${prediction.winner.name} ${paceWord} ${prediction.loser.name} in model projection`,
    `Model likes ${prediction.winner.name} over ${prediction.loser.name} by ${spread}`,
    `${prediction.winner.name} projected to ${dominantWord} ${prediction.loser.name}`,
    `${prediction.winner.name} forecast to beat ${prediction.loser.name} ${scoreboardWord}`,
    `${prediction.winner.name} emerge as model favorite against ${prediction.loser.name}`,
    `Projection points to ${prediction.winner.name} over ${prediction.loser.name}`,
    `${prediction.winner.name} line up as the pick vs. ${prediction.loser.name}`,
    `Why the model has ${prediction.winner.name} beating ${prediction.loser.name}`,
    `${prediction.winner.name} get the analytical edge over ${prediction.loser.name}`,
    `${prediction.loser.name} face uphill projection against ${prediction.winner.name}`,
    `${prediction.winner.name} hold the stronger outlook versus ${prediction.loser.name}`,
    `Model projection: ${prediction.winner.name} top ${prediction.loser.name} ${homeScore}-${awayScore}`,
    `${prediction.winner.name} carry the numbers into showdown with ${prediction.loser.name}`,
    `${prediction.winner.name} set up as the smarter pick against ${prediction.loser.name}`,
    `${prediction.winner.name} own the projection edge in clash with ${prediction.loser.name}`
  ];
  const seed = `${prediction.winner.code}-${prediction.loser.code}-${homeScore}-${awayScore}-${Math.round(confidence)}`;
  const hash = Array.from(seed).reduce((total, char) => total + char.charCodeAt(0), 0);
  return templates[hash % templates.length];
}

function formatRoundLabel(label) {
  return label
    .replace("East Finals", "Eastern Conference Finals")
    .replace("West Finals", "Western Conference Finals");
}

function formatDateForTelegram(isoDate) {
  const [year, month, day] = isoDate.split("-");
  return `${Number(month)}/${Number(day)}/${year}`;
}

function formatEtToPst(timeEt) {
  const match = timeEt.match(/^(\d{1,2}):(\d{2})\s(AM|PM)\sET$/);
  if (!match) {
    return timeEt;
  }

  let hour = Number(match[1]);
  const minute = match[2];
  const meridiem = match[3];

  if (meridiem === "PM" && hour !== 12) {
    hour += 12;
  }
  if (meridiem === "AM" && hour === 12) {
    hour = 0;
  }

  hour = (hour - 3 + 24) % 24;
  const pstMeridiem = hour >= 12 ? "PM" : "AM";
  const pstHour = hour % 12 === 0 ? 12 : hour % 12;
  return `${pstHour}:${minute} ${pstMeridiem} PST`;
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function lastFiveMargin(team) {
  return average(team.recentGames.map((game) => game.margin));
}

function lastFiveWins(team) {
  return team.recentGames.filter((game) => game.result === "W").length;
}

function starImpactScore(team) {
  return average(
    team.starPlayers.map((player) => player.points * 0.58 + player.rebounds * 0.17 + player.assists * 0.25)
  );
}

function canonicalizePlayerName(name) {
  return name
    .normalize("NFKD")
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/\./g, "")
    .replace(/\b(jr|sr|ii|iii|iv)\b/gi, "")
    .replace(/[^a-zA-Z'\s,()-]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
}

function buildPlayerImpactLookup(team) {
  const lookup = new Map();

  for (const [rawName, impact] of Object.entries(team.players ?? {})) {
    const canonical = canonicalizePlayerName(rawName);
    lookup.set(canonical, impact);

    if (rawName.includes(",")) {
      const [last, first] = rawName.split(",").map((part) => part.trim());
      lookup.set(canonicalizePlayerName(`${first} ${last}`), impact);
    }
  }

  for (const player of team.starPlayers ?? []) {
    const canonical = canonicalizePlayerName(player.name);
    const starImpact = player.points * 0.34 + player.rebounds * 0.12 + player.assists * 0.18;
    lookup.set(canonical, Math.max(lookup.get(canonical) ?? 0, starImpact));
  }

  return lookup;
}

function resolvePlayerImpact(team, rawName) {
  const lookup = buildPlayerImpactLookup(team);
  const canonical = canonicalizePlayerName(rawName);
  return lookup.get(canonical) ?? 1.8;
}

function adjustedStarImpactScore(team, injuryEntries) {
  const unavailablePlayers = new Set(
    (injuryEntries?.players ?? [])
      .filter((player) => ["Out", "Doubtful", "Questionable"].includes(player.status))
      .map((player) => canonicalizePlayerName(player.name))
  );

  const adjustedStars = (team.starPlayers ?? []).map((player) => {
    const canonical = canonicalizePlayerName(player.name);
    const baseline = player.points * 0.58 + player.rebounds * 0.17 + player.assists * 0.25;

    if (!unavailablePlayers.has(canonical)) {
      return baseline;
    }

    return baseline * 0.35;
  });

  return adjustedStars.length ? average(adjustedStars) : starImpactScore(team);
}

function headToHeadRecord(teamA, teamB) {
  const key = [teamA.code, teamB.code].sort().join("-");
  const matchup = HEAD_TO_HEAD[key];

  if (!matchup) {
    return {
      teamAWins: 0,
      teamBWins: 0,
      edgeForTeamA: 0,
      summary: "No seeded head-to-head sample"
    };
  }

  const teamAWins = matchup[teamA.code] ?? 0;
  const teamBWins = matchup[teamB.code] ?? 0;

  return {
    teamAWins,
    teamBWins,
    edgeForTeamA: teamAWins - teamBWins,
    summary: `${teamA.name} ${teamAWins}-${teamBWins} vs ${teamB.name}`
  };
}

function restDaysForTeam(game, teamCode) {
  return game?.restDays?.[teamCode] ?? 1;
}

function computeInjuryPenalty(team, injuryEntries) {
  if (!injuryEntries?.players?.length) {
    return 0;
  }

  const starNames = new Set((team.starPlayers ?? []).map((player) => canonicalizePlayerName(player.name)));

  return injuryEntries.players.reduce((total, player) => {
    const playerImpact = resolvePlayerImpact(team, player.name);
    const statusWeight = STATUS_WEIGHT[player.status] ?? 0;
    const starBoost = starNames.has(canonicalizePlayerName(player.name)) ? 1.8 : 1;
    return total + playerImpact * statusWeight * starBoost;
  }, 0);
}

function projectGameScore(homeScore, awayScore) {
  let home = Math.max(92, Math.round(homeScore));
  let away = Math.max(90, Math.round(awayScore));

  home = Math.min(home, 135);
  away = Math.min(away, 135);

  if (home === away) {
    if (homeScore >= awayScore) {
      home += 1;
    } else {
      away += 1;
    }
  }

  return { home, away };
}

function buildWinnerReason(winner, loser, winnerFactor) {
  if (winnerFactor.label === "Injuries") {
    return `${winner.name} benefits from the softer injury outlook`;
  }

  if (winnerFactor.label === "Last 5 games") {
    return `${winner.name} enters in stronger recent form over the last five games`;
  }

  if (winnerFactor.label === "Home/away record") {
    return `${winner.name} brings the more favorable venue split into this matchup`;
  }

  if (winnerFactor.label === "Head-to-head") {
    return `${winner.name} has handled this matchup better head-to-head`;
  }

  if (winnerFactor.label === "Star player stats") {
    return `${winner.name} gets higher-end production from its lead stars`;
  }

  if (winnerFactor.label === "Rest days") {
    return `${winner.name} comes in with the better rest profile`;
  }

  if (winnerFactor.label === "Offensive rating") {
    return `${winner.name} has the stronger offensive engine`;
  }

  if (winnerFactor.label === "Defensive rating") {
    return `${winner.name} has the more reliable defense`;
  }

  return `${winner.name} is better positioned than ${loser.name} in ${winnerFactor.label.toLowerCase()}`;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function runPythonMlPrediction(features) {
  try {
    const stdout = execFileSync(
      ML_PYTHON_BIN,
      ["-m", "backend.predict_from_model"],
      {
        cwd: process.cwd(),
        input: JSON.stringify(features),
        encoding: "utf8"
      }
    );
    return JSON.parse(stdout);
  } catch {
    return null;
  }
}

function runPythonMatchupPrediction(payload) {
  try {
    const stdout = execFileSync(
      ML_PYTHON_BIN,
      ["-m", "backend.predict_matchup"],
      {
        cwd: process.cwd(),
        input: JSON.stringify(payload),
        encoding: "utf8"
      }
    );
    return JSON.parse(stdout);
  } catch {
    return null;
  }
}

function projectTopScorerPoints(player, teamProjectedScore, teamOffense) {
  const baselineShare = clamp(player.points / Math.max(teamOffense, 1), 0.16, 0.34);
  return Math.round(clamp(teamProjectedScore * baselineShare, 14, 45));
}

function getFeatureVector({
  awayTeam,
  homeTeam,
  awayLastFiveMargin,
  homeLastFiveMargin,
  awayLastFiveWins,
  homeLastFiveWins,
  awayPenalty,
  homePenalty,
  headToHead,
  awayStarScore,
  homeStarScore,
  awayRestDays,
  homeRestDays
}) {
  return {
    offenseDiff: homeTeam.offense - awayTeam.offense,
    defenseDiff: awayTeam.defense - homeTeam.defense,
    paceDiff: homeTeam.pace - awayTeam.pace,
    lastFiveMarginDiff: homeLastFiveMargin - awayLastFiveMargin,
    lastFiveWinsDiff: homeLastFiveWins - awayLastFiveWins,
    venueDiff: homeTeam.homeWinPct - awayTeam.awayWinPct,
    injuryDiff: awayPenalty - homePenalty,
    headToHeadDiff: -headToHead.edgeForTeamA,
    starDiff: homeStarScore - awayStarScore,
    restDiff: homeRestDays - awayRestDays
  };
}

function buildPrediction(awayTeam, homeTeam, injuryReport, scheduledGame, trainedModel) {
  const awayInjuries = injuryReport?.teams?.[awayTeam.name] ?? { players: [], submitted: injuryReport?.submitted ?? false };
  const homeInjuries = injuryReport?.teams?.[homeTeam.name] ?? { players: [], submitted: injuryReport?.submitted ?? false };
  const awayLastFiveMargin = lastFiveMargin(awayTeam);
  const homeLastFiveMargin = lastFiveMargin(homeTeam);
  const awayLastFiveWins = lastFiveWins(awayTeam);
  const homeLastFiveWins = lastFiveWins(homeTeam);
  const awayStarScore = adjustedStarImpactScore(awayTeam, awayInjuries);
  const homeStarScore = adjustedStarImpactScore(homeTeam, homeInjuries);
  const headToHead = headToHeadRecord(awayTeam, homeTeam);
  const awayRestDays = restDaysForTeam(scheduledGame, awayTeam.code);
  const homeRestDays = restDaysForTeam(scheduledGame, homeTeam.code);

  const awayPenalty = computeInjuryPenalty(awayTeam, awayInjuries);
  const homePenalty = computeInjuryPenalty(homeTeam, homeInjuries);
  const features = getFeatureVector({
    awayTeam,
    homeTeam,
    awayLastFiveMargin,
    homeLastFiveMargin,
    awayLastFiveWins,
    homeLastFiveWins,
    awayPenalty,
    homePenalty,
    headToHead,
    awayStarScore,
    homeStarScore,
    awayRestDays,
    homeRestDays
  });

  const awayStrength =
    computeBaseStrength(awayTeam, false, {
      offenseWeight: trainedModel.weights.offenseDiff,
      defenseWeight: trainedModel.weights.defenseDiff,
      paceWeight: trainedModel.weights.paceDiff,
      venueWeight: trainedModel.weights.venueDiff
    }) +
    awayLastFiveMargin * Math.abs(trainedModel.weights.lastFiveMarginDiff || 1.35) +
    awayLastFiveWins * Math.abs(trainedModel.weights.lastFiveWinsDiff || 1.25) +
    awayStarScore * Math.abs(trainedModel.weights.starDiff || 0.6) +
    awayRestDays * Math.abs(trainedModel.weights.restDiff || 0.9) +
    headToHead.edgeForTeamA * Math.abs(trainedModel.weights.headToHeadDiff || 1.4) -
    awayPenalty * Math.abs(trainedModel.weights.injuryDiff || 1);
  const homeStrength =
    computeBaseStrength(homeTeam, true, {
      offenseWeight: trainedModel.weights.offenseDiff,
      defenseWeight: trainedModel.weights.defenseDiff,
      paceWeight: trainedModel.weights.paceDiff,
      venueWeight: trainedModel.weights.venueDiff
    }) +
    homeLastFiveMargin * Math.abs(trainedModel.weights.lastFiveMarginDiff || 1.35) +
    homeLastFiveWins * Math.abs(trainedModel.weights.lastFiveWinsDiff || 1.25) +
    homeStarScore * Math.abs(trainedModel.weights.starDiff || 0.6) +
    homeRestDays * Math.abs(trainedModel.weights.restDiff || 0.9) -
    headToHead.edgeForTeamA * Math.abs(trainedModel.weights.headToHeadDiff || 1.4) -
    homePenalty * Math.abs(trainedModel.weights.injuryDiff || 1);
  const edge = homeStrength - awayStrength;
  const pythonModelPrediction = runPythonMlPrediction(features);
  const fallbackHomeWinProbability = predictHomeWinProbability(trainedModel, features) * 100;
  const modelHomeWinProbability = pythonModelPrediction
    ? pythonModelPrediction.homeWinProbability * 100
    : fallbackHomeWinProbability;
  const homeWinProbability = clamp(modelHomeWinProbability, 18, 82);
  const expectedPace = clamp(
    average([homeTeam.pace, awayTeam.pace]) - average([homePenalty, awayPenalty]) * 0.12 + average([homeRestDays, awayRestDays]) * 0.15,
    93,
    103
  );
  const fallbackHomeExpected =
    expectedPace * (clamp(average([homeTeam.offense, 2 * LEAGUE_AVG_OFF_RTG - awayTeam.defense]), 102, 124) / 100) +
    clamp((homeWinProbability - 50) * 0.32, -14, 14) * 0.55 -
    homePenalty * 0.35;
  const fallbackAwayExpected =
    expectedPace * (clamp(average([awayTeam.offense, 2 * LEAGUE_AVG_OFF_RTG - homeTeam.defense]), 100, 122) / 100) -
    clamp((homeWinProbability - 50) * 0.32, -14, 14) * 0.45 -
    awayPenalty * 0.35;
  const pythonProjectedTotal = pythonModelPrediction
    ? clamp(
        pythonModelPrediction.projectedTotalScore ?? (pythonModelPrediction.projectedHomeScore + pythonModelPrediction.projectedAwayScore),
        205,
        245
      )
    : null;
  const pythonProjectedMargin = pythonModelPrediction
    ? clamp(
        Math.abs(pythonModelPrediction.projectedMargin ?? (pythonModelPrediction.projectedHomeScore - pythonModelPrediction.projectedAwayScore)),
        1,
        18
      )
    : null;
  const homeExpected = pythonModelPrediction
    ? clamp(
        (pythonProjectedTotal + (homeWinProbability >= 50 ? pythonProjectedMargin : -pythonProjectedMargin)) / 2,
        95,
        132
      )
    : fallbackHomeExpected;
  const awayExpected = pythonModelPrediction
    ? clamp(
        (pythonProjectedTotal + (homeWinProbability >= 50 ? -pythonProjectedMargin : pythonProjectedMargin)) / 2,
        95,
        132
      )
    : fallbackAwayExpected;
  const score = projectGameScore(homeExpected, awayExpected);
  const winner = homeWinProbability >= 50 ? homeTeam : awayTeam;
  const loser = winner.code === homeTeam.code ? awayTeam : homeTeam;
  const winnerProbability = winner.code === homeTeam.code ? homeWinProbability : 100 - homeWinProbability;
  const factors = [
    {
      label: "Offensive rating",
      key: "offenseDiff",
      normalizer: 10,
      edge: features.offenseDiff,
      homeReason: `${homeTeam.name} owns the better offensive rating`,
      awayReason: `${awayTeam.name} owns the better offensive rating`
    },
    {
      label: "Defensive rating",
      key: "defenseDiff",
      normalizer: 10,
      edge: features.defenseDiff,
      homeReason: `${homeTeam.name} has the stronger defensive rating`,
      awayReason: `${awayTeam.name} has the stronger defensive rating`
    },
    {
      label: "Last 5 games",
      key: "lastFiveMarginDiff",
      normalizer: 12,
      edge: features.lastFiveMarginDiff + features.lastFiveWinsDiff,
      homeReason: `${homeTeam.name} has the better last-5 form`,
      awayReason: `${awayTeam.name} has the better last-5 form`
    },
    {
      label: "Home/away record",
      key: "venueDiff",
      normalizer: 0.4,
      edge: features.venueDiff,
      homeReason: `${homeTeam.name} has the stronger home/away split`,
      awayReason: `${awayTeam.name} travels well enough to offset venue`
    },
    {
      label: "Injuries",
      key: "injuryDiff",
      normalizer: 12,
      edge: features.injuryDiff,
      homeReason: `${homeTeam.name} is healthier in the official report`,
      awayReason: `${awayTeam.name} is healthier in the official report`
    },
    {
      label: "Head-to-head",
      key: "headToHeadDiff",
      normalizer: 4,
      edge: features.headToHeadDiff,
      homeReason: `${homeTeam.name} has the better head-to-head record`,
      awayReason: `${awayTeam.name} has the better head-to-head record`
    },
    {
      label: "Star player stats",
      key: "starDiff",
      normalizer: 10,
      edge: features.starDiff,
      homeReason: `${homeTeam.name} has the stronger star-player production`,
      awayReason: `${awayTeam.name} has the stronger star-player production`
    },
    {
      label: "Rest days",
      key: "restDiff",
      normalizer: 4,
      edge: features.restDiff,
      homeReason: `${homeTeam.name} comes in with more rest`,
      awayReason: `${awayTeam.name} comes in with more rest`
    }
  ];
  const winnerIsHome = winner.code === homeTeam.code;
  const reasons = factors
    .filter((factor) => {
      if (Math.abs(factor.edge) <= 0.01) {
        return false;
      }

      return winnerIsHome ? factor.edge > 0 : factor.edge < 0;
    })
    .sort((a, b) => Math.abs(b.edge) - Math.abs(a.edge))
    .slice(0, 3)
    .map((factor) => buildWinnerReason(winner, loser, factor));

  return {
    scheduledGame,
    awayTeam,
    homeTeam,
    awayPenalty,
    homePenalty,
    awayInjuries,
    homeInjuries,
    winner,
    loser,
    winnerProbability: winnerProbability.toFixed(1),
    score,
    reasons,
    factors,
    headToHead,
    awayLastFiveWins,
    homeLastFiveWins,
    awayLastFiveMargin,
    homeLastFiveMargin,
    awayRestDays,
    homeRestDays,
    awayStarScore,
    homeStarScore,
    trainedModel,
    features,
    learningFactors: factors.map((factor) => ({
      key: factor.key,
      edge: factor.edge,
      normalizer: factor.normalizer
    })),
    awayInjuries,
    homeInjuries
  };
}

function formatInjuries(team, entries) {
  if (!entries?.submitted || !entries.players.length) {
    return null;
  }

  return `${team.name}: ${entries.players
    .map((player) => `${player.name} (${player.status})`)
    .join(", ")}`;
}

function escapeRegex(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

async function fetchLatestInjuryReportPdf(date) {
  const response = await fetch(INJURY_REPORT_PAGE);

  if (!response.ok) {
    throw new Error(`Could not load injury report page: ${response.status}`);
  }

  const html = await response.text();
  const datePattern = new RegExp(`https://[^"'\\s>]*Injury-Report_${date}_[^"'\\s>]*\\.pdf`, "g");
  const matches = html.match(datePattern) ?? [];

  if (!matches.length) {
    return null;
  }

  return matches.sort().at(-1);
}

function parseInjuryTokensForGame(tokens, game) {
  const teamsByName = {
    [TEAM_PROFILES[game.away].name]: { submitted: true, players: [] },
    [TEAM_PROFILES[game.home].name]: { submitted: true, players: [] }
  };
  const relevantTeamNames = new Set(Object.keys(teamsByName));
  const statuses = new Set(["Out", "Doubtful", "Questionable", "Probable", "Available"]);
  const matchupKey = `${game.away}@${game.home}`;
  const dateSlash = game.date.replace(/-/g, "/");
  let i = 0;

  while (i < tokens.length) {
    if (
      tokens[i] === dateSlash &&
      tokens[i + 2] === "(ET)" &&
      tokens[i + 3] === matchupKey
    ) {
      i += 4;

      while (i < tokens.length && !/^\d{2}\/\d{2}\/\d{4}$/.test(tokens[i])) {
        const teamName = tokens[i];

        if (!relevantTeamNames.has(teamName)) {
          i += 1;
          continue;
        }

        i += 1;

        if (tokens[i] === "NOT YET SUBMITTED") {
          teamsByName[teamName] = { submitted: false, players: [] };
          i += 1;
          continue;
        }

        while (
          i < tokens.length &&
          !relevantTeamNames.has(tokens[i]) &&
          !/^\d{2}\/\d{2}\/\d{4}$/.test(tokens[i])
        ) {
          const maybeName = tokens[i];
          const maybeStatus = tokens[i + 1];

          if (!maybeName.includes(",") || !statuses.has(maybeStatus)) {
            i += 1;
            continue;
          }

          i += 2;
          const reasonParts = [];

          while (
            i < tokens.length &&
            !relevantTeamNames.has(tokens[i]) &&
            !/^\d{2}\/\d{2}\/\d{4}$/.test(tokens[i]) &&
            !(tokens[i].includes(",") && statuses.has(tokens[i + 1]))
          ) {
            reasonParts.push(tokens[i]);
            i += 1;
          }

          if (maybeStatus !== "Available") {
            teamsByName[teamName].players.push({
              name: maybeName,
              status: maybeStatus,
              reason: reasonParts.join(" ").trim()
            });
          }
        }
      }
    } else {
      i += 1;
    }
  }

  return { submitted: true, teams: teamsByName };
}

async function getInjuryReportForGame(game) {
  const pdfUrl = await fetchLatestInjuryReportPdf(game.date);

  if (!pdfUrl) {
    return null;
  }

  const response = await fetch(pdfUrl);

  if (!response.ok) {
    throw new Error(`Could not load injury report PDF: ${response.status}`);
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  const tokens = await extractPdfTokens(buffer);

  return parseInjuryTokensForGame(tokens, game);
}

function getConfidenceLabel(favoriteProbability) {
  if (favoriteProbability < 53) {
    return "Coin flip";
  }

  if (favoriteProbability < 57) {
    return "Slight edge";
  }

  if (favoriteProbability < 63) {
    return "Lean";
  }

  if (favoriteProbability < 70) {
    return "Strong lean";
  }

  return "High confidence";
}

function getProbabilityFocus(prediction, favoriteTeam, underdogTeam) {
  const featureKeys = [
    "offenseDiff",
    "defenseDiff",
    "effectiveFgDiff",
    "reboundRateDiff",
    "turnoverRateDiff",
    "freeThrowRateDiff",
    "assistDiff",
    "reboundDiff",
    "defensiveActivityDiff",
    "turnoverCountDiff",
    "lastFiveMarginDiff",
    "injuryDiff",
    "backToBackDiff",
    "threeInFourDiff",
    "gamesLastSevenDiff",
    "minutesLoadDiff",
    "restDiff",
    "venueDiff",
  ];
  const activeSignals = featureKeys.filter((key) => Math.abs(Number(prediction.features?.[key] ?? 0)) > 0.01);

  if (activeSignals.length <= 2) {
    return `${favoriteTeam.name} is only narrowly separated from ${underdogTeam.name}, so this should be treated as a tight probability call.`;
  }

  return `The percent uses current-season team form, box-score efficiency, player form, injuries, rest, venue, matchup history, and schedule fatigue.`;
}

function buildPredictionReply(prediction, scheduledGame, requestedDate = null) {
  const derivedHomeWinProbability =
    typeof prediction.homeWinProbability === "number"
      ? prediction.homeWinProbability
      : prediction.winner?.code === prediction.homeTeam.code
        ? prediction.winnerProbability
        : 100 - prediction.winnerProbability;
  const safeHomeWinProbability = Number.isFinite(Number(derivedHomeWinProbability))
    ? Number(derivedHomeWinProbability)
    : 50;
  const awayWinProbability = Math.max(0, Math.min(100, Number((100 - safeHomeWinProbability).toFixed(1))));
  const homeWinProbability = Math.max(0, Math.min(100, Number(safeHomeWinProbability.toFixed(1))));
  const favoriteIsHome = homeWinProbability >= awayWinProbability;
  const favoriteTeam = favoriteIsHome ? prediction.homeTeam : prediction.awayTeam;
  const underdogTeam = favoriteIsHome ? prediction.awayTeam : prediction.homeTeam;
  const favoriteProbability = favoriteIsHome ? homeWinProbability : awayWinProbability;
  const underdogProbability = favoriteIsHome ? awayWinProbability : homeWinProbability;
  const probabilityEdge = Number((favoriteProbability - underdogProbability).toFixed(1));
  const scheduleLine = scheduledGame
    ? `${formatRoundLabel(scheduledGame.label)} on ${formatDateForTelegram(scheduledGame.date)} at ${formatEtToPst(scheduledGame.timeEt)}${scheduledGame.ifNecessary ? " if necessary" : ""}`
    : `Hypothetical matchup for ${requestedDate ? formatDateForTelegram(requestedDate) : formatDateForTelegram(SEASON_CONTEXT_DATE)}`;
  const injuryLines = [
    formatInjuries(prediction.awayTeam, prediction.awayInjuries),
    formatInjuries(prediction.homeTeam, prediction.homeInjuries)
  ].filter(Boolean);

  const lines = [
    `${prediction.awayTeam.name} at ${prediction.homeTeam.name}`,
    scheduleLine,
    "",
    "Win Probability:",
    `${prediction.awayTeam.name}: ${awayWinProbability}%`,
    `${prediction.homeTeam.name}: ${homeWinProbability}%`,
    "",
    `Model Pick: ${favoriteTeam.name}`,
    `Confidence: ${getConfidenceLabel(favoriteProbability)} (${probabilityEdge} percentage-point edge)`,
    "",
    `Probability Focus: ${getProbabilityFocus(prediction, favoriteTeam, underdogTeam)}`,
  ];

  if (injuryLines.length) {
    lines.push("", "Injury Watch:", ...injuryLines);
  }

  return lines.join("\n");
}

function buildPredictionReplyForDate(prediction, requestedDate, scheduledGame) {
  const base = buildPredictionReply(prediction, scheduledGame, requestedDate);
  if (scheduledGame) {
    return base;
  }
  return `There is no game scheduled for this date, but here is the model probability for this hypothetical matchup.\n\n${base}`;
}

function getGameKey(awayTeam, homeTeam, scheduledGame) {
  return scheduledGame
    ? `${scheduledGame.date}_${awayTeam.code}_${homeTeam.code}_${scheduledGame.label.replace(/\s+/g, "-")}`
    : `custom_${awayTeam.code}_${homeTeam.code}`;
}

async function recordPredictionSnapshot(prediction, scheduledGame) {
  const gameKey = getGameKey(prediction.awayTeam, prediction.homeTeam, scheduledGame);

  await savePrediction({
    gameKey,
    createdAt: new Date().toISOString(),
    scheduledDate: scheduledGame?.date ?? null,
    awayTeamCode: prediction.awayTeam.code,
    homeTeamCode: prediction.homeTeam.code,
    predictedWinnerCode: prediction.winner.code,
    predictedWinnerProbability: Number(prediction.winnerProbability),
    projectedAwayScore: prediction.score.away,
    projectedHomeScore: prediction.score.home,
    features: prediction.features,
    learningFactors: prediction.learningFactors
  });

  return gameKey;
}

async function buildModelSummary() {
  const modelState = await loadTrainedModel();
  const weights = modelState.weights;

  return [
    "Current trained model",
    "",
    ...Object.entries(weights).map(([key, value]) => `${key}: ${value}`),
    "",
    `Training samples: ${modelState.sampleSize ?? 0}`,
    `Training accuracy: ${modelState.accuracy ?? "n/a"}`,
    `Trained at: ${modelState.trainedAt ?? "not yet trained"}`,
    `Model file: ${TRAINED_MODEL_PATH}`,
    `Historical data: ${HISTORICAL_GAMES_PATH}`
  ].join("\n");
}

async function learnFromResult(parsed) {
  const scheduledGame = findScheduledGame(parsed.leftTeam, parsed.rightTeam);
  const awayTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.away] : parsed.leftTeam;
  const homeTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.home] : parsed.rightTeam;
  const leftCode = parsed.leftTeam.code;
  const rightCode = parsed.rightTeam.code;
  const homeScore = homeTeam.code === leftCode ? parsed.leftScore : parsed.rightScore;
  const awayScore = awayTeam.code === leftCode ? parsed.leftScore : parsed.rightScore;

  if (homeScore === awayScore) {
    return "NBA games can’t end in a tie. Send the final score with one team ahead.";
  }

  const gameKey = getGameKey(awayTeam, homeTeam, scheduledGame);
  const result = await updateModelFromResult({ gameKey, homeScore, awayScore });

  if (!result.ok) {
    return `${result.message} Ask for a prediction for that matchup first so the bot can store a pregame snapshot.`;
  }

  return [
    "ML model updated from final result",
    "",
    `${awayTeam.name} ${awayScore} - ${homeTeam.name} ${homeScore}`,
    `Predicted winner: ${TEAM_PROFILES[result.predictedWinner]?.name ?? result.predictedWinner}`,
    `Actual winner: ${TEAM_PROFILES[result.actualWinner]?.name ?? result.actualWinner}`,
    `Was prediction correct: ${result.correct ? "yes" : "no"}`,
    `Training samples: ${result.trainedModel.sampleSize}`,
    `Training accuracy: ${result.trainedModel.accuracy}`,
    "",
    "The historical dataset was extended and the logistic regression model was retrained."
  ].join("\n");
}

export async function buildReply(text) {
  const parsed = parseMatchupRequest(text);

  if (!parsed || parsed.type === "help") {
    return COMMAND_HELP;
  }

  if (parsed.type === "today") {
    return getRemainingGamesText();
  }

  if (parsed.type === "model") {
    return buildModelSummary();
  }

  if (parsed.type === "unknown-team") {
    return "I couldn't match one of those team names. Try something like /predict spurs vs thunder or /warriors vs lakers.";
  }

  if (parsed.type === "same-team") {
    return "Pick two different teams.";
  }

  if (parsed.type === "result") {
    return learnFromResult(parsed);
  }

  const scheduledGame = findScheduledGame(parsed.awayHint, parsed.homeHint);
  const awayTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.away] : parsed.awayHint;
  const homeTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.home] : parsed.homeHint;
  const predictionDate = scheduledGame?.date ?? new Date().toISOString().slice(0, 10);

  let injuryReport = null;

  if (scheduledGame) {
    try {
      injuryReport = await getInjuryReportForGame(scheduledGame);
    } catch (error) {
      injuryReport = null;
    }
  }

  const prediction = runPythonMatchupPrediction({
    awayCode: awayTeam.code,
    homeCode: homeTeam.code,
    gameDate: predictionDate,
    injuryReport
  });

  if (!prediction) {
    const modelState = await ensureTrainedModel();
    const fallbackPrediction = buildPrediction(awayTeam, homeTeam, injuryReport, scheduledGame, modelState);
    await recordPredictionSnapshot(fallbackPrediction, scheduledGame);
    return buildPredictionReply(fallbackPrediction, scheduledGame);
  }

  await recordPredictionSnapshot(prediction, scheduledGame);
  return buildPredictionReply(prediction, scheduledGame);
}

export async function buildReplyForMatchupOnDate(matchup, dateInput) {
  const normalizedDate = normalizeDateInput(dateInput);

  if (!normalizedDate) {
    return "Send the date like 5/18/2026.";
  }

  const scheduledGame = findScheduledGameByDate(matchup.awayHint, matchup.homeHint, normalizedDate);
  const awayTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.away] : matchup.awayHint;
  const homeTeam = scheduledGame ? TEAM_PROFILES[scheduledGame.home] : matchup.homeHint;

  let injuryReport = null;

  if (scheduledGame) {
    try {
      injuryReport = await getInjuryReportForGame(scheduledGame);
    } catch {
      injuryReport = null;
    }
  }

  const prediction = runPythonMatchupPrediction({
    awayCode: awayTeam.code,
    homeCode: homeTeam.code,
    gameDate: normalizedDate,
    injuryReport
  });

  if (!prediction) {
    const modelState = await ensureTrainedModel();
    const fallbackPrediction = buildPrediction(awayTeam, homeTeam, injuryReport, scheduledGame, modelState);
    await recordPredictionSnapshot(fallbackPrediction, scheduledGame);
    return buildPredictionReplyForDate(fallbackPrediction, normalizedDate, scheduledGame);
  }

  await recordPredictionSnapshot(prediction, scheduledGame);
  return buildPredictionReplyForDate(prediction, normalizedDate, scheduledGame);
}
