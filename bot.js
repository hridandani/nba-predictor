import {
  buildReply,
  buildReplyForMatchupOnDate,
  parsePredictMatchup,
  parseUserDate
} from "./src/nba.js";
import { getUpdates, sendMessage } from "./src/telegram.js";
import { loadEnvFile } from "./src/env.js";

loadEnvFile();

const token = process.env.TELEGRAM_BOT_TOKEN;

if (!token) {
  throw new Error("Missing TELEGRAM_BOT_TOKEN environment variable.");
}

const pendingPredictions = new Map();

async function handleUpdate(update) {
  const message = update.message;
  const text = message?.text?.trim();
  const chatId = message?.chat?.id;

  if (!message || !text || !chatId) {
    return;
  }

  const pending = pendingPredictions.get(chatId);

  if (pending) {
    const normalizedDate = parseUserDate(text);

    if (!normalizedDate) {
      await sendMessage(token, chatId, `What is the date for the game ${pending.awayHint.name} vs ${pending.homeHint.name}? Send it like 5/18/2026.`);
      return;
    }

    pendingPredictions.delete(chatId);
    await sendMessage(token, chatId, "Running prediction...");

    try {
      const reply = await buildReplyForMatchupOnDate(pending, text);
      await sendMessage(token, chatId, reply);
    } catch (error) {
      console.error("Prediction error:", error);
      await sendMessage(
        token,
        chatId,
        "I couldn't finish that prediction right now. Please try the same matchup again in a few seconds."
      );
    }
    return;
  }

  const matchup = parsePredictMatchup(text);

  if (matchup && /^\/predict(?:@\w+)?\s+/i.test(text)) {
    pendingPredictions.set(chatId, matchup);
    await sendMessage(token, chatId, `What is the date for the game ${matchup.awayHint.name} vs ${matchup.homeHint.name}?`);
    return;
  }

  let reply;

  try {
    reply = await buildReply(text);
  } catch (error) {
    console.error("Reply error:", error);
    await sendMessage(
      token,
      chatId,
      "Something went wrong while building that response. Please try again in a few seconds."
    );
    return;
  }

  if (!reply) {
    return;
  }

  await sendMessage(token, message.chat.id, reply);
}

async function main() {
  let offset = 0;

  while (true) {
    try {
      const updates = await getUpdates(token, offset);

      for (const update of updates) {
        offset = update.update_id + 1;
        await handleUpdate(update);
      }
    } catch (error) {
      console.error("Polling error:", error);
      await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
