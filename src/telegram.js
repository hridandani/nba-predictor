const API_ROOT = "https://api.telegram.org";

async function callTelegram(token, method, body) {
  const response = await fetch(`${API_ROOT}/bot${token}/${method}`, {
    method: "POST",
    headers: {
      "content-type": "application/json"
    },
    body: JSON.stringify(body)
  });

  if (!response.ok) {
    throw new Error(`Telegram API ${method} failed with ${response.status}`);
  }

  const payload = await response.json();

  if (!payload.ok) {
    throw new Error(`Telegram API ${method} returned ok=false`);
  }

  return payload.result;
}

export function getUpdates(token, offset) {
  return callTelegram(token, "getUpdates", {
    offset,
    timeout: 30,
    allowed_updates: ["message"]
  });
}

export function sendMessage(token, chatId, text) {
  return callTelegram(token, "sendMessage", {
    chat_id: chatId,
    text
  });
}
