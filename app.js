const commands = [
  "/start",
  "/today",
  "/predict okc vs spurs",
  "/warriors vs lakers"
];

const commandList = document.querySelector("#commandList");

commandList.innerHTML = commands
  .map((command) => `<li><code>${command}</code></li>`)
  .join("");
