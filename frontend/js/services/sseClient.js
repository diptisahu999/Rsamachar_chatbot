export async function streamAgentQuery({
  url,
  headers,
  payload,
  onStatus,
  onToken,
  onMeta,
  onDone,
  onError,
  fallbackMock,
}) {
  try {
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleFrame = (frame) => {
      const lines = frame.split("\n");
      const eventLine = lines.find((l) => l.startsWith("event:"));
      const dataLines = lines.filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim());
      if (!dataLines.length) return;
      const event = eventLine ? eventLine.slice(6).trim() : "message";
      const data = JSON.parse(dataLines.join("\n") || "{}");

      if (event === "status") onStatus?.(data);
      else if (event === "token") onToken?.(data.token || "");
      else if (event === "meta") onMeta?.(data);
      else if (event === "done") onDone?.(data);
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        if (frame.trim()) handleFrame(frame.trim());
      }
    }
    if (buffer.trim()) handleFrame(buffer.trim());
  } catch (err) {
    if (!fallbackMock) {
      onError?.(err);
      return;
    }
    await fallbackMock({ onStatus, onToken, onMeta, onDone });
  }
}
