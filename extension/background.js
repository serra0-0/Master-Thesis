// Receives page URLs from content.js and asks the local Flask engine (app.py) for a prediction.
const ENGINE_URL = "http://127.0.0.1:5000/check";

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action !== "checkURL") return;

    fetch(ENGINE_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: request.url })
    })
        .then(async response => {
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
            sendResponse({
                success: true,
                level: data.predicted_level,      // 1, 4 or 8 (null for local addresses)
                action: data.action,              // "safe", "suspicious" or "danger", decided by app.py
                score: data.score,                // 0-100, consistent with the decision rule
                match: data.match,                // closest popular domain, or null
                host: data.host,
                probabilities: data.probabilities
            });
        })
        .catch(error => {
            console.error("[Scoring Engine] Communication error:", error);
            sendResponse({ success: false, error: error.toString() });
        });

    return true; // keep the channel open for the asynchronous sendResponse
});
