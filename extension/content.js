// Runs on every http(s) page. Asks background.js -> app.py for the predicted criticality level
// and shows a popup that follows the model's decision:
//   level 1 -> green  "SAFE"        (small popup, closes by itself after a few seconds)
//   level 4 -> yellow "SUSPICIOUS"  (popup stays until closed)
//   level 8 -> red    "DANGER"      (full-page block)
const STYLES = {
    1: { title: "SAFE",       bg: "#2e7d32", fg: "#ffffff" },
    4: { title: "SUSPICIOUS", bg: "#fbc02d", fg: "#1d1d1b" },
    8: { title: "DANGER",     bg: "#c62828", fg: "#ffffff" }
};
const SAFE_POPUP_MS = 4000;

(function () {
    if (window.top !== window) return;                       // top frame only
    if (!/^https?:$/.test(location.protocol)) return;

    chrome.runtime.sendMessage({ action: "checkURL", url: location.href }, (response) => {
        if (chrome.runtime.lastError || !response) {
            console.log("[Scoring Engine] No answer from the extension background:", chrome.runtime.lastError);
            return;
        }
        if (!response.success) {
            console.log("[Scoring Engine] Engine not reachable or URL rejected:", response.error,
                        "- is app.py running on http://127.0.0.1:5000 ?");
            return;
        }
        console.log(`[Scoring Engine] ${response.host}: level ${response.level}, action ${response.action}, ` +
                    `score ${response.score}, closest match ${response.match}`, response.probabilities);

        if (!STYLES[response.level]) return;                  // local addresses are not checked
        whenReady(() => response.level === 8 ? renderDanger(response) : renderPopup(response));
    });
})();

function whenReady(fn) {
    if (document.body) fn();
    else document.addEventListener("DOMContentLoaded", fn, { once: true });
}

function el(tag, style, text) {
    const e = document.createElement(tag);
    Object.assign(e.style, style || {});
    if (text !== undefined) e.textContent = text;
    return e;
}

function message(r) {
    const lookalike = r.match && r.match !== r.host;
    if (r.level === 1) return "No signs of typosquatting were found for this site.";
    if (r.level === 4) return lookalike
        ? `This domain resembles ${r.match}. Check the address carefully before entering any information.`
        : "This domain has characteristics of suspicious sites. Be careful before entering any information.";
    return lookalike
        ? `This site looks like an imitation of ${r.match}. Do not enter passwords, card details or personal information.`
        : "This site matches the pattern of high-risk phishing domains. Do not enter passwords, card details or personal information.";
}

// Level 1 and 4: popup card in the top-right corner
function renderPopup(r) {
    const s = STYLES[r.level];
    document.getElementById("typosquat-popup")?.remove();
    const card = el("div", {
        position: "fixed", top: "16px", right: "16px", width: "340px", maxWidth: "calc(100vw - 32px)",
        zIndex: "2147483647", background: s.bg, color: s.fg, borderRadius: "10px",
        boxShadow: "0 6px 24px rgba(0,0,0,.3)", padding: "14px 40px 14px 16px", boxSizing: "border-box",
        fontFamily: "Arial, sans-serif", fontSize: "14px", lineHeight: "1.45", textAlign: "left"
    });
    card.id = "typosquat-popup";
    card.appendChild(el("div", { fontSize: "18px", fontWeight: "bold", marginBottom: "4px" },
                        (r.level === 1 ? "✅ " : "⚠️ ") + s.title));
    card.appendChild(el("div", { fontSize: "13px", opacity: "0.85", marginBottom: "6px" }, r.host));
    card.appendChild(el("div", {}, message(r)));
    card.appendChild(el("div", { fontSize: "12px", opacity: "0.85", marginTop: "8px" },
                        `Criticality level ${r.level} · risk score ${r.score} / 100`));
    const close = el("button", { position: "absolute", top: "6px", right: "10px", background: "transparent",
                                 border: "0", color: s.fg, fontSize: "20px", cursor: "pointer" }, "×");
    close.onclick = () => card.remove();
    card.appendChild(close);
    document.documentElement.appendChild(card);
    if (r.level === 1) setTimeout(() => card.remove(), SAFE_POPUP_MS);
}

// Level 8: full-page red block
function renderDanger(r) {
    const s = STYLES[8];
    if (document.getElementById("typosquat-danger-overlay")) return;
    const overlay = el("div", {
        position: "fixed", inset: "0", width: "100vw", height: "100vh", background: s.bg, color: s.fg,
        zIndex: "2147483647", display: "flex", justifyContent: "center", alignItems: "center",
        fontFamily: "Arial, sans-serif", textAlign: "center", padding: "20px", boxSizing: "border-box"
    });
    overlay.id = "typosquat-danger-overlay";
    const box = el("div", { maxWidth: "640px" });
    box.appendChild(el("h1", { fontSize: "3rem", margin: "0 0 12px", color: s.fg }, "⛔ " + s.title));
    box.appendChild(el("div", { fontSize: "1.2rem", opacity: "0.9", margin: "0 0 20px" }, r.host));
    box.appendChild(el("p", { fontSize: "1.3rem", lineHeight: "1.6", margin: "0 0 24px" }, message(r)));
    box.appendChild(el("div", { background: "rgba(0,0,0,0.25)", padding: "14px", borderRadius: "8px",
                                margin: "0 0 28px", fontSize: "1.15rem", fontWeight: "bold" },
                       `Criticality level 8 (high) · risk score ${r.score} / 100`));
    const leave = el("button", { fontSize: "1.05rem", padding: "12px 26px", border: "0", borderRadius: "6px",
                                 background: "#fff", color: s.bg, fontWeight: "bold", cursor: "pointer",
                                 marginRight: "12px" }, "Leave this site");
    leave.onclick = () => { if (history.length > 1) history.back(); else location.replace("about:blank"); };
    const stay = el("button", { fontSize: "0.95rem", padding: "12px 18px", border: "1px solid #fff",
                                borderRadius: "6px", background: "transparent", color: "#fff", cursor: "pointer" },
                    "Ignore the warning");
    stay.onclick = () => overlay.remove();
    box.append(leave, stay);
    overlay.appendChild(box);
    document.documentElement.appendChild(overlay);
}
