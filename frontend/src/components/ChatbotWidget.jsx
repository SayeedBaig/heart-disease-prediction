import { useState, useEffect, useRef } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Bot, MessageCircle, Send, X, Sparkles, RotateCcw } from "lucide-react";
import ReactMarkdown from "react-markdown";
import { requireApiBaseUrl } from "../services/apiConfig";

// Read the last prediction result from localStorage so the chatbot can
// include risk context in every request (avoids asking the user to repeat it).
function getPredictionContext() {
  try {
    const result = JSON.parse(localStorage.getItem("prediction_result") || "{}");
    return {
      risk_level: result?.fusion?.final_level || "",
      risk_percentage: result?.fusion?.risk_percentage || 0,
      ecg_class: result?.ecg?.class || "",
      ef_value: result?.echo?.ef_value || 0,
    };
  } catch {
    return { risk_level: "", risk_percentage: 0, ecg_class: "", ef_value: 0 };
  }
}

// Akash — patient conversation memory needs a stable session_id across
// messages (and ideally across a browser session). Generate once, reuse.
function getPatientSessionId() {
  let sessionId = localStorage.getItem("cardio-chat-session");
  if (!sessionId) {
    sessionId = `patient-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
    localStorage.setItem("cardio-chat-session", sessionId);
  }
  return sessionId;
}

// Akash — mirrors doctorService.js's doctorFetch token resolution exactly,
// so doctor-mode auth behaves identically to the rest of the doctor portal.
function getAuthToken(mode) {
  if (mode === "doctor") {
    return (
      localStorage.getItem("doctor_token") ||
      localStorage.getItem("doctor_access_token") ||
      localStorage.getItem("access_token")
    );
  }
  return localStorage.getItem("access_token");
}

export default function ChatbotWidget({ mode = "patient" }) {
  const [isOpen, setIsOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const scrollRef = useRef(null);

  const endpoint = "/rag/ask"; // single endpoint handles both modes
  const headerTitle = mode === "doctor" ? "Clinical AI Assistant" : "AI Health Assistant";

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, isOpen]);

  useEffect(() => {
    const handleOpen = () => setIsOpen(true);
    window.addEventListener("open-chatbot", handleOpen);
    return () => window.removeEventListener("open-chatbot", handleOpen);
  }, []);

  const quickPrompts = mode === "doctor"
    ? [
        "Summarize ACC/AHA primary prevention",
        "ECG findings for ST-T abnormalities",
        "Guidelines for reduced ejection fraction",
      ]
    : [
        "What is cardiovascular disease?",
        "What are key heart risk factors?",
        "How does CardioAI assess risk?",
      ];

  const handleSend = async (customText = null) => {
    const question = (customText || input).trim();
    if (!question || isLoading) return;

    const userMessage = { id: Date.now(), sender: "user", text: question };
    setMessages((prev) => [...prev, userMessage]);
    if (!customText) setInput("");
    setIsLoading(true);

    const context = getPredictionContext();
    const body = {
      question,
      context: {
        risk_level: context.risk_level || null,
        risk_percentage: context.risk_percentage || null,
        ecg_class: context.ecg_class || null,
        ef_value: context.ef_value || null,
      },
    };

    try {
      const token = getAuthToken(mode);
      const headers = { "Content-Type": "application/json" };
      if (token) headers.Authorization = `Bearer ${token}`;

      let res = await fetch(`${requireApiBaseUrl()}${endpoint}`, {
        method: "POST",
        headers,
        body: JSON.stringify(body),
      });

      // If token expired or invalid, retry unauthenticated for public general questions
      if (res.status === 401 && token) {
        localStorage.removeItem(mode === "doctor" ? "doctor_token" : "access_token");
        res = await fetch(`${requireApiBaseUrl()}${endpoint}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      }

      const data = await res.json().catch(() => ({}));

      if (!res.ok) {
        throw new Error(data?.detail || `Server responded with status ${res.status}`);
      }

      const aiMessage = {
        id: Date.now() + 1,
        sender: "ai",
        text: data.answer || "Sorry, I didn't get a response for that.",
      };
      setMessages((prev) => [...prev, aiMessage]);
    } catch (err) {
      console.error("ChatbotWidget error:", err);
      const isConnectionError = err.message?.includes("fetch") || err.name === "TypeError";
      const messageText = isConnectionError
        ? "Unable to reach the CardioAI backend at http://localhost:8000. Please ensure the backend server is running (`uvicorn api.main:app --reload`)."
        : (err.message || "Sorry, an unexpected error occurred. Please try again.");
      const errorMessage = {
        id: Date.now() + 1,
        sender: "ai",
        text: messageText,
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="fixed bottom-6 right-6 z-50 flex flex-col items-end">
      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: 16, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 16, scale: 0.96 }}
            transition={{ duration: 0.18 }}
            className="cardio-card mb-3 w-[min(420px,calc(100vw-2rem))] h-[min(540px,calc(100vh-5rem))] flex flex-col overflow-hidden shadow-2xl border border-[var(--border-color)] rounded-2xl bg-[var(--card-bg)]"
          >
            {/* Header */}
            <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-color)] bg-[var(--card-bg)]">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-xl bg-[var(--accent-melanzane-light)] text-[var(--accent-melanzane)] flex items-center justify-center">
                  <Bot size={18} />
                </div>
                <div>
                  <div className="text-xs font-bold text-[var(--text-primary)]">
                    {headerTitle}
                  </div>
                  <div className="text-[10px] text-[var(--text-muted)] flex items-center gap-1">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 inline-block animate-pulse"></span>
                    Grounded in Clinical Guidelines
                  </div>
                </div>
              </div>
              <div className="flex items-center gap-1">
                {messages.length > 0 && (
                  <button
                    onClick={() => setMessages([])}
                    title="Clear chat"
                    className="p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors rounded-lg hover:bg-[var(--bg-secondary)]"
                    aria-label="Clear chat"
                  >
                    <RotateCcw size={14} />
                  </button>
                )}
                <button
                  onClick={() => setIsOpen(false)}
                  className="p-1.5 text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors rounded-lg hover:bg-[var(--bg-secondary)]"
                  aria-label="Close chat"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            {/* Messages */}
            <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-3.5">
              {messages.length === 0 ? (
                <div className="h-full flex flex-col items-center justify-center text-center px-3 py-4">
                  <div className="w-12 h-12 rounded-2xl bg-[var(--accent-melanzane-light)] text-[var(--accent-melanzane)] flex items-center justify-center mb-3">
                    <Sparkles size={24} />
                  </div>
                  <h4 className="text-xs font-bold text-[var(--text-primary)] mb-1">
                    Welcome to CardioAI Assistant
                  </h4>
                  <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed mb-4 max-w-[280px]">
                    {mode === "doctor"
                      ? "Query ACC/AHA prevention guidelines, patient history, and diagnostic criteria."
                      : "Ask questions regarding heart health, cardiovascular risk metrics, or how the platform works."}
                  </p>

                  <div className="w-full space-y-1.5">
                    <div className="text-[10px] font-semibold text-[var(--text-muted)] uppercase tracking-wider text-left pl-1">
                      Suggested Questions
                    </div>
                    {quickPrompts.map((prompt, idx) => (
                      <button
                        key={idx}
                        onClick={() => handleSend(prompt)}
                        className="w-full text-left text-[11px] px-3 py-2 rounded-xl bg-[var(--bg-secondary)] hover:bg-[var(--card-hover)] border border-[var(--border-color)] text-[var(--text-primary)] transition-colors flex items-center justify-between group"
                      >
                        <span className="truncate">{prompt}</span>
                        <Send size={11} className="text-[var(--text-muted)] group-hover:text-[var(--accent-melanzane)] transition-colors" />
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex ${msg.sender === "user" ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-[88%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
                        msg.sender === "user"
                          ? "bg-[var(--accent-melanzane)] text-white rounded-br-none whitespace-pre-wrap shadow-sm"
                          : "bg-[var(--bg-secondary)] text-[var(--text-primary)] border border-[var(--border-color)] rounded-bl-none shadow-sm"
                      }`}
                    >
                      {msg.sender === "user" ? (
                        msg.text
                      ) : (
                        <div className="prose prose-xs max-w-none text-xs space-y-2 leading-relaxed">
                          <ReactMarkdown
                            components={{
                              p: ({ children }) => (
                                <p className="mb-2 last:mb-0 text-[var(--text-primary)] leading-relaxed">
                                  {children}
                                </p>
                              ),
                              strong: ({ children }) => (
                                <strong className="font-bold text-[var(--text-primary)]">
                                  {children}
                                </strong>
                              ),
                              ul: ({ children }) => (
                                <ul className="list-disc list-outside pl-4 space-y-1 mb-2 last:mb-0 text-[var(--text-primary)]">
                                  {children}
                                </ul>
                              ),
                              ol: ({ children }) => (
                                <ol className="list-decimal list-outside pl-4 space-y-1 mb-2 last:mb-0 text-[var(--text-primary)]">
                                  {children}
                                </ol>
                              ),
                              li: ({ children }) => (
                                <li className="text-[var(--text-primary)] leading-normal">
                                  {children}
                                </li>
                              ),
                            }}
                          >
                            {msg.text}
                          </ReactMarkdown>
                        </div>
                      )}
                    </div>
                  </div>
                ))
              )}
              {isLoading && (
                <div className="flex justify-start">
                  <div className="rounded-2xl px-3.5 py-2.5 text-xs bg-[var(--bg-secondary)] border border-[var(--border-color)] rounded-bl-none flex items-center gap-1.5 shadow-sm text-[var(--text-secondary)]">
                    <span className="text-[11px] font-medium mr-1">Analyzing guidelines</span>
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-melanzane)] animate-bounce [animation-delay:-0.3s]"></span>
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-melanzane)] animate-bounce [animation-delay:-0.15s]"></span>
                    <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-melanzane)] animate-bounce"></span>
                  </div>
                </div>
              )}
            </div>

            {/* Input */}
            <div className="p-3 border-t border-[var(--border-color)] bg-[var(--card-bg)]">
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleSend();
                  }}
                  placeholder="Ask a heart health question..."
                  className="cardio-input text-xs flex-1"
                  disabled={isLoading}
                />
                <button
                  onClick={() => handleSend()}
                  disabled={input.trim().length < 2 || isLoading}
                  className="btn-primary text-xs p-2.5 rounded-xl disabled:opacity-50"
                  aria-label="Send"
                >
                  <Send size={14} />
                </button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Launcher bubble */}
      <button
        onClick={() => setIsOpen((prev) => !prev)}
        className="w-14 h-14 rounded-full bg-[var(--accent-melanzane)] text-white flex items-center justify-center shadow-lg hover:scale-105 transition-transform"
        aria-label="Open AI Assistant"
      >
        {isOpen ? <X size={22} /> : <MessageCircle size={22} />}
      </button>
    </div>
  );
}
