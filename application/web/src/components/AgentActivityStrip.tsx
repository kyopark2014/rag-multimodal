import { useState } from "react";
import type { ContextBreakdown, ToolEvent } from "../types";
import { deriveAgentActivity } from "../utils/agentActivity";

interface Props {
  waiting: boolean;
  streamEvents: ToolEvent[];
  streamText?: string;
  context?: ContextBreakdown;
}

const PART_LABELS: Record<string, string> = {
  system: "System",
  tool_defs: "Tool defs",
  human: "User",
  ai_text: "AI text",
  ai_tool_calls: "Tool calls",
  tool_results: "Tool results",
  other: "Other",
};
const PART_ORDER = [
  "system",
  "tool_defs",
  "human",
  "ai_text",
  "ai_tool_calls",
  "tool_results",
  "other",
];

function fmt(n: number): string {
  return n >= 10000 ? `${(n / 1000).toFixed(0)}k` : n.toLocaleString();
}

export function ContextBar({ context }: { context: ContextBreakdown }) {
  const total = Math.max(context.total, 1);
  const parts = PART_ORDER.filter((k) => (context.parts[k] ?? 0) > 0);
  const window = context.context_window;
  return (
    <div className="agent-context" aria-label="Context breakdown">
      <div className="agent-context-head">
        <span>
          컨텍스트 ≈ {fmt(context.total)} tokens
          {window ? ` (${((context.total / window) * 100).toFixed(1)}% of ${fmt(window)})` : ""}
        </span>
        <span className="agent-context-sub">
          도구 {context.tool_count}개
          {context.reported_input != null ? ` · 실제 입력 ${fmt(context.reported_input)} tokens` : ""}
          {context.cache_read ? ` · 캐시 적중 ${fmt(context.cache_read)} tokens` : ""}
        </span>
      </div>
      <div className="agent-context-bar" role="img">
        {parts.map((k) => (
          <i
            key={k}
            className={`agent-context-seg seg-${k}`}
            style={{ width: `${(context.parts[k] / total) * 100}%` }}
            title={`${PART_LABELS[k]}: ${context.parts[k].toLocaleString()}`}
          />
        ))}
      </div>
      <ul className="agent-context-legend">
        {parts.map((k) => (
          <li key={k}>
            <i className={`agent-context-seg seg-${k}`} />
            {PART_LABELS[k]} {fmt(context.parts[k])} (
            {Math.round((context.parts[k] / total) * 100)}%)
          </li>
        ))}
      </ul>
      {context.top_tool_results.length > 0 && (
        <div className="agent-context-top">
          큰 결과 (tokens): {context.top_tool_results.map(([n, t]) => `${n} ${fmt(t)}`).join(", ")}
        </div>
      )}
      {context.top_tool_defs.length > 0 && (
        <div className="agent-context-top">
          큰 정의 (tokens): {context.top_tool_defs.map(([n, t]) => `${n} ${fmt(t)}`).join(", ")}
        </div>
      )}
    </div>
  );
}

export function AgentActivityStrip({
  waiting,
  streamEvents,
  streamText = "",
  context,
}: Props) {
  const [open, setOpen] = useState(false);

  if (!waiting) return null;

  const activity = deriveAgentActivity(streamEvents, streamText);
  if (!activity) return null;

  const hasSteps = activity.steps.length > 0;
  const hasDetail = hasSteps || !!context;

  return (
    <div className="agent-activity-strip" role="status" aria-live="polite">
      <button
        type="button"
        className={`agent-activity-summary${open ? " is-open" : ""}`}
        aria-expanded={hasDetail ? open : undefined}
        aria-controls={hasDetail ? "agent-activity-steps" : undefined}
        disabled={!hasDetail}
        onClick={() => hasDetail && setOpen((v) => !v)}
      >
        <span className="agent-activity-icon" aria-hidden="true">
          <span className="agent-activity-dots">
            <i />
            <i />
          </span>
          <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
            <path
              d="M3.5 1.5 7 5 3.5 8.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </span>
        <span className="agent-activity-text">{activity.summary}</span>
        {hasDetail ? (
          <span className="agent-activity-caret" aria-hidden="true">
            <svg width="12" height="12" viewBox="0 0 12 12">
              <path
                d={open ? "M3 7.5 6 4.5 9 7.5" : "M4.5 3 7.5 6 4.5 9"}
                fill="none"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </span>
        ) : null}
      </button>
      {open && context ? <ContextBar context={context} /> : null}
      {open && hasSteps ? (
        <ol id="agent-activity-steps" className="agent-activity-steps">
          {activity.steps.map((step) => (
            <li
              key={step.id}
              className={`agent-activity-step${step.pending ? " is-pending" : ""}`}
            >
              <span className="agent-activity-step-mark" aria-hidden="true" />
              <span className="agent-activity-step-body">
                <span className="agent-activity-step-label">{step.label}</span>
                {step.detail ? (
                  <span className="agent-activity-step-detail">{step.detail}</span>
                ) : null}
              </span>
            </li>
          ))}
        </ol>
      ) : null}
    </div>
  );
}
