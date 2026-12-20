import type { Candidate, GroundResponse } from "../types";

interface Props {
  result: GroundResponse;
  candidates: Candidate[];
  selected: number;
  onSelect: (i: number) => void;
  onDownload: () => void;
}

const TITLES = { found: "Found it", ambiguous: "More than one match", not_found: "Not found" } as const;

export default function ResultPanel({ result, candidates, selected, onSelect, onDownload }: Props) {
  return (
    <div className={`panel status-${result.status}`}>
      <div className="status-line">
        <span className="dot" />
        <strong>{TITLES[result.status]}</strong>
      </div>
      <p className="message">{result.message}</p>

      {candidates.length > 0 && (
        <>
          <h3>{result.status === "not_found" ? "Closest guesses" : "Matches"}</h3>
          <ul className="candidates">
            {candidates.map((c, i) => (
              <li key={i}>
                <button className={i === selected ? "active" : ""} onClick={() => onSelect(i)}>
                  <span>#{i + 1}</span>
                  <span className="bar">
                    <span style={{ width: `${Math.round(c.score * 100)}%` }} />
                  </span>
                  <span>{(c.score * 100).toFixed(1)}%</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}

      <dl className="meta">
        <dt>Query</dt>
        <dd>{result.query}</dd>
        <dt>Prompt sent</dt>
        <dd>
          <code>{result.prompt}</code>
        </dd>
        <dt>Threshold</dt>
        <dd>{Math.round(result.accept_threshold * 100)}%</dd>
        <dt>Time</dt>
        <dd>{(result.inference_ms / 1000).toFixed(2)} s</dd>
        <dt>Model</dt>
        <dd>{result.model}</dd>
      </dl>

      {candidates.length > 0 && (
        <button className="secondary" onClick={onDownload}>
          Download annotated image
        </button>
      )}
    </div>
  );
}
