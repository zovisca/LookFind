import type { Candidate } from "../types";

interface Props {
  src: string;
  width: number;
  height: number;
  candidates: Candidate[]; // index 0 = best (or first guess)
  selected: number;
  dimOutside: boolean;
  onSelect: (i: number) => void;
}

/** The photo with an SVG overlay. The selected box is solid, the others dashed; outside the selection is dimmed. */
export default function ResultImage({ src, width, height, candidates, selected, dimOutside, onSelect }: Props) {
  const sel = candidates[selected];
  const stroke = Math.max(2, Math.round(Math.max(width, height) / 300));
  return (
    <div className="result-image">
      <img src={src} alt="Uploaded outfit" />
      {width > 0 && (
        <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="xMidYMid meet">
          {dimOutside && sel && (
            <>
              <defs>
                <mask id="hole">
                  <rect width={width} height={height} fill="white" />
                  <rect x={sel.box.x1} y={sel.box.y1} width={sel.box.x2 - sel.box.x1} height={sel.box.y2 - sel.box.y1} fill="black" />
                </mask>
              </defs>
              <rect width={width} height={height} fill="rgba(0,0,0,0.45)" mask="url(#hole)" />
            </>
          )}
          {candidates.map((c, i) => (
            <g key={i} className="box" onClick={() => onSelect(i)}>
              <rect
                x={c.box.x1}
                y={c.box.y1}
                width={c.box.x2 - c.box.x1}
                height={c.box.y2 - c.box.y1}
                fill="transparent"
                stroke={i === selected ? "var(--accent)" : "#ffffff"}
                strokeWidth={stroke}
                strokeDasharray={i === selected ? undefined : `${stroke * 4} ${stroke * 3}`}
              />
              <text x={c.box.x1 + stroke * 2} y={c.box.y1 + stroke * 9} fontSize={stroke * 8} className="box-label">
                {i + 1} · {(c.score * 100).toFixed(0)}%
              </text>
            </g>
          ))}
        </svg>
      )}
    </div>
  );
}
