import { useRef, useState } from "react";
import { ACCEPTED_TYPES, MAX_UPLOAD_MB } from "../api";

interface Props {
  onFile: (f: File) => void;
  compact?: boolean;
}

export default function UploadArea({ onFile, compact }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  return (
    <div
      className={`upload ${over ? "over" : ""} ${compact ? "compact" : ""}`}
      onClick={() => input.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onFile(f);
      }}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
    >
      <input
        ref={input}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onFile(f);
          e.target.value = "";
        }}
      />
      {compact ? (
        <span>Change photo</span>
      ) : (
        <>
          <strong>Drop an outfit photo here</strong>
          <span>or click to choose · JPG, PNG or WEBP · up to {MAX_UPLOAD_MB} MB</span>
        </>
      )}
    </div>
  );
}
