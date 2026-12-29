"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Mode, type Piece, type Summary } from "@/lib/api";

export type Flow = "guided" | Mode;

// The guided flow: look widely, then choose between two, then answer one at a time.
export function guidedMode(interactions: number): Mode {
  if (interactions < 4) return "grid";
  if (interactions < 14) return "pair";
  return "swipe";
}

const ASK: Record<Mode, { title: string; hint: string }> = {
  grid: { title: "Pick every piece you would stop for", hint: "Choose as many as you like, or none." },
  pair: { title: "Which would you rather live with?", hint: "Keys: ← left, → right, ↓ neither." },
  swipe: { title: "Would you put this in a project?", hint: "Drag the card, or keys: ← no, → yes." },
};

export function Caption({ p }: { p: Piece }) {
  const line = [p.maker, p.date, p.place].filter(Boolean).join(" · ");
  return (
    <div className="min-w-0">
      <div className="truncate font-serif text-[15px] leading-snug">{p.title}</div>
      {line && <div className="truncate text-xs text-soft">{line}</div>}
    </div>
  );
}

function Picture({ p, className = "" }: { p: Piece; className?: string }) {
  return (
    <div className={`flex items-center justify-center overflow-hidden bg-white ${className}`}>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={p.image} alt={p.title} className="h-full w-full object-contain" draggable={false} />
    </div>
  );
}

export default function Discover({ session, flow, summary, onSummary }: {
  session: string; flow: Flow; summary: Summary; onSummary: (s: Summary) => void;
}) {
  const mode: Mode = flow === "guided" ? guidedMode(summary.interactions) : flow;
  const [shown, setShown] = useState<{ mode: Mode; pieces: Piece[] } | null>(null);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(0);
  const since = useRef(0);
  const start = useRef<number | null>(null);

  const load = useCallback(async (m: Mode) => {
    setBusy(true);
    setError(null);
    try {
      const r = await api.next(session, m);
      setShown({ mode: r.mode, pieces: r.pieces });
      setPicked(new Set());
      setDrag(0);
      since.current = performance.now();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }, [session]);

  useEffect(() => { load(mode); }, [mode, load]);

  const send = useCallback(async (chosen: string[], skipped = false) => {
    if (!shown || busy) return;
    setBusy(true);
    try {
      const s = await api.answer(session, {
        mode: shown.mode, shown: shown.pieces.map((p) => p.id), chosen, skipped,
        ms: Math.round(performance.now() - since.current),
      });
      onSummary(s);
      const next = flow === "guided" ? guidedMode(s.interactions) : flow;
      if (next === shown.mode) await load(next);     // a change of question is loaded by the effect above
      else setBusy(false);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  }, [shown, busy, session, flow, load, onSummary]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (!shown || busy) return;
      const ids = shown.pieces.map((p) => p.id);
      if (shown.mode === "swipe") {
        if (e.key === "ArrowRight") send(ids);
        if (e.key === "ArrowLeft") send([]);
      } else if (shown.mode === "pair") {
        if (e.key === "ArrowLeft") send([ids[0]]);
        if (e.key === "ArrowRight") send([ids[1]]);
        if (e.key === "ArrowDown") send([]);
      } else if (e.key === "Enter") send([...picked]);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [shown, busy, picked, send]);

  if (error) return <p className="rounded-lg border border-line bg-card p-6 text-sm">{error}</p>;
  if (!shown) return <p className="p-10 text-center text-soft">Choosing what to show you…</p>;
  if (!shown.pieces.length) return <p className="p-10 text-center text-soft">You have seen the whole catalogue.</p>;

  const ask = ASK[shown.mode];
  const fade = busy ? "opacity-60" : "";

  return (
    <div className="mx-auto w-full max-w-5xl">
      <div className="mb-5 flex items-end justify-between gap-4">
        <div>
          <h2 className="font-serif text-2xl">{ask.title}</h2>
          <p className="text-sm text-soft">{ask.hint}</p>
        </div>
        <button onClick={() => send([], true)} disabled={busy}
          className="shrink-0 text-sm text-soft underline-offset-4 hover:underline">Show me others</button>
      </div>

      {shown.mode === "grid" && (
        <>
          <div className={`mx-auto grid grid-cols-3 gap-3 ${fade}`} style={{ maxWidth: "max(420px, calc(100vh - 300px))" }}>
            {shown.pieces.map((p) => {
              const on = picked.has(p.id);
              return (
                <button key={p.id} aria-pressed={on} onClick={() => {
                  const n = new Set(picked);
                  if (on) n.delete(p.id); else n.add(p.id);
                  setPicked(n);
                }} className={`relative overflow-hidden rounded-xl border-2 bg-white text-left transition
                  ${on ? "border-accent shadow-md" : "border-transparent hover:border-line"}`}>
                  <Picture p={p} className="aspect-square p-2" />
                  {on && <span className="absolute right-2 top-2 rounded-full bg-accent px-2 py-0.5 text-xs text-white">Chosen</span>}
                </button>
              );
            })}
          </div>
          <div className="mt-5 flex justify-center gap-3">
            <button onClick={() => send([...picked])} disabled={busy}
              className="rounded-full bg-ink px-6 py-2.5 text-sm text-paper">
              {picked.size ? `Continue with ${picked.size} chosen` : "None of these"}
            </button>
          </div>
        </>
      )}

      {shown.mode === "pair" && (
        <>
          <div className={`mx-auto grid grid-cols-2 gap-4 ${fade}`} style={{ maxWidth: "max(520px, calc((100vh - 330px) * 1.5))" }}>
            {shown.pieces.map((p) => (
              <button key={p.id} onClick={() => send([p.id])} disabled={busy}
                className="overflow-hidden rounded-xl border-2 border-transparent bg-white text-left transition hover:border-accent hover:shadow-md">
                <Picture p={p} className="aspect-[4/5] p-3" />
                <div className="border-t border-line p-3"><Caption p={p} /></div>
              </button>
            ))}
          </div>
          <div className="mt-5 flex justify-center">
            <button onClick={() => send([])} disabled={busy}
              className="rounded-full border border-line bg-card px-6 py-2.5 text-sm">Neither</button>
          </div>
        </>
      )}

      {shown.mode === "swipe" && (() => {
        const p = shown.pieces[0];
        const lean = Math.max(-1, Math.min(1, drag / 140));
        return (
          <div className="flex flex-col items-center">
            <div
              onPointerDown={(e) => { start.current = e.clientX; (e.target as HTMLElement).setPointerCapture(e.pointerId); }}
              onPointerMove={(e) => { if (start.current !== null) setDrag(e.clientX - start.current); }}
              onPointerUp={() => {
                start.current = null;
                if (drag > 110) send([p.id]); else if (drag < -110) send([]); else setDrag(0);
              }}
              style={{ transform: `translateX(${drag}px) rotate(${lean * 6}deg)`, touchAction: "pan-y", maxWidth: "max(300px, calc((100vh - 400px) * 0.8))" }}
              className={`relative w-full cursor-grab select-none overflow-hidden rounded-2xl border border-line bg-white shadow-lg active:cursor-grabbing ${fade}`}>
              <Picture p={p} className="aspect-[4/5] p-4" />
              <div className="border-t border-line p-4">
                <Caption p={p} />
                {p.materials && <div className="mt-1 line-clamp-2 text-xs text-soft">{p.materials}</div>}
              </div>
              {lean > 0.25 && <span className="absolute left-4 top-4 rounded-full bg-yes px-3 py-1 text-sm text-white">Yes</span>}
              {lean < -0.25 && <span className="absolute right-4 top-4 rounded-full bg-no px-3 py-1 text-sm text-white">No</span>}
            </div>
            <div className="mt-5 flex gap-4">
              <button onClick={() => send([])} disabled={busy}
                className="rounded-full border border-line bg-card px-8 py-2.5 text-sm">No</button>
              <button onClick={() => send([p.id])} disabled={busy}
                className="rounded-full bg-ink px-8 py-2.5 text-sm text-paper">Yes</button>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
