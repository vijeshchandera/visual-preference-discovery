"use client";

import { useEffect, useRef, useState } from "react";
import { api, type Piece, type Profile } from "@/lib/api";
import { Caption } from "./Discover";

const ENGINES = [
  { id: "modes", name: "Hybrid", note: "A bandit over visual clusters decides where to look; likes and dislikes near a piece decide its score. Keeps separate tastes separate." },
  { id: "lints", name: "Bayesian linear", note: "One linear model of taste with its uncertainty, explored by Thompson sampling." },
  { id: "rocchio", name: "Rocchio", note: "One taste vector, pulled towards likes and away from dislikes. The baseline." },
];

function Thumb({ p, children }: { p: Piece; children?: React.ReactNode }) {
  return (
    <div className="group relative overflow-hidden rounded-xl border border-line bg-white">
      <a href={p.url} target="_blank" rel="noreferrer" title={`${p.title} — ${p.source}`}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={p.image} alt={p.title} loading="lazy" className="aspect-square w-full object-contain p-2" />
      </a>
      {children}
    </div>
  );
}

export function Recommendations({ session, kinds, stamp }: { session: string; kinds: string[]; stamp: number }) {
  const [engine, setEngine] = useState("modes");
  const [kind, setKind] = useState("");
  const [diversity, setDiversity] = useState(0.3);
  const [data, setData] = useState<{ ms: number; pieces: Piece[] } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    api.recommendations(session, { engine, kind: kind || undefined, diversity })
      .then((r) => live && setData(r)).catch((e) => live && setError(e.message));
    return () => { live = false; };
  }, [session, engine, kind, diversity, stamp]);

  if (error) return <p className="rounded-lg border border-line bg-card p-6 text-sm">{error}</p>;
  const current = ENGINES.find((e) => e.id === engine)!;

  return (
    <div className="mx-auto w-full max-w-6xl">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 className="font-serif text-2xl">Pieces chosen for you</h2>
          <p className="max-w-xl text-sm text-soft">{current.note}</p>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <div className="flex rounded-full border border-line bg-card p-0.5">
            {ENGINES.map((e) => (
              <button key={e.id} onClick={() => setEngine(e.id)}
                className={`rounded-full px-3 py-1.5 ${engine === e.id ? "bg-ink text-paper" : "text-soft"}`}>{e.name}</button>
            ))}
          </div>
          <select value={kind} onChange={(e) => setKind(e.target.value)}
            className="rounded-full border border-line bg-card px-3 py-2">
            <option value="">Every kind</option>
            {kinds.map((k) => <option key={k} value={k}>{k[0].toUpperCase() + k.slice(1)}</option>)}
          </select>
          <label className="flex items-center gap-2 text-soft">Variety
            <input type="range" min={0} max={0.7} step={0.1} value={diversity}
              onChange={(e) => setDiversity(Number(e.target.value))} className="accent-[var(--color-accent)]" />
          </label>
        </div>
      </div>
      {!data ? <p className="p-10 text-center text-soft">Working it out…</p>
        : !data.pieces.length ? <p className="rounded-lg border border-line bg-card p-8 text-center text-soft">
          React to a few pieces first, and what the engine would choose for you appears here.</p>
        : <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
            {data.pieces.map((p) => (
              <div key={p.id}>
                <Thumb p={p} />
                <div className="mt-1.5 px-0.5"><Caption p={p} /></div>
              </div>
            ))}
          </div>
          <p className="mt-4 text-xs text-soft">Chosen in {data.ms} ms. Each picture opens the museum&apos;s own record.</p>
        </>}
    </div>
  );
}

function TasteMap({ map }: { map: Profile["map"] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const scale = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = c.clientHeight;
    c.width = w * scale; c.height = h * scale;
    const g = c.getContext("2d")!;
    g.scale(scale, scale);
    g.clearRect(0, 0, w, h);
    const at = (x: number, y: number) => [12 + x * (w - 24), 12 + y * (h - 24)] as const;
    for (const [x, y, score] of map) {            // every piece, coloured by what the engine expects
      const [px, py] = at(x, y);
      const s = Math.max(-1, Math.min(1, score * 2.5));
      g.fillStyle = s > 0.2 ? `rgba(168,72,42,${0.18 + 0.7 * s})` : s < -0.3 ? `rgba(70,85,110,${0.1 + 0.4 * -s})` : "rgba(160,150,135,0.28)";
      g.beginPath(); g.arc(px, py, 2.1, 0, 7); g.fill();
    }
    for (const [x, y, , said] of map) {           // what the person said, drawn on top
      if (!said) continue;
      const [px, py] = at(x, y);
      g.beginPath(); g.arc(px, py, 5, 0, 7);
      g.fillStyle = said > 0 ? "#2f6b4f" : "#fffdf9";
      g.strokeStyle = said > 0 ? "#fffdf9" : "#1d1a16";
      g.lineWidth = 1.5; g.fill(); g.stroke();
    }
  }, [map]);
  return <canvas ref={ref} className="h-[360px] w-full rounded-xl border border-line bg-card" />;
}

export function ProfileView({ session, stamp, onChange }: { session: string; stamp: number; onChange: () => void }) {
  const [p, setP] = useState<Profile | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    api.profile(session).then((r) => live && setP(r)).catch((e) => live && setError(e.message));
    return () => { live = false; };
  }, [session, stamp]);

  const change = async (piece: string, value: number | null) => { await api.change(session, piece, value); onChange(); };

  if (error) return <p className="rounded-lg border border-line bg-card p-6 text-sm">{error}</p>;
  if (!p) return <p className="p-10 text-center text-soft">Reading your taste back…</p>;
  if (!p.judged) return <p className="mx-auto max-w-xl rounded-lg border border-line bg-card p-8 text-center text-soft">
    Nothing to show yet. React to a few pieces and your taste is described here.</p>;

  return (
    <div className="mx-auto w-full max-w-6xl space-y-10">
      <section>
        <h2 className="font-serif text-2xl">What the system thinks you like</h2>
        <p className="max-w-2xl text-sm text-soft">
          Your likes, gathered into separate tastes by how the pieces look. The words are read off the pictures
          afterwards so you can check them; they are never used to choose what you see.
        </p>
        <div className="mt-5 space-y-5">
          {!p.tastes.length && <p className="text-sm text-soft">No likes yet, only things you passed on.</p>}
          {p.tastes.map((t, i) => (
            <div key={i} className="rounded-2xl border border-line bg-card p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <h3 className="font-serif text-lg">Taste {i + 1}
                  <span className="ml-2 font-sans text-sm text-soft">{Math.round(t.share * 100)}% of your likes</span></h3>
                <div className="flex flex-wrap gap-1.5">
                  {t.words.map((w) => (
                    <span key={w.word} className="rounded-full border border-line px-2.5 py-0.5 text-xs">{w.word}</span>
                  ))}
                </div>
              </div>
              <div className="mt-4 grid gap-5 lg:grid-cols-2">
                <div>
                  <div className="mb-2 text-xs uppercase tracking-wide text-soft">You liked</div>
                  <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-4">
                    {t.liked.map((x) => (
                      <Thumb key={x.id} p={x}>
                        <button onClick={() => change(x.id, null)} title="Take this like back"
                          className="absolute right-1 top-1 hidden h-6 w-6 rounded-full bg-ink text-xs text-paper group-hover:block">×</button>
                      </Thumb>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="mb-2 text-xs uppercase tracking-wide text-soft">So it expects you to like</div>
                  <div className="grid grid-cols-4 gap-2 sm:grid-cols-6 lg:grid-cols-4">
                    {t.alike.map((x) => (
                      <Thumb key={x.id} p={x}>
                        <div className="absolute inset-x-1 bottom-1 hidden justify-center gap-1 group-hover:flex">
                          <button onClick={() => change(x.id, 1)} className="rounded-full bg-yes px-2 py-0.5 text-xs text-white">Yes</button>
                          <button onClick={() => change(x.id, -1)} className="rounded-full bg-ink px-2 py-0.5 text-xs text-paper">No</button>
                        </div>
                      </Thumb>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          ))}
          {p.alone.length > 0 && (
            <div className="rounded-2xl border border-dashed border-line p-5">
              <h3 className="font-serif text-lg">Liked once, not yet a taste
                <span className="ml-2 font-sans text-sm text-soft">nothing else you liked looks like these</span></h3>
              <div className="mt-3 grid grid-cols-4 gap-2 sm:grid-cols-8 lg:grid-cols-10">
                {p.alone.map((x) => (
                  <Thumb key={x.id} p={x}>
                    <button onClick={() => change(x.id, null)} title="Take this like back"
                      className="absolute right-1 top-1 hidden h-6 w-6 rounded-full bg-ink text-xs text-paper group-hover:block">×</button>
                  </Thumb>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="grid gap-6 lg:grid-cols-[3fr_2fr]">
        <div>
          <h3 className="font-serif text-lg">The whole catalogue, as the system sees it</h3>
          <p className="mb-3 text-sm text-soft">
            Each dot is a piece, placed near pieces that look like it. Rust means it expects you to like the piece,
            blue-grey that you would not, pale that it does not know yet. Green dots are your likes, white your dislikes.
          </p>
          <TasteMap map={p.map} />
        </div>
        <div>
          <h3 className="font-serif text-lg">How settled it is</h3>
          <p className="mb-3 text-sm text-soft">
            {p.interactions} answers, {p.likes} likes and {p.dislikes} passes. The bar is how much of what it would
            choose for you now it would also have chosen five answers ago: low while every answer still changes its
            mind, high once its picks have stopped moving.
          </p>
          <div className="h-2.5 overflow-hidden rounded-full bg-line">
            <div className="h-full rounded-full bg-accent transition-all" style={{ width: `${Math.round(p.confidence * 100)}%` }} />
          </div>
          <div className="mt-1 text-xs text-soft">{Math.round(p.confidence * 100)}%</div>
          <h3 className="mt-6 font-serif text-lg">Everything you passed on</h3>
          <p className="mb-2 text-sm text-soft">Changed your mind? Take one back.</p>
          <div className="grid grid-cols-5 gap-2">
            {p.judged_pieces.filter((x) => (x.value ?? 0) < 0).slice(0, 30).map((x) => (
              <Thumb key={x.id} p={x}>
                <button onClick={() => change(x.id, null)} title="Take this back"
                  className="absolute right-1 top-1 hidden h-6 w-6 rounded-full bg-ink text-xs text-paper group-hover:block">×</button>
              </Thumb>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
