"use client";

import { useEffect, useState } from "react";
import Discover, { guidedMode, type Flow } from "@/components/Discover";
import { ProfileView, Recommendations } from "@/components/Results";
import { api, type About, type Summary } from "@/lib/api";

type View = "discover" | "picks" | "profile";
const EMPTY: Summary = { interactions: 0, likes: 0, dislikes: 0, tastes: 0, confidence: 0 };
const FLOWS: { id: Flow; name: string }[] = [
  { id: "guided", name: "Guided" }, { id: "grid", name: "Grid" }, { id: "pair", name: "Pairs" }, { id: "swipe", name: "One by one" },
];
const STAGE = { grid: "Looking widely", pair: "Narrowing down", swipe: "Refining" };

export default function Home() {
  const [about, setAbout] = useState<About | null>(null);
  const [session, setSession] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary>(EMPTY);
  const [view, setView] = useState<View>("discover");
  const [flow, setFlow] = useState<Flow>("guided");
  const [stamp, setStamp] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.about().then(setAbout).catch((e) => setError(e.message)); }, []);

  const begin = async () => {
    try {
      const r = await api.start();
      setSession(r.session);
      setSummary(EMPTY);
      setView("discover");
      setFlow("guided");
    } catch (e) {
      setError((e as Error).message);
    }
  };

  if (!session) {
    return (
      <main className="mx-auto flex min-h-screen max-w-3xl flex-col justify-center px-6 py-16">
        <p className="text-sm uppercase tracking-[0.2em] text-accent">A working demo</p>
        <h1 className="mt-3 font-serif text-5xl leading-tight">Show it what you like.<br />Skip the adjectives.</h1>
        <p className="mt-5 max-w-xl text-lg text-soft">
          React to furniture and objects from three museum collections. In about forty answers the system builds a
          picture of your taste, with no style labels and no questionnaire, and chooses pieces for you.
        </p>
        <div className="mt-8 flex items-center gap-5">
          <button onClick={begin} disabled={!about} className="rounded-full bg-ink px-8 py-3.5 text-paper">Start</button>
          <span className="text-sm text-soft">
            {error ?? (about ? `${about.pieces.toLocaleString()} pieces · about three minutes` : "Waking the engine…")}
          </span>
        </div>
        <ol className="mt-14 grid gap-6 text-sm text-soft sm:grid-cols-3">
          <li><b className="block font-serif text-base text-ink">1. Look widely</b>Four grids of nine, drawn from every corner of the catalogue.</li>
          <li><b className="block font-serif text-base text-ink">2. Narrow down</b>Ten pairs, chosen where the system is least sure about you.</li>
          <li><b className="block font-serif text-base text-ink">3. Refine</b>One piece at a time, until its picks stop surprising you.</li>
        </ol>
      </main>
    );
  }

  const mode = flow === "guided" ? guidedMode(summary.interactions) : flow;
  const tab = (id: View, name: string) => (
    <button onClick={() => { setView(id); setStamp((n) => n + 1); }}
      className={`border-b-2 px-1 pb-2 text-sm ${view === id ? "border-ink text-ink" : "border-transparent text-soft"}`}>{name}</button>
  );

  return (
    <main className="mx-auto min-h-screen max-w-6xl px-5 py-6">
      <header className="mb-8 flex flex-wrap items-center justify-between gap-x-8 gap-y-3 border-b border-line">
        <div className="flex items-end gap-7">
          <span className="pb-2 font-serif text-xl">Taste</span>
          {tab("discover", "Discover")}
          {tab("picks", "Your picks")}
          {tab("profile", "Your taste")}
        </div>
        <div className="flex items-center gap-5 pb-2 text-sm text-soft">
          <span>{summary.interactions} answers · {summary.likes} likes
            {summary.tastes > 1 ? ` · ${summary.tastes} tastes` : ""}</span>
          <span className="flex items-center gap-2" title="How settled its picks are: how many of them it would also have chosen five answers ago">
            <span className="h-1.5 w-24 overflow-hidden rounded-full bg-line">
              <span className="block h-full rounded-full bg-accent transition-all" style={{ width: `${Math.round(summary.confidence * 100)}%` }} />
            </span>
            {Math.round(summary.confidence * 100)}%
          </span>
          <button onClick={() => setSession(null)} className="underline-offset-4 hover:underline">Start again</button>
        </div>
      </header>

      {view === "discover" && (
        <>
          <div className="mx-auto mb-6 flex max-w-5xl flex-wrap items-center justify-between gap-3">
            <div className="flex rounded-full border border-line bg-card p-0.5 text-sm">
              {FLOWS.map((f) => (
                <button key={f.id} onClick={() => setFlow(f.id)}
                  className={`rounded-full px-3.5 py-1.5 ${flow === f.id ? "bg-ink text-paper" : "text-soft"}`}>{f.name}</button>
              ))}
            </div>
            {flow === "guided" && <span className="text-sm text-soft">{STAGE[mode]}
              {summary.interactions >= 40 && " · the system has what it needs; see your picks"}</span>}
          </div>
          <Discover session={session} flow={flow} summary={summary} onSummary={setSummary} />
        </>
      )}
      {view === "picks" && <Recommendations session={session} kinds={Object.keys(about?.kinds ?? {})} stamp={stamp} />}
      {view === "profile" && <ProfileView session={session} stamp={stamp} onChange={() => setStamp((n) => n + 1)} />}
    </main>
  );
}
