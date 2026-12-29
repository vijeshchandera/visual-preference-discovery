export type Piece = {
  id: string; title: string; kind: string; maker: string | null; date: string | null; place: string | null;
  materials: string | null; source: string; url: string; image: string; score?: number; value?: number;
};
export type Mode = "swipe" | "pair" | "grid";
export type Summary = { interactions: number; likes: number; dislikes: number; tastes: number; confidence: number };
export type Word = { word: string; group: string; strength: number };
export type Taste = { share: number; liked: Piece[]; alike: Piece[]; words: Word[] };
export type Profile = {
  interactions: number; judged: number; likes: number; dislikes: number; confidence: number; tastes: Taste[]; alone: Piece[];
  map: [number, number, number, number, number][]; judged_pieces: Piece[];
};
export type About = { pieces: number; kinds: Record<string, number>; engines: string[]; clusters: number };

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`/api${path}`, { ...init, headers: { "Content-Type": "application/json" }, cache: "no-store" });
  if (!r.ok) {
    const detail = await r.json().catch(() => null);
    throw new Error(detail?.detail ?? "The demo's engine did not answer. Is the API running?");
  }
  return r.json();
}

export const api = {
  about: () => call<About>("/about"),
  start: () => call<{ session: string }>("/sessions", { method: "POST", body: JSON.stringify({}) }),
  next: (s: string, mode: Mode) => call<{ mode: Mode; pieces: Piece[]; ms: number }>(`/sessions/${s}/next?mode=${mode}`),
  answer: (s: string, body: { mode: Mode; shown: string[]; chosen: string[]; skipped?: boolean; ms?: number }) =>
    call<Summary>(`/sessions/${s}/answers`, { method: "POST", body: JSON.stringify(body) }),
  change: (s: string, piece: string, value: number | null) =>
    call<Summary>(`/sessions/${s}/changes`, { method: "POST", body: JSON.stringify({ piece, value }) }),
  profile: (s: string) => call<Profile>(`/sessions/${s}/profile`),
  recommendations: (s: string, q: { engine: string; kind?: string; diversity: number }) =>
    call<{ engine: string; ms: number; pieces: Piece[] }>(
      `/sessions/${s}/recommendations?engine=${q.engine}&diversity=${q.diversity}${q.kind ? `&kind=${q.kind}` : ""}`),
};
