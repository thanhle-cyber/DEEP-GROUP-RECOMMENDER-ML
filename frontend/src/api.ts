export type Movie = {
  id: number; title: string; genres: string[]; year?: number; runtime?: number;
  overview: string; poster_url: string;
};
export type Member = { id: number; username: string; ready: boolean; onboarding_complete: boolean };
export type Room = {
  id: number; code: string; owner_id: number; status: string; members: Member[];
  constraints: { preferred_genres: string[]; excluded_genres: string[]; max_runtime?: number; excluded_movie_ids: number[] };
};
export type RecommendationItem = {
  movie_id: number; title: string; rank: number; genres: string[]; runtime?: number; poster_url: string;
  group_score: number; minimum_score: number; disagreement: number; member_scores: number[]; reasons: string[];
};
export type RunItems = {
  run_id: number; model_version: string; strategy: string; threshold: number; voting_deadline: string;
  items: RecommendationItem[];
};

const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export class Api {
  token = localStorage.getItem("cinematch_token") || "";
  setToken(token: string) { this.token = token; localStorage.setItem("cinematch_token", token); }
  clearToken() { this.token = ""; localStorage.removeItem("cinematch_token"); }
  async request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const response = await fetch(`${BASE}${path}`, {
      ...options,
      headers: { "Content-Type": "application/json", ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}), ...(options.headers || {}) },
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
    return body as T;
  }
}

export const api = new Api();
