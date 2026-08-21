import React, { useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, Movie, RecommendationItem, Room, RunItems } from "./api";
import "./styles.css";

type Screen = "auth" | "onboarding" | "home" | "room" | "results";
type Me = { id: number; username: string; preference_text: string; onboarding_complete: boolean; rating_count: number };

const GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Drama", "Family", "Horror", "Mystery", "Romance", "Sci-Fi", "Thriller"];
const STRATEGIES = [
  ["average", "Average"], ["least_misery", "Least Misery"], ["average_without_misery", "Average Without Misery"],
] as const;

function Poster({ movie }: { movie: Pick<Movie, "title" | "poster_url" | "genres"> }) {
  if (movie.poster_url) return <img className="poster" src={movie.poster_url} alt={`Poster ${movie.title}`} />;
  return <div className="poster poster-fallback"><span>{movie.title.slice(0, 1)}</span><small>{movie.genres.slice(0, 2).join(" • ")}</small></div>;
}

function Stars({ value, onChange }: { value: number; onChange: (value: number) => void }) {
  return <div className="stars" aria-label={`${value} sao`}>{[1, 2, 3, 4, 5].map(star => (
    <button key={star} className={star <= value ? "active" : ""} onClick={() => onChange(star)} aria-label={`${star} sao`}>★</button>
  ))}</div>;
}

function Auth({ onDone }: { onDone: () => void }) {
  const [mode, setMode] = useState<"register" | "login">("register");
  const [username, setUsername] = useState(""); const [password, setPassword] = useState(""); const [error, setError] = useState("");
  const submit = async (event: React.FormEvent) => {
    event.preventDefault(); setError("");
    try { const result = await api.request<{ token: string }>(`/auth/${mode}`, { method: "POST", body: JSON.stringify({ username, password }) }); api.setToken(result.token); onDone(); }
    catch (reason) { setError(String((reason as Error).message)); }
  };
  return <main className="auth-layout"><section className="brand-panel"><div className="logo-mark">C</div><p className="eyebrow">DEEP LEARNING • GROUP FAIRNESS</p><h1>Đừng chỉ chọn phim.<br /><em>Hãy chọn sự đồng thuận.</em></h1><p>CineMatch dự đoán sở thích từng thành viên và tìm phương án không bỏ lại ai.</p><div className="feature-row"><span>✦ Hybrid NCF</span><span>✦ Fairness-aware</span><span>✦ Minh bạch</span></div></section><section className="auth-card"><div className="segmented"><button className={mode === "register" ? "selected" : ""} onClick={() => setMode("register")}>Đăng ký</button><button className={mode === "login" ? "selected" : ""} onClick={() => setMode("login")}>Đăng nhập</button></div><form onSubmit={submit}><label>Tên tài khoản<input value={username} onChange={e => setUsername(e.target.value)} minLength={3} required /></label><label>Mật khẩu<input type="password" value={password} onChange={e => setPassword(e.target.value)} minLength={6} required /></label>{error && <p className="error">{error}</p>}<button className="primary" type="submit">Tiếp tục <span>→</span></button></form></section></main>;
}

function Onboarding({ me, onDone }: { me: Me; onDone: () => void }) {
  const [movies, setMovies] = useState<Movie[]>([]); const [ratings, setRatings] = useState<Record<number, number>>({});
  const [text, setText] = useState(me.preference_text || ""); const [error, setError] = useState(""); const [saving, setSaving] = useState(false);
  useEffect(() => { api.request<Movie[]>("/movies?limit=12").then(setMovies).catch(e => setError(e.message)); }, []);
  const finish = async () => {
    if (Object.keys(ratings).length < 5 || !text.trim()) { setError("Hãy đánh giá ít nhất 5 phim và mô tả sở thích của bạn."); return; }
    setSaving(true); setError("");
    try { await Promise.all(Object.entries(ratings).map(([movie_id, rating]) => api.request("/ratings", { method: "POST", body: JSON.stringify({ movie_id: Number(movie_id), rating }) }))); await api.request("/users/me/preferences", { method: "PUT", body: JSON.stringify({ preference_text: text }) }); onDone(); }
    catch (reason) { setError((reason as Error).message); } finally { setSaving(false); }
  };
  return <main className="page"><header className="topbar"><div className="wordmark"><b>C</b> CineMatch</div><span className="step">Bước 1/2 • Hồ sơ sở thích</span></header><section className="hero compact"><p className="eyebrow">HIỂU GU CỦA BẠN</p><h2>Chấm nhanh những phim bạn biết</h2><p>Chọn từ 5–10 phim. Các lựa chọn này chỉ tạo hồ sơ ban đầu và có thể thay đổi sau.</p><div className="progress"><i style={{ width: `${Math.min(Object.keys(ratings).length / 5, 1) * 100}%` }} /></div><strong>{Object.keys(ratings).length}/5 tối thiểu</strong></section><section className="movie-grid">{movies.map(movie => <article className={`movie-card ${ratings[movie.id] ? "rated" : ""}`} key={movie.id}><Poster movie={movie} /><div className="movie-copy"><h3>{movie.title}</h3><p>{movie.genres.join(" • ")} · {movie.runtime || "?"} phút</p><Stars value={ratings[movie.id] || 0} onChange={rating => setRatings(current => ({ ...current, [movie.id]: rating }))} /></div></article>)}</section><section className="preference-box"><div><p className="eyebrow">MÔ TẢ TỰ DO</p><h2>Bạn muốn xem kiểu phim nào?</h2><p>Viết bằng tiếng Việt tự nhiên. Encoder đa ngôn ngữ sẽ mã hóa phần mô tả này.</p></div><textarea value={text} onChange={e => setText(e.target.value)} maxLength={1000} placeholder="VD: Thích phim hành động hài, có plot twist, không quá bạo lực..." /></section>{error && <p className="error center">{error}</p>}<div className="sticky-action"><button className="primary" disabled={saving} onClick={finish}>{saving ? "Đang lưu..." : "Hoàn tất hồ sơ →"}</button></div></main>;
}

function Home({ onRoom }: { onRoom: (room: Room) => void }) {
  const [code, setCode] = useState(""); const [error, setError] = useState("");
  const load = async (roomCode: string) => onRoom(await api.request<Room>(`/rooms/${roomCode}`));
  const create = async () => { try { const room = await api.request<{ code: string }>("/rooms", { method: "POST" }); await load(room.code); } catch (e) { setError((e as Error).message); } };
  const join = async () => { try { await api.request(`/rooms/${code.toUpperCase()}/join`, { method: "POST" }); await load(code.toUpperCase()); } catch (e) { setError((e as Error).message); } };
  return <main className="page home"><header className="topbar"><div className="wordmark"><b>C</b> CineMatch</div></header><section className="hero"><p className="eyebrow">MOVIE NIGHT, REIMAGINED</p><h1>Tối nay cả nhóm<br /><em>xem gì?</em></h1><p>Tạo phòng mới hoặc nhập mã mời để CineMatch tìm bộ phim phù hợp công bằng cho mọi người.</p></section><section className="home-actions"><button className="action-card" onClick={create}><span className="action-icon">＋</span><div><h2>Tạo phòng mới</h2><p>Bạn sẽ là chủ phòng và nhận mã mời.</p></div><b>→</b></button><div className="join-card"><span className="action-icon">⌁</span><div><h2>Tham gia phòng</h2><p>Nhập mã 6 ký tự từ chủ phòng.</p><div className="join-row"><input value={code} onChange={e => setCode(e.target.value.toUpperCase())} maxLength={6} placeholder="ABC123" /><button onClick={join}>Tham gia</button></div></div></div></section>{error && <p className="error center">{error}</p>}</main>;
}

function RoomLobby({ initial, me, onRun }: { initial: Room; me: Me; onRun: (run: RunItems, room: Room) => void }) {
  const [room, setRoom] = useState(initial); const [excluded, setExcluded] = useState<string[]>(initial.constraints.excluded_genres); const [preferred, setPreferred] = useState<string[]>(initial.constraints.preferred_genres); const [runtime, setRuntime] = useState(initial.constraints.max_runtime || 120); const [error, setError] = useState(""); const [working, setWorking] = useState(false);
  const refresh = () => api.request<Room>(`/rooms/${room.code}`).then(setRoom).catch(() => undefined);
  useEffect(() => { const timer = window.setInterval(refresh, 2500); return () => clearInterval(timer); }, [room.code]);
  const toggleReady = async () => { await api.request(`/rooms/${room.id}/ready`, { method: "POST" }); refresh(); };
  const saveConstraints = async () => api.request(`/rooms/${room.id}/constraints`, { method: "PUT", body: JSON.stringify({ preferred_genres: preferred, excluded_genres: excluded, max_runtime: runtime, excluded_movie_ids: [] }) });
  const recommend = async () => { setWorking(true); setError(""); try { await saveConstraints(); const created = await api.request<{ run_id: number }>(`/rooms/${room.id}/recommend`, { method: "POST", body: JSON.stringify({ strategy: "average_without_misery", threshold: 2.5, top_k: 10 }) }); const run = await api.request<RunItems>(`/runs/${created.run_id}/items`); onRun(run, room); } catch (e) { setError((e as Error).message); } finally { setWorking(false); } };
  const mine = room.members.find(member => member.id === me.id); const owner = room.owner_id === me.id; const canStart = owner && room.members.length >= 2 && room.members.every(member => member.ready && member.onboarding_complete);
  const toggle = (value: string, list: string[], setter: (values: string[]) => void) => setter(list.includes(value) ? list.filter(item => item !== value) : [...list, value]);
  return <main className="page"><header className="topbar"><div className="wordmark"><b>C</b> CineMatch</div><div className="room-code">Mã phòng <strong>{room.code}</strong><button onClick={() => navigator.clipboard.writeText(room.code)}>Sao chép</button></div></header><div className="two-column"><section><p className="eyebrow">ROOM LOBBY</p><h1>Đợi mọi người<br /><em>sẵn sàng.</em></h1><div className="member-list">{room.members.map(member => <div className="member" key={member.id}><div className="avatar">{member.username[0].toUpperCase()}</div><div><strong>{member.username}</strong><small>{member.id === room.owner_id ? "Chủ phòng" : "Thành viên"}</small></div><span className={member.ready ? "ready" : "waiting"}>{member.ready ? "✓ Sẵn sàng" : "Đang chuẩn bị"}</span></div>)}</div><button className={mine?.ready ? "secondary wide" : "primary wide"} onClick={toggleReady}>{mine?.ready ? "Hủy sẵn sàng" : "Tôi đã sẵn sàng"}</button></section><section className="constraint-panel"><p className="eyebrow">RÀNG BUỘC NHÓM</p><h2>Loại bỏ điều không phù hợp</h2><label>Thể loại ưu tiên</label><div className="chips">{GENRES.map(genre => <button className={preferred.includes(genre) ? "on positive" : ""} onClick={() => toggle(genre, preferred, setPreferred)} key={genre}>{genre}</button>)}</div><label>Không xem</label><div className="chips">{GENRES.map(genre => <button className={excluded.includes(genre) ? "on negative" : ""} onClick={() => toggle(genre, excluded, setExcluded)} key={genre}>{genre === "Horror" ? "⊘ Horror" : genre}</button>)}</div><label>Thời lượng tối đa <strong>{runtime} phút</strong></label><input className="slider" type="range" min="90" max="180" step="15" value={runtime} onChange={e => setRuntime(Number(e.target.value))} /><div className="range-labels"><span>90p</span><span>180p</span></div>{error && <p className="error">{error}</p>}<button className="primary wide" disabled={!canStart || working} onClick={recommend}>{working ? "AI đang tính toán..." : canStart ? "Tạo đề xuất bằng AI →" : "Chờ đủ 2–5 thành viên sẵn sàng"}</button></section></div></main>;
}

function ScoreChart({ item, members, threshold }: { item: RecommendationItem; members: Room["members"]; threshold: number }) {
  return <div className="chart"><div className="chart-scale"><span>5</span><span>4</span><span>3</span><span>2</span><span>1</span></div><div className="bars">{item.member_scores.map((score, index) => <div className="bar-column" key={members[index]?.id || index}><div className={`bar ${score < threshold ? "danger" : ""}`} style={{ height: `${score / 5 * 100}%` }}><b>{score.toFixed(1)}</b></div><small>{members[index]?.username || `TV ${index + 1}`}</small></div>)}</div></div>;
}

function Results({ initial, room, onRun }: { initial: RunItems; room: Room; onRun: (run: RunItems) => void }) {
  const [run, setRun] = useState(initial); const [selected, setSelected] = useState<RecommendationItem>(initial.items[0]); const [strategy, setStrategy] = useState(initial.strategy); const [remaining, setRemaining] = useState(60); const [voted, setVoted] = useState<number>(); const [winner, setWinner] = useState<{ movie_id: number; title: string } | null>(null); const [error, setError] = useState("");
  useEffect(() => { const timer = window.setInterval(() => setRemaining(Math.max(0, Math.floor((new Date(run.voting_deadline).getTime() - Date.now()) / 1000))), 1000); return () => clearInterval(timer); }, [run.voting_deadline]);
  useEffect(() => { if (remaining === 0) api.request<{ winner: { movie_id: number; title: string } | null }>(`/runs/${run.run_id}/result`).then(result => { if (result.winner) setWinner(result.winner); }).catch(() => undefined); }, [remaining, run.run_id]);
  const switchStrategy = async (next: string) => { setStrategy(next); setError(""); try { const created = await api.request<{ run_id: number }>(`/rooms/${room.id}/recommend`, { method: "POST", body: JSON.stringify({ strategy: next, threshold: 2.5, top_k: 10 }) }); const nextRun = await api.request<RunItems>(`/runs/${created.run_id}/items`); setRun(nextRun); setSelected(nextRun.items[0]); setVoted(undefined); setWinner(null); onRun(nextRun); } catch (e) { setError((e as Error).message); } };
  const vote = async () => { if (!voted) return; await api.request(`/runs/${run.run_id}/votes`, { method: "POST", body: JSON.stringify({ movie_id: voted }) }); const result = await api.request<{ winner: { movie_id: number; title: string } | null }>(`/runs/${run.run_id}/result`); if (result.winner) setWinner(result.winner); };
  const selectedMovie = useMemo(() => selected || run.items[0], [selected, run]);
  if (winner) return <main className="winner"><div className="confetti">✦　✧　✦　✧　✦</div><p className="eyebrow">THE WINNING MOVIE</p><h1>{winner.title}</h1><p>Cả nhóm đã chốt phim. Chúc mọi người có một buổi xem thật vui!</p><button className="primary" onClick={() => location.reload()}>Tạo phiên mới</button></main>;
  return <main className="page"><header className="topbar"><div className="wordmark"><b>C</b> CineMatch</div><div className="model-pill">AI model <strong>{run.model_version}</strong></div></header><section className="result-header"><div><p className="eyebrow">GROUP RECOMMENDATIONS</p><h1>Top phim dành cho <em>cả nhóm.</em></h1></div><div className="strategy-tabs">{STRATEGIES.map(([key, label]) => <button className={strategy === key ? "selected" : ""} onClick={() => switchStrategy(key)} key={key}>{label}</button>)}</div></section>{error && <p className="error">{error}</p>}<div className="results-layout"><section className="ranking-list">{run.items.map(item => <button className={`rank-card ${selectedMovie.movie_id === item.movie_id ? "selected" : ""}`} onClick={() => setSelected(item)} key={item.movie_id}><span className="rank">#{item.rank}</span><Poster movie={{ title: item.title, poster_url: item.poster_url, genres: item.genres }} /><div className="rank-main"><h3>{item.title}</h3><p>{item.genres.join(" • ")} · {item.runtime || "?"} phút</p><div className="badges">{item.reasons.map(reason => <span key={reason}>✓ {reason}</span>)}</div></div><div className="score"><strong>{item.group_score.toFixed(1)}</strong><small>GroupScore /5</small><span>Min {item.minimum_score.toFixed(1)} · Δ {item.disagreement.toFixed(2)}</span></div></button>)}</section><aside className="insight-panel"><p className="eyebrow">FAIRNESS INSIGHT</p><h2>{selectedMovie.title}</h2><p>Điểm dự đoán của từng thành viên</p><ScoreChart item={selectedMovie} members={room.members} threshold={run.threshold} />{selectedMovie.minimum_score < run.threshold ? <div className="misery danger-box"><b>⚠ Cảnh báo Misery</b><p>Có thành viên dưới ngưỡng {run.threshold}/5. Phim này sẽ bị loại bởi Average Without Misery.</p></div> : <div className="misery safe-box"><b>✓ Không có thành viên bị bỏ lại</b><p>Điểm thấp nhất {selectedMovie.minimum_score.toFixed(1)}/5, đạt ngưỡng của nhóm.</p></div>}<div className="vote-box"><div><p className="eyebrow">VOTE PHIM</p><strong>00:{String(remaining).padStart(2, "0")}</strong></div><select value={voted || ""} onChange={e => setVoted(Number(e.target.value))}><option value="">Chọn một phim...</option>{run.items.map(item => <option value={item.movie_id} key={item.movie_id}>{item.title}</option>)}</select><button className="primary wide" disabled={!voted} onClick={vote}>Xác nhận lựa chọn</button></div></aside></div></main>;
}

function App() {
  const [screen, setScreen] = useState<Screen>(api.token ? "home" : "auth"); const [me, setMe] = useState<Me | null>(null); const [room, setRoom] = useState<Room | null>(null); const [run, setRun] = useState<RunItems | null>(null);
  const bootstrap = async () => { try { const profile = await api.request<Me>("/me"); setMe(profile); setScreen(profile.onboarding_complete ? "home" : "onboarding"); } catch { api.clearToken(); setScreen("auth"); } };
  useEffect(() => { if (api.token) bootstrap(); }, []);
  if (screen === "auth") return <Auth onDone={bootstrap} />;
  if (!me) return <div className="loading">Đang tải CineMatch…</div>;
  if (screen === "onboarding") return <Onboarding me={me} onDone={bootstrap} />;
  if (screen === "home") return <Home onRoom={value => { setRoom(value); setScreen("room"); }} />;
  if (screen === "room" && room) return <RoomLobby initial={room} me={me} onRun={(value, currentRoom) => { setRun(value); setRoom(currentRoom); setScreen("results"); }} />;
  if (screen === "results" && room && run) return <Results initial={run} room={room} onRun={setRun} />;
  return <div className="loading">Không thể khởi tạo màn hình.</div>;
}

createRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);
