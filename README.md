# CineMatch AI

> Hệ thống gợi ý phim cho nhóm 2–5 người, dự đoán sở thích từng thành viên và tối ưu thỏa hiệp mà không bỏ qua người có mức hài lòng thấp.

CineMatch là đồ án Deep Learning end-to-end gồm pipeline MovieLens, baseline, Hybrid NCF, Sentence Transformer, group aggregation, FastAPI + SQLite và giao diện React. Phần GGMF/GNCF ban đầu của repository vẫn được giữ để tái lập nghiên cứu và làm thí nghiệm mở rộng.

## Tính năng MVP

- Onboarding bằng 5–10 rating và mô tả sở thích tiếng Việt.
- Tạo/tham gia phòng bằng mã, 2–5 thành viên và trạng thái Ready.
- Ràng buộc cứng theo thể loại, thời lượng và danh sách phim loại trừ.
- Most Popular, Matrix Factorization, GMF, NCF và Hybrid NCF.
- Text embedding bằng Sentence Transformer đa ngôn ngữ được đóng băng.
- Average, Least Misery và Average Without Misery.
- Top 10 có group score, minimum score, disagreement, member scores và lý do kiểm chứng được.
- Mỗi thành viên có một vote; hòa phiếu được xử lý bằng group score → minimum score → movie ID.
- Lưu model version, strategy, threshold và thời gian trong mỗi recommendation run.

## Kiến trúc

```text
React + Vite
      │
      ▼
FastAPI ───── SQLite
      │
      ▼
Candidate filter → Individual scorer → Group aggregation → Explanation
                         │
                         ├── Hybrid NCF artifact
                         └── Demo profile fallback (được ghi rõ model version)
```

Một FastAPI application được dùng cho MVP; recommendation vẫn là package độc lập, không cần triển khai microservice riêng.

## Cấu trúc repository

```text
.
├── backend/app/                   # FastAPI, SQLite, auth, room, vote
├── cinematch/recommendation/      # Baseline, Hybrid NCF, ranking, group logic
├── frontend/                      # React + Vite
├── configs/cinematch.yaml         # Protocol chính của CineMatch
├── scripts/
│   ├── download_data.py
│   ├── evaluate_cinematch.py      # Popular/MF/GMF/NCF
│   └── train_hybrid.py            # Hybrid + text ablation + artifact
├── src/                           # Lõi nghiên cứu GGMF/GNCF được bảo tồn
├── tests/                         # Unit, API integration và legacy smoke tests
├── docs/research_legacy.md        # README của implementation gốc
├── artifacts/README.md
└── requirements.txt
```

`data/`, checkpoint, model artifact, database, `node_modules` và frontend build không được commit.

## Cài đặt

Yêu cầu khuyến nghị:

- Python 3.12
- Node.js 20+

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

cd frontend
npm install
cd ..
```

Tải MovieLens 100K:

```bash
python scripts/download_data.py
```

Downloader dùng HTTPS, xác minh MD5 và giải nén an toàn vào `data/raw/ml-100k`.

## Chạy demo ứng dụng

Terminal 1:

```bash
source .venv/bin/activate
uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2:

```bash
cd frontend
npm run dev
```

Mở `http://localhost:5173`. Nếu chưa cấu hình artifact, API dùng `demo-profile-fallback-v1`; đây là fallback minh bạch để kiểm thử nghiệp vụ, không được dùng làm kết quả Deep Learning.

Để phục vụ bằng Hybrid NCF thật:

```bash
export CINEMATCH_ARTIFACT=artifacts/hybrid_ncf_v1.pt
uvicorn backend.app.main:app --reload --port 8000
```

Nên dùng database mới khi đổi catalog giữa demo và artifact:

```bash
export CINEMATCH_DB_PATH=data/cinematch-hybrid.db
```

## Protocol dữ liệu

Protocol chính nằm trong `configs/cinematch.yaml`:

- `user_temporal`: với mỗi user, tương tác mới nhất được dành cho validation/test.
- Feature lịch sử user chỉ được tạo từ train.
- Rating từ 4/5 trở lên được coi là relevant.
- Candidate set loại toàn bộ item user đã thấy trong train.
- Mọi model dùng cùng positive set, negative sampling, seed và Top-K.
- Quick mode dùng 30 negative/user; cấu hình chính dùng 100.
- ID ngoài được ánh xạ sang index liên tục và lưu cùng artifact.

`random` và global `temporal` vẫn tồn tại để tái lập/đối chiếu, nhưng không phải protocol báo cáo chính của CineMatch.

## Baseline và ranking metrics

Quick verification:

```bash
python scripts/evaluate_cinematch.py --quick
```

Full experiment:

```bash
python scripts/evaluate_cinematch.py
```

Script huấn luyện và so sánh:

- Most Popular với Bayesian smoothing.
- Matrix Factorization cổ điển có user/item bias.
- GMF.
- NCF.

Đầu ra:

```text
artifacts/matrix_factorization.pt
artifacts/gmf_cinematch.pt
artifacts/ncf_cinematch.pt
outputs/cinematch/ranking_metrics.json
```

Metrics chính: Recall@10, NDCG@10, Hit Rate@10 và catalog coverage. RMSE/MAE chỉ dùng cho explicit-rating diagnostics.

## Hybrid NCF và text embedding

Hybrid NCF kết hợp:

```text
user ID embedding
movie ID embedding
user train-history vector
user preference text embedding
movie genre/year/runtime features
movie text embedding
            ↓
           MLP
            ↓
predicted rating trong [1, 5]
```

Train cấu hình chính:

```bash
python scripts/train_hybrid.py --output artifacts/hybrid_ncf_v1.pt
```

Ablation không text:

```bash
python scripts/train_hybrid.py \
  --without-text \
  --output artifacts/hybrid_ncf_without_text.pt
```

Cold-start ablation với cohort chỉ được phép thấy 5 rating:

```bash
python scripts/cold_start_ablation.py --observed-ratings 5
```

Script hạn chế lịch sử cohort **trước** khi tạo history/text feature và trước khi
train, sau đó chỉ báo cáo ranking metrics trên đúng cohort đó.

Smoke test không tải pretrained model:

```bash
python scripts/train_hybrid.py \
  --quick \
  --encoder hashing \
  --output artifacts/hybrid_ncf_quick.pt
```

Hashing encoder chỉ dành cho test/smoke. Kết quả cuối phải dùng Sentence Transformer được ghi trong `configs/cinematch.yaml`.

Artifact Hybrid tự chứa model config, state dict, movie catalog, ID mapping, feature matrix, encoder name, data version và metrics.

## Group recommendation

Với score cá nhân `s(u,i)`:

- Average: `mean(s(u,i))`.
- Least Misery: `min(s(u,i))`.
- Average Without Misery: loại item nếu `min(s(u,i)) < 2.5/5`, sau đó xếp theo mean.
- Fairness-aware là mở rộng: `average - α × disagreement + β × minimum`.

Ràng buộc cứng được áp dụng trước model ranking. Top 10 loại phim đã xem bởi bất kỳ thành viên nào và trả về:

- `group_score`
- `minimum_score`
- `disagreement`
- `member_scores`
- 1–2 explanation badge chỉ dựa trên feature/ràng buộc thật

Đánh giá ba chiến lược trên held-out group samples:

```bash
python scripts/evaluate_group_strategies.py \
  --artifact artifacts/hybrid_ncf_v1.pt
```

## API chính

| Method | Endpoint | Mục đích |
|---|---|---|
| `POST` | `/auth/register` | Tạo tài khoản |
| `POST` | `/auth/login` | Đăng nhập |
| `GET` | `/movies` | Danh sách onboarding |
| `POST` | `/ratings` | Rating phim |
| `PUT` | `/users/me/preferences` | Lưu preference text |
| `POST` | `/rooms` | Tạo phòng |
| `POST` | `/rooms/{code}/join` | Tham gia phòng |
| `POST` | `/rooms/{id}/ready` | Đổi trạng thái sẵn sàng |
| `PUT` | `/rooms/{id}/constraints` | Cập nhật ràng buộc |
| `POST` | `/rooms/{id}/recommend` | Tạo recommendation run |
| `GET` | `/runs/{id}/items` | Lấy Top 10 |
| `POST` | `/runs/{id}/votes` | Vote một phim |
| `GET` | `/runs/{id}/result` | Tally và winner |

Swagger UI: `http://localhost:8000/docs`.

## Kiểm thử

Toàn bộ Python:

```bash
python -m pytest
```

Chỉ CineMatch:

```bash
python -m pytest tests/test_cinematch_*.py
```

Frontend production build:

```bash
cd frontend
npm run build
```

Test bao phủ:

- random/global temporal/per-user temporal split và ID mapping;
- ranking metric, candidate exclusion và baseline;
- metadata/history feature, text encoder và Hybrid artifact round-trip;
- group constraints, aggregation, fairness và explanation;
- onboarding → room → ready → recommend → vote → winner;
- backend phục vụ cả fallback lẫn Hybrid artifact;
- toàn bộ smoke test GGMF/GNCF cũ.

## Kết quả quick verification

Quick run chỉ chứng minh pipeline hoạt động, không dùng làm kết quả báo cáo. Kết quả gần nhất được lưu tại `outputs/cinematch/ranking_metrics.json`; mọi kết luận chính thức phải chạy full config và giữ nguyên protocol.

Kết quả full và diễn giải RQ1–RQ3 nằm tại [`docs/RESULTS.md`](docs/RESULTS.md).

## Phần nghiên cứu gốc

Các entry point sau vẫn được giữ:

```bash
python train.py --stage all --model both --quick --synthetic
python evaluate.py --config configs/quick.yaml
python predict_gui.py --headless --users 1,2,3 --top-n 10
```

Chúng phục vụ GGMF/GNCF, IPA và MO-AVG, không phải luồng sản phẩm chính. Chi tiết nằm trong [`docs/research_legacy.md`](docs/research_legacy.md).

## Giới hạn cần trình bày trung thực

- MovieLens 100K không có overview/runtime/poster đầy đủ; demo application dùng catalog mẫu, còn thí nghiệm ML dùng metadata có thật trong `u.item`.
- Preference text cho MovieLens là mô phỏng từ genre được thích trong **train**, vì dataset không có mô tả tiếng Việt thật.
- Muốn kết luận cold-start ngoài đời cần user study hoặc dữ liệu onboarding thật.
- Quick result undertrained và không đại diện cho full experiment.
- Demo profile fallback không phải mô hình Deep Learning.
- GGMF/GNCF dùng multi-hot cố định theo MovieLens user nên chỉ là research extension.

## Quy tắc Git

- `main` luôn chạy được.
- Mỗi thay đổi qua feature branch và pull request.
- Không commit `.env`, database, dataset, checkpoint, artifact, `node_modules` hoặc build output.
- Mỗi PR phải kèm test hoặc lệnh xác minh.
- Không đổi split/candidate set riêng cho từng model.
