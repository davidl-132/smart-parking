# Smart Mall Parking System (RL-First)

> **Hệ thống điều phối và hướng dẫn đỗ xe thông minh thời gian thực cho bãi đỗ xe Trung tâm Thương mại nhiều tầng (`B1–B3`), kết hợp Dự báo lưu lượng (LightGBM) và Học tăng cường có mặt nạ hành động (MaskablePPO / DQN).**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0%2B-0081A5)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-MaskablePPO%20%7C%20DQN-blue)](https://sb3-contrib.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Time--Series-brightgreen)](https://lightgbm.readthedocs.io/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/Linter-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Status: Phase 0 Ready](https://img.shields.io/badge/Status-Phase%200%20Ready-success)](./ROADMAP.md)

---

## 1. Tổng quan & Bài toán (Overview & Motivation)

Tại các bãi đỗ xe Trung tâm Thương mại (TTTM) nhiều tầng hầm, thuật toán tham lam đơn giản (như *"luôn chọn ô gần thang máy hoặc gần cổng nhất"*) thường gây ra **ùn tắc cục bộ** ở tầng `B1` và **thắt cổ chai trên các ram dốc** vào giờ cao điểm cuối tuần, khiến thời gian tìm chỗ và xếp hàng tăng vọt.

**Smart Mall Parking System** giải quyết bài toán này theo cách tiếp cận **Predictive + Prescriptive AI**:
- **Dự báo tương lai (Predictive):** Học quy luật xe đến/đi theo khung giờ từ dữ liệu bãi đỗ thực tế (Kaggle) để dự báo tỷ lệ lấp đầy 15–30 phút tới.
- **Ra quyết định toàn cục (Prescriptive — RL):** Tác nhân Học tăng cường chủ động điều tiết luồng xe giữa các tầng và khu vực, cân bằng giữa *thời gian lái xe*, *quãng đường đi bộ tới điểm đích* và *nguy cơ tắc nghẽn dài hạn*.
- **Chiến lược phát triển thực dụng:**
  - **Ô tô trước $\rightarrow$ Xe máy sau:** Chuẩn hóa bài toán trên ô tô (ô đỗ rời rạc, luồng rõ ràng) trước, thiết kế sẵn cấu hình mở rộng sang xe máy (quản lý sức chứa quy đổi / diện tích $m^2$) ngay trong [`configs/mall_layout.yaml`](./configs/mall_layout.yaml).
  - **RL-First $\rightarrow$ YOLO11-Pluggable:** Tập trung tối đa vào chiều sâu Mô phỏng & RL trước, sử dụng hợp đồng dữ liệu tách rời để cắm thêm **YOLO11 Camera Perception** ở Phase 5 mà không phải sửa lõi RL hay API.

---

## 2. Kiến trúc hệ thống (System Architecture)

Hệ thống gồm **4 lớp tách rời (Decoupled 4-Layer Architecture)**, giao tiếp thông qua các Pydantic contracts chuẩn hóa trong [`src/smart_parking/schemas.py`](./src/smart_parking/schemas.py) (`ParkingSnapshot`, `AllocationRequest`, `AllocationRecommendation`) và interface [`SlotStateProvider`](./src/smart_parking/perception/base.py).

```mermaid
flowchart TB
    subgraph L1["1. Perception Layer (SlotStateProvider)"]
        S1["SimulatedSensorProvider<br/>(Cảm biến mô phỏng — Phase 2–4)"]
        S2["YoloCameraProvider<br/>(YOLO11 + Shapely Plugin — Phase 5)"]
    end

    subgraph L2["2. Data & Forecasting Layer"]
        D1["Kaggle Parking Datasets<br/>(Birmingham / Melbourne / SFpark)"]
        D2["Arrival & Duration Model<br/>(Non-homogeneous Poisson)"]
        D3["Occupancy Forecaster<br/>(LightGBM 15–30m horizon)"]
        D1 --> D2
        D1 --> D3
    end

    subgraph L3["3. Simulation & RL Decision Layer"]
        E1["MallParkingEnv (Gymnasium)<br/>3 tầng B1–B3, ram dốc, trễ ùn tắc"]
        B1["4 Heuristic Baselines"]
        A1["RL Agents: MaskablePPO & DQN<br/>(Invalid Action Masking)"]
        D2 --> E1
        D3 --> A1
        E1 <--> B1
        E1 <--> A1
    end

    subgraph L4["4. Serving & Visualization Layer"]
        API["FastAPI + WebSocket"]
        UI["Interactive 2D Dashboard (B1–B3)<br/>So sánh trực tiếp RL vs Greedy"]
        API --> UI
    end

    S1 -->|"ParkingSnapshot (JSON)"| E1
    S2 -.->|"ParkingSnapshot (JSON)"| API
    A1 -->|"AllocationRecommendation"| API
```

---

## 3. Thuật toán & Kỹ thuật cốt lõi

### Dữ liệu & Dự báo lưu lượng (Phase 1)
- **LightGBM (GBDT):** Dự báo tỷ lệ lấp đầy trước 15–30 phút phục vụ bổ sung ngữ cảnh cho RL Agent.
- **Non-homogeneous Poisson Process:** Mô hình hóa tốc độ xe vào $\lambda(t)$ biến thiên theo giờ cao điểm, cuối tuần và sự kiện đột biến, kết hợp phân bố thời gian lưu trú thực tế theo mục đích (siêu thị, rạp phim, ăn uống).
- **Feature Engineering & Validation:** Mã hóa chu kỳ thời gian (`sin`/`cos`), biến trễ (`lag` & `rolling window`), kiểm định theo trục thời gian (Time-Series CV) tránh rò rỉ dữ liệu.

### Mô hình hóa MDP & Học tăng cường (Phase 2–3)
- **Không gian trạng thái ($S$):** Tỷ lệ trống từng khu (`12 zones`), mật độ xe trên các ram dốc `B1→B2→B3`, thông tin xe hiện tại (cổng vào, điểm đích mong muốn, thời gian trong ngày) và **tín hiệu dự báo lấp đầy từ LightGBM**.
- **Không gian hành động ($A$):** Chọn khu vực/ô đỗ đề xuất kết hợp **Invalid Action Masking** (`action_masks()`) để loại bỏ hoàn toàn các khu/ô đã kín chỗ.
- **Hàm phần thưởng đa mục tiêu ($R$):**

$$R = -\left( w_1 \cdot T_{\text{drive}} + w_2 \cdot D_{\text{walk}} + w_3 \cdot C_{\text{congestion}} \right) - P_{\text{reject}} + B_{\text{balance}}$$

- **Thuật toán RL:**
  - **MaskablePPO (`sb3-contrib`):** Thuật toán chủ lực dạng Actor-Critic với *Clipped Surrogate Objective*, *GAE* và mặt nạ hành động hợp lệ.
  - **DQN:** Mạng Q-value với *Experience Replay Buffer*, *Target Network* và *$\epsilon$-greedy* dùng làm đối chứng.
- **4 Thuật toán Baseline đối chứng:** `Random Valid`, `Greedy Nearest-Entrance`, `Greedy Nearest-Destination`, và `Least-Congested Zone`.

### Thị giác máy tính — Plugin mở rộng (Phase 5)
- **Ultralytics YOLO11 + OpenCV + Shapely:** Nhận diện ô tô từ video camera, tính **Polygon IoU** giữa bounding box và vùng đa giác từng ô đỗ, kết hợp **Temporal Smoothing** để chống nhấp nháy trạng thái trước khi xuất ra `ParkingSnapshot`.

---

## 4. Cấu hình bãi đỗ mặc định (`Urban Central Mall Parking`)

Toàn bộ cấu trúc bãi được khai báo tập trung trong [`configs/mall_layout.yaml`](./configs/mall_layout.yaml) (không hard-code trong thuật toán):

| Thành phần | Thông số mặc định |
| :--- | :--- |
| **Số tầng hầm** | 3 tầng: `B1`, `B2`, `B3` |
| **Phân khu & Sức chứa** | 4 khu/tầng (`A`, `B`, `C`, `D`) × 15 ô/khu = **180 ô ô tô** |
| **Cổng vào / Cổng ra** | `ENT-1` (tầng `B1`, trễ cơ sở `12s`) / `EXT-1` (tầng `B1`) |
| **Ram dốc nối tầng** | `B1 → B2` và `B2 → B3` (`22s` di chuyển, ngưỡng ùn tắc `4` xe, phạt `+5s/xe`) |
| **Điểm đích TTTM** | `supermarket` (gần Zone `A`), `main_atrium` (Zone `B`), `cinema` (Zone `C`), `food_court` (Zone `D`) |
| **Trọng số Reward** | `drive_time: 1.0`, `walk_distance: 0.4`, `congestion: 1.5`, `reject_penalty: 50.0`, `balance_bonus: 0.5` |
| **Loại phương tiện** | `car` (`enabled: true`, `slot_units: 1.0`), `motorbike` (`enabled: false`, `slot_units: 0.25`) |

---

## 5. Khung đánh giá & Benchmark (Kế hoạch thực nghiệm)

Ở Phase 2–3, toàn bộ các chính sách sẽ được đánh giá trên nhiều random seed và 3 kịch bản lưu lượng (*Ngày thường*, *Cuối tuần cao điểm*, *Sự kiện đột biến*), kèm **Ablation Study** (so sánh `MaskablePPO` có vs. không có dự báo LightGBM):

| Policy / Agent | Avg Drive Time (s) | Avg Walk Distance (m) | Avg Congestion Delay (s) | Rejection Rate (%) |
| :--- | :---: | :---: | :---: | :---: |
| Random Valid | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* |
| Greedy Nearest-Entrance | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* |
| Greedy Nearest-Destination | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* |
| Least-Congested Zone | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* | *Pending (Phase 2)* |
| DQN | *Pending (Phase 3)* | *Pending (Phase 3)* | *Pending (Phase 3)* | *Pending (Phase 3)* |
| **MaskablePPO + Forecast** | *Pending (Phase 3)* | *Pending (Phase 3)* | *Pending (Phase 3)* | *Pending (Phase 3)* |

---

## 6. Cài đặt & Kiểm thử nhanh (Quickstart)

Yêu cầu: **Python 3.11+** và **[`uv`](https://docs.astral.sh/uv/)**.

```powershell
# 1. Cài đặt dependencies cốt lõi + công cụ phát triển (pytest, ruff, ipykernel)
uv sync

# 2. (Tùy chọn theo từng Phase sau này)
# Cài thêm FastAPI + WebSocket cho Phase 4:
uv sync --extra api
# Cài thêm YOLO11 + OpenCV + Shapely cho Phase 5:
uv sync --extra vision

# 3. Chạy kiểm thử và kiểm tra chất lượng code
uv run pytest -v
uv run ruff check src tests
```

---

## 7. Cấu trúc thư mục

```text
smart-parking/
├── app/                        # Giao diện 2D trực quan hóa đa tầng (Phase 4)
├── configs/
│   └── mall_layout.yaml        # Cấu hình bãi 3 tầng, ram dốc, điểm đích & trọng số reward
├── data/
│   ├── raw/                    # Dữ liệu gốc Kaggle (bị ignore trên Git)
│   └── processed/              # Dữ liệu đã làm sạch & tham số phân bố lưu lượng
├── models/                     # Model checkpoints (LightGBM, DQN, MaskablePPO)
├── notebooks/                  # EDA & phân tích thử nghiệm
├── src/smart_parking/
│   ├── __init__.py
│   ├── schemas.py              # Pydantic contracts (ParkingSnapshot, AllocationRequest, ...)
│   ├── config.py               # Loader & validator cho mall_layout.yaml
│   ├── perception/             # SlotStateProvider interface (Sensor / YOLO11 plugin)
│   │   ├── __init__.py
│   │   └── base.py
│   ├── forecasting/            # Mô hình hóa Poisson & dự báo LightGBM (Phase 1)
│   ├── env/                    # Môi trường mô phỏng Gymnasium (Phase 2)
│   ├── agents/                 # Baselines & RL Agents (Phase 2–3)
│   ├── evaluation/             # Benchmark, Stress Test & Ablation Study (Phase 3)
│   └── api/                    # FastAPI + WebSocket serving (Phase 4)
├── tests/
│   └── test_setup.py           # Smoke tests cấu hình, schema & thư viện cốt lõi
├── CONTRIBUTING.md             # Quy ước nhánh Git, Conventional Commits & PR checklist
├── ROADMAP.md                  # Lộ trình chi tiết 16 tuần & hướng dẫn teamwork
└── pyproject.toml
```

---

## 8. Tiến độ & Lộ trình phát triển

- [x] **Phase 0 — Khởi tạo & Kiến trúc nền:** Cấu trúc repo chuẩn, hợp đồng dữ liệu Pydantic, cấu hình 3 tầng `B1–B3`, môi trường `uv`, smoke tests & Ruff lint.
- [ ] **Phase 1 (Tuần 1–4) — Dữ liệu & Dự báo:** EDA dữ liệu Kaggle, mô hình hóa Poisson arrival/duration và huấn luyện LightGBM dự báo 15–30 phút.
- [ ] **Phase 2 (Tuần 5–8) — Môi trường Mô phỏng & Baselines:** Xây `MallParkingEnv` (`Gymnasium`), mô hình trễ ram dốc và 4 Baseline.
- [ ] **Phase 3 (Tuần 9–12) — Huấn luyện RL & Benchmark:** Huấn luyện `DQN`, `MaskablePPO`, tinh chỉnh Reward & thực hiện Ablation Study.
- [ ] **Phase 4 (Tuần 13–14) — Backend & Demo 2D:** FastAPI + WebSocket + trực quan hóa 3 tầng `B1–B3` so sánh trực tiếp RL vs Greedy.
- [ ] **Phase 5 (Tuần 15 — Optional Plugin) — YOLO11 Camera:** Triển khai `YoloCameraProvider` nhận diện ô đỗ từ video qua `SlotStateProvider`.
- [ ] **Phase 6 (Tuần 16) — Đóng gói & Deploy:** Docker hóa, cập nhật số liệu & GIF demo, deploy lên Hugging Face Spaces / Render.

> **Đọc thêm:** Xem chi tiết từng tuần, định hướng mở rộng sang **xe máy** và cách phân công **Teamwork (2–3 người)** tại [`ROADMAP.md`](./ROADMAP.md) và [`CONTRIBUTING.md`](./CONTRIBUTING.md).
