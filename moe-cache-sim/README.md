# MoE Expert Offload Cache Simulator

Rust 표준 라이브러리만 사용하는 SSD 기반 MoE 전문가 오프로딩 캐시 시뮬레이터입니다. 외부 크레이트 의존성이 없습니다.

## 캐시 정책

- **LRU**: 가장 오래 사용되지 않은 전문가를 evict
- **LFU**: 가장 적게 사용된 전문가를 evict (동률 시 최신성)
- **BELADY-OPT**: 미래 사용 시점이 가장 먼 전문가를 evict (오프라인 최적, 상한용 — 배포 불가)
- **PREDICTOR**: 과거 접두사만으로 학습하는 인과적 정책. expert 전이(prev → current)의 EMA 마르코프 모델을 학습하고, recency/frequency와 함께 후보 점수를 계산해 최저 점수를 evict. 미스율이 spikes하면(예: 도메인 전환) 예측 가중치를 낮춰 recency/frequency 기반으로 재학습

PREDICTOR는 미래 접근 정보를 일절 사용하지 않으며, 접두사 결정성 테스트로 이를 검증합니다.

## 워크로드

- Zipf (s=1.1)
- 순차 접근 (cycle over all experts)
- 급격한 도메인 전환 (두 절반이 서로소인 expert id 범위의 Zipf)
- 균일 무작위

## 측정 항목

- 캐시 적중률
- SSD 읽기량 (바이트/읽기 횟수)
- 예상 추론 지연 시간: RAM hit 100ns, SSD miss 5µs + 전송시간(size / 3.5GB/s)

## 실행

```bash
cargo test          # 단위/통합 테스트 30개
cargo run --release # 4개 워크로드 × 4개 정책 비교 리포트 출력 (report.txt 저장)
```

## 솔직한 결과 노트

리포트는 PREDICTOR가 LRU보다 비효율적인 경우도 숨기지 않고 명시합니다.

- 랜덤 워크로드: PREDICTOR가 LRU보다 약간 비효율 (SSD 읽기 +2.71GB, 적중률 -0.004%p)
- Zipf: LFU가 PREDICTOR보다 여전히 우세
- 순차 워크로드: 인과적 정책 전부 0% 적중 (Belady만 미래 지식으로 4.39%)
- 도메인 전환: LFU가 2단계에서 12.32%까지 붕괴하는 반면 PREDICTOR는 80.44% 유지
