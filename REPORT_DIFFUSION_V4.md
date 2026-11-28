# Diffusion V4 — P2 위의 RDNA2 최적화 검증

> 상태: 조사·구현·측정·시각 검증 및 산출물 작성 완료. 실제 이득, 미달 목표, 탈락 후보를 구분하여 최종 판정했다.
>
> 작업일: 2026-11-28 (Asia/Seoul)
> 작업장: ~/rdna2-diffusion-sage-hip
> 브랜치: main
> 베이스 / 검증 시 HEAD: c767a6b

## 1. 목표와 적용 범위

P2 사인오프 수치는 Qwen 960×640 / 8-step 9.3616 s, 기존 GPU prefix cache 8.5238 s (당시 n=1), MOSS 768×1152 / 4-step 3.6723 s, Idol 24-block 0.9829 s/pass였다. 기존 208개 HIP 커널의 spill은 0이었다. 과거 수치는 맥락이며, 이번 성능 판정은 같은 최종 바이너리를 사용하는 P2/v4 대칭 비교로 한다.

원본 랩, github-export, rdna2-study 작업장은 읽기 전용으로 참조했다. 모든 코드·빌드·캐시·결과는 위 전용 작업장에 두었다. GPU 자식 프로세스는 bubblewrap으로 전체 루트를 읽기 전용 마운트하고 이 작업장만 쓰기 가능하게 실행했다. GPU 작업은 단일 소유자의 직렬 큐에서 실행한다. 시작 VRAM <100 MiB, 종료 <50 MiB, 모드 전환 시 release_cpp_scratch(), synchronize(), empty_cache(), peak reset을 유지한다.

기존 v3/P2 API와 기본 모드는 보존했다. 새 기능은 명시적 v4 API/모드이며 원본 랩에 설치하거나 기본값으로 승격하지 않았다.

### 최종 판정

- **실용적인 추가 이득:** Qwen exact CPU-half/GEMM denoiser는9.4461→8.8161 s,6.669% 감소했고 latent는 P2와 byte-identical이다. VAE lowering을 함께 쓰면 warmed request는12.4164→10.1168 s,18.521% 감소했다.
- **VAE:** 고정 latent24블록에서2.6463→0.9135 s,paired2.896×,24/24 승리다. floating RGB PSNR75.078 dB이며 시각 시트에서 구조 차이는 관찰되지 않았다. pixel equality 경로는 아니다.
- **D128 Sage2-style v4:** 연산자와 Qwen/MOSS denoise는 빨라졌으나 최종 디테일이 바뀐다. Qwen RGB32.50 dB, MOSS17.79–18.42 dB다. 품질 동등으로 승격하지 않고 명시적 실험으로 유지한다.
- **0-ULP GEMM:** Qwen 두 형태만 AUTO로 선택했다. projection은 약7–9% paired 이득, up은 대부분 약0.5–0.7%이며 scalar/no-bias는 동률이다. 76–84 TOPS 목표는 미달이다.
- **Idol:** D64 v4는0.9794→1.0655 s/pass로8.8% 느리다. 50-step도99.0472→107.1956 s로8.23% 느리고 두 v4 arm 모두 역사 이미지 가드0.45에 대해0.9243으로 실패했다. RePo fusion도28/28 실제 입력의0-ULP 가드를 실패했다. 모두 채택 제외다.
- **MOSS512:** P2 strided가 HND보다24.768 ms 느린 것을 재현했다. BSHD 출력 복사 제거만으로는 해결하지 못했다. 마지막 명시적 short dispatch는 P2 대비 denoise1.040680→1.009709 s(−2.976%), 전체 tensor byte-identical이다. 그러나 HND 대조·VAE의 큰 지연 표본과 전체 요청 회귀가 남아 완전 해결·기본 승격은 보류한다.

## 2. 단일 프로즌 빌드와 검증 방법

최종 freeze manifest:
[results/v4_final_build/frozen_manifest.json](results/v4_final_build/frozen_manifest.json)

SHA256: a234e9894fb7609711df9418fbea8a449f4bae0f8c3335b754e0c6f3ff731d75

원래 소스, Python harness, 네이티브 라이브러리, C++ ABI manifest 등62개 파일과 Git branch/HEAD를 고정했다. Qwen/MOSS/Sage/GEMM/VAE/Idol의 원래 최종 비교와 MOSS 원인 계측은 이 snapshot의 시작/종료 검사를 통과했다. 각 ABBA 안에서 소스나 binary를 바꾸지 않았다.

추가 MOSS exact output-layout 검증은 **같은 native build**를 사용한다. 원래 실행을 모두 끝낸 뒤 MOSS harness에 명시적 모드 하나를 추가하고 bench/bench_moss_layout_v4.py를 추가한 별도63-file snapshot을 만들었다. 기존 manifest를 덮어쓰지 않았다.

- BSHD 검증 snapshot: [results/v4_moss_bshd_freeze/frozen_manifest.json](results/v4_moss_bshd_freeze/frozen_manifest.json)
- BSHD snapshot SHA256: 0ca041312bdca34a1419ccc75403eb89de946f33b625969d20a99be27914ff57
- 전환 증거: [transition.json](results/v4_moss_bshd_freeze/transition.json), [원래 manifest 마지막 검사](results/v4_moss_bshd_freeze/prior_manifest_final_check.json)
- 변경된 기존 파일은 bench/bench_moss_e2e.py 하나, 추가된 파일은 위 microbench 하나다. 모든 src 파일, native .so, build.sh, C++ ABI manifest, Git branch/HEAD는 원래 snapshot과 동일하다. HIP/C++ 재빌드는 하지 않았다.
- 추가 시험의 A/B는 모두 이63-file snapshot을 사용한다. 과거와 새 모델 측정값을 섞어 하나의 ABBA로 만들지 않는다.

마지막 short-dispatch 검증에는 같은63개 파일의 최종 snapshot을 사용했다.

- **현재 최종 manifest:** [results/v4_moss_short_freeze/frozen_manifest.json](results/v4_moss_short_freeze/frozen_manifest.json)
- **현재 SHA256:** f57c4b65d01a8893825ec4d1224b5528286249731c63f34395e385b24d507253
- [마지막 전환 증거](results/v4_moss_short_freeze/transition.json): BSHD snapshot 대비 bench/bench_moss_e2e.py 하나만 바뀌었다. 기존 모드 dispatch와 BSHD guard AST를 보존했고, 원래62-file snapshot의 모든 src/native/build 파일과 Git identity가 여전히 같다.
- 추가3-job 실행 계획은 [results/v4_moss_short_plan.json](results/v4_moss_short_plan.json)이다. 512만 사전 선언한 ABBA/BAAB 두 블록을 사용하고 HND 대비 ABBA도 따로 둔다.

따라서 **주 성능 판정에 사용한 최종 v4 native build는 하나이고, 명시적으로 보존한 harness snapshot은 세 개**다. 서로 다른 snapshot의 측정 arm을 섞지 않았다. 보관 P2 바이너리와의 호환성 보조 시험은 별도로 남겼으며, GEMM 주 성능 판정은 같은 최종 .so 안의 P2/v4 entry 비교만 사용한다. 결과·보고서·시각 시트는 freeze 밖에 두었으며, 각 측정 중 freeze 대상 파일은 수정하지 않았다.

[최종 빌드 감사](results/v4_final_build/final_build.json):

| HIP 파일 | 커널 수 | VGPR/SGPR spill | scratch | warning |
|---|---:|---:|---:|---:|
| attention_v3 | 54 | 0 / 0 | 0 | 0 |
| attention_v4 | 26 | 0 / 0 | 0 | 0 |
| diffusion (P2 + GEMM 후보) | 229 | 0 / 0 | 0 | 0 |
| idol_attention_v3 | 18 | 0 / 0 | 0 | 0 |
| sage_flash_d64_v2 | 3 | 0 / 0 | 0 | 0 |
| 합계 | 330 | 0 / 0 | 0 | 0 |

C++ 확장은 실제 재컴파일했다: -Wall -Wextra -Werror, compile_reused=false, compile/link stderr 모두 0 bytes. 첫 감사에서는 재사용한 오브젝트 때문에 새 로그 디렉터리에 컴파일 stderr가 없어서 실패했다. 실패 로그를 보존하고 실제 재컴파일 후 통과했다. 빈 로그를 임의로 만들어 통과시키지 않았다.

소유한 HIP/C++ 빌드의 warning0과 upstream runtime stderr는 구분한다. Triton의 warmup용 hip_utils.c 컴파일에서는 _POSIX_C_SOURCE 재정의 경고가 관측됐고, MIOpen은 gfx1030용 optional CK grouped-conv library가 없다는 runtime 경고를 출력했다. 이를 소유 커널의 컴파일 경고로 세거나 로그에서 숨기지 않았다. 원본 라이브러리를 수정하지 않았다.

GPU: AMD Radeon RX 6900 XT / gfx1030. Python 3.12.14, PyTorch 2.12.0+rocm10.2.0a20261011, HIP 7.17.26405. Qwen과 MOSS가 동일 torch 빌드를 사용하며 Idol은 MOSS 패키지를 읽기 전용 .pth로 사용한다. 클록·전력 설정은 변경하지 않았다.

필수 환경:

- PYTHONDONTWRITEBYTECODE=1
- MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0
- MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0

연산자 비교는 24블록의 ABBA/BAAB 교대 순서이며 각 슬롯 반복 및 모든 원시 표본을 보존한다. 각 블록의 A 평균 / B 평균 비율 중앙값을 paired ratio로 쓴다. 전체 중앙값의 비와 혼동하지 않는다. 모델 E2E는 사전에 고정한 warmup 행을 포함하여 전부 저장하고, 각 비교마다 ABBA 한 블록(A 2회/B 2회)을 사용한다. VAE는 동일 latent의 별도 24블록 비교다. E2E 한 블록에 통계적 신뢰구간이나 장기 성능 보장을 부여하지 않는다.

## 3. Sage2-style INT8 PV: 수학과 구현

구현: src/rdna2_attention_v4.hip, src/rdna2_sage2_cpp.inc.
상세 증명·레이아웃·가드는 [docs/v4_attention_design.md](docs/v4_attention_design.md)에 있다.

이 구현은 SageAttention의 V smoothing 및 두 단계 온라인 rescale 발상을 RDNA2의 INT8 sdot4에 맞춘 것이다. 공식 SageAttention2++는 FP8 입력의 PV와 FP16 누산 Tensor Core 명령을 사용한다. 이 코드는 그 CUDA 구현을 그대로 이식한 것이 아니다. [SageAttention2++ 원문](https://arxiv.org/html/2505.21136v1), [SageAttention2 V smoothing 부록](https://arxiv.org/html/2411.10958v5#A3).

### V 채널 평균 분리

각 head/channel에서 key 축 전체의 평균을 μ라 두고 V = μ + R로 분리한다.

정규화된 attention의 행합은 1이므로 실수 연산에서:

    softmax(QKᵀ) V = μ + softmax(QKᵀ) R

R은 64-key 타일·채널별 scale로 [-127,127]에 양자화한다. μ는 마지막에 한 번 복원한다. 이 구조는 큰 공통 V 평균에 확률 양자화 오차가 곱해지는 것을 줄인다. 부동소수점·양자화 때문에 일반 입력에 대해 P2와 비트 동일하다는 주장은 하지 않는다.

### 음수 없는 확률의 8-bit 범위 보존

타일의 score 최댓값 r에서 p_j = 2^(score_j-r), u_j = RNE(255 p_j)로 두면 u는 [0,255]를 모두 사용한다. signed sdot4에는 u-128을 넣는다. byte XOR 0x80은 이 signed 표현을 만든다.

핵심 항등식:

    Σ u_j vq_j = sdot4(u_j - 128, vq_j) + 128 Σ vq_j

핸드오프 식의 보정 부호는 위와 같이 **플러스**여야 한다. u=0일 때 -128Σvq +128Σvq=0이 되는 것으로도 확인할 수 있다. [0,127]에 확률을 압축하지 않아서 정밀도를 한 비트 버리지 않는다. 64항의 보정된 누적 절댓값 상한은 64×255×127=2,072,640이다. INT32 범위와 FP32의 정수 정확 표현 범위 안에 있다.

### 두 단계 온라인 rescale

기존 전체 누적 최대 m, 분모 l, residual numerator A에 새 타일 최대 r가 들어오면:

    m_new = max(m,r)
    α = 2^(m-m_new), β = 2^(r-m_new)
    l_new = α l + β Σ p_j
    A_new = α A + β scale_v (Σ u_j vq_j) / 255
    output = μ + A_final / l_final

타일 내부에서 local maximum에 맞춰 u를 만들고, 타일 합을 전체 maximum으로 다시 rescale한다. 분모는 양자화된 u의 합이 아니라 FP32 p의 합을 사용한다.

D128 main kernel은 BM128/BN64, D64는 탐색 후 BM64다. D128 noncausal/causal은 245/252 VGPR, 24 KiB LDS, 컴파일러 추정 4 waves/SIMD다. D64는 105/109 VGPR, 8 KiB LDS, 8 waves/SIMD다. 모두 spill 0. D64의 BM64 변경은 후보 자체를 개선했지만 P2를 앞서지는 못했다.

### 최종 연산자 수치

최종 결과: [results/v4_final_sage.json](results/v4_final_sage.json). 71개 가드 통과, 각 형태24블록, 슬롯당4회 반복. 모든 표본을 보존했다.

| 형태 | P2 ms | v4 ms | paired P2/v4 | v4 승리 |
|---|---:|---:|---:|---:|
| Qwen_cached_2400x4964_D128 | 8.918523 | 8.306205 | 1.073781× | 24/24 |
| MOSS512_S1061_D128 | 0.791628 | 0.783230 | 1.012591× | 24/24 |
| MOSS768_S3493_D128 | 6.673630 | 6.093561 | 1.095128× | 24/24 |
| Idol_S12294_D64 | 23.848273 | 27.206819 | 0.876590× | 0/24 |

D128의 이득은 최종 고정 빌드에서 반복됐다. D64는 24블록 전부 느려서 가속 경로로 채택하지 않는다. Operator-level NRMSE 통과는 최종 이미지 품질 판정을 대신하지 않는다.

## 4. 0-ULP GEMM: 검증한 가설과 보수적 선택

상세 실험/ISA: `experiments/v4_gemm/README.md`.

P2 커널 본문은 유지하고 후보를 별도 include/entry point로 추가했다. FP32 epilogue의 곱셈·FMA 순서, scale/bias 처리, INT32 누적을 기존 경로와 비교한다. FP16/BF16, residual, separate-FMA 및 미선택 형태는 AUTO에서 P2로 돌아간다.

| 후보 | 변경 | 탐색 판단 |
|---|---|---|
| 1–4 | full/rolling prefetch, XOR/padded LDS | 대부분 느려서 채택하지 않음 |
| 5–8 | M 또는 N 축 타일 확장 | 대부분 느려서 채택하지 않음 |
| 9 | 256×256 타일, 1024 threads, 64 KiB LDS | Qwen projection M2400에서만 선택 |
| 10 | P2 형태/스케줄 유지, LDS-only barrier | Qwen up M4964에서만 선택 |
| 0 | 원래 P2 | 나머지 AUTO 경로 |

ID10의 barrier 변경은 전역 동기화를 일반적으로 지워도 된다는 주장이 아니다. 이 커널은 A/B/scale/bias를 읽기만 하고 C는 각 thread가 epilogue에서 독립적으로 쓴다. wave 간 통신은 LDS뿐이다. LDS 완료 대기 lgkmcnt(0), convergent s_barrier, compiler memory clobber를 보존하며 불필요한 global L0 invalidation을 없앴다. ISA에서는 buffer_gl0_inv가 P2의 두 static sites에서 0으로 줄었고 dot/LDS instruction counts는 같다. compiler clobber에 따른 다른 wait 변화도 있으므로 단순히 두 명령 삭제만으로 설명하지 않는다.

큰 타일은 데이터 재사용을 높이지만 tail·workgroup 크기·LDS·동시 독립 workgroup 수의 비용도 갖는다. 이 resource packing 설명은 측정한 stall attribution이 아니라 컴파일 결과에서의 추론이다. 채택/거절 근거는 실제 대칭 시간 측정이다.

Host launch guard는 wide 후보의 실제 workgroup/thread 수를 사용해 UINT32 global work-item 한계를 검사하도록 수정했다. 이 수정 전후의 device ELF는 byte-identical이며 host 경계 검사만 바뀌었다. 최종 raw guard에는 큰 차원의 6개 경계 거부 사례를 포함한다.

최종 AUTO 선택:

- (M,N,K)=(2400,4096,4096): ID9
- (M,N,K)=(4964,24576,4096): ID10
- 그 밖: ID0/P2

선택 형태의 scalar/per-column B scale × bias 유/무를 동일 최종 .so 안의 P2/v4 진입점으로 비교했다. 각 행24블록, 모든 출력0-ULP다.

| 선택 형태/ID | B scale | bias | P2 ms | v4 ms | paired P2/v4 | 승리 |
|---|---|---|---:|---:|---:|---:|
| Qwen_proj_2400 / 9 | per-column | 없음 | 1.470442 | 1.381740 | 1.073942× | 24/24 |
| Qwen_up_4964 / 10 | per-column | 없음 | 14.834171 | 14.755997 | 1.005952× | 24/24 |
| Qwen_proj_2400 / 9 | scalar | 없음 | 1.483551 | 1.366102 | 1.089397× | 24/24 |
| Qwen_up_4964 / 10 | scalar | 없음 | 14.741664 | 14.734852 | 1.000920× | 14/24 |
| Qwen_proj_2400 / 9 | per-column | 있음 | 1.483115 | 1.368322 | 1.082683× | 24/24 |
| Qwen_up_4964 / 10 | per-column | 있음 | 14.862598 | 14.760111 | 1.006898× | 24/24 |
| Qwen_proj_2400 / 9 | scalar | 있음 | 1.485421 | 1.374460 | 1.081003× | 24/24 |
| Qwen_up_4964 / 10 | scalar | 있음 | 14.783162 | 14.712346 | 1.005256× | 24/24 |

ID9 projection은 네 epilogue에서 모두24/24 승리다. ID10 up의 scalar/no-bias는 14/24, paired1.000920×로 사실상 동률이며 속도 이득을 주장하지 않는다. 다른 세 epilogue는24/24, 약0.53–0.69% 이득이다. 선택된 두 형태 외에는 P2를 유지한다.

Default per-column/no-bias의 ID9는58.282 TOPS, ID10은67.727 TOPS다. bias/scale 차이에 따라 수치가 달라진다. v4_final_gemm_samebuild*.json 네 파일이 주 성능 근거이며, v4_final_gemm*.json의 보관 P2 바이너리 비교는 연속성·정확성 보조 자료다. 전체28행에서 손실/동률을 숨기지 않고 experiments/v4_gemm/README.md와 원시 JSON에 남겼다.

**76–84 TOPS 목표는 달성한 것으로 기록하지 않는다.** 탐색 최대 처리량과 제한적 형태별 이득을 분리해 보고한다. 스케줄 확장·prefetch가 대부분 회귀였다는 사실도 원시 자료와 함께 남긴다.

## 5. Qwen의 비-GEMM 구간과 VAE

상세 프로파일: [bench/v4_profile_notes.md](bench/v4_profile_notes.md).

현재 P2를 계측한 8-step Qwen은 전체 event span 9419.18 ms 중 GEMM 5047.02 ms, attention 2509.30 ms다. 32개 FP32 prefix의 GPU→CPU 복사 event 구간은 607.45 ms, 그 외 put bookkeeping은 100.14 ms다. 복사 event에는 동기화 대기가 포함될 수 있어 순수 PCIe 전송 시간/대역폭이라고 해석하지 않는다.

FP16 CPU prefix cache는 기존 pinning, offload stream, prefetch/wait, staging reuse, batch repetition, free 수명 계약을 상속한다. 이미 FP16을 소비하는 attention에만 명시적으로 적용한다. 일반 FP32 SDPA를 위한 무손실 캐시라고 부르지 않는다.

8-step 기록: 32 puts, 224 prefetch/takes, 1 fill +7 cache hits. 저장량 2,688,548,864 →1,344,274,432 bytes, staging 84,017,152 bytes. sampler 종료 후 retained slots, stored/staging bytes, pending transfers가 모두 0인지 검사한다. 실측 peak GPU allocation이 같다면 메모리 peak 감소라고 쓰지 않는다.

초기 탐색 프로파일에서 VAE의716 Conv3d calls는2177.91 /2628.78 ms(82.85%)를 차지했다. 최종 frozen VAE 진단에서는2182.595615 /2700.512451 ms(80.8215%)였다. 둘은 계측 구간이며 아래 별도24블록의 decode-only 성능 추정과 구분한다. CUDA input/weight의 temporal 길이=1, temporal stride/dilation=1, temporal padding=0, 같은 dtype일 때 spatial Conv2d로 내릴 수 있다. 수학적 연산은 같지만 라이브러리 reduction schedule이 달라져 floating output은 비트 동일하지 않다.

--vae-conv2d-v4는 명시적 v4 decode 구간에서만 적용되며 context exit에서 원래 F.conv3d를 복원한다. exact denoiser 모드는 VAE 옵션과 무관하게 P2 latent의 byte equality를 요구한다. VAE 출력은 별도로 RGB PSNR/RMSE, alpha 차이, 시각 AB를 기록한다.

첫 Conv2d VAE 호출에는 compile/tune과 실제 계산·초기화를 포함해 약13.7–13.9 s의 cold decode 지연이 관측됐다. compiler overhead만 따로 측정한 값은 아니다. 최종 steady-state 비교는 양쪽 rank를 미리 warmup한다. 이 cold cost를 숨기거나 안정 상태 이득에 포함하지 않는다. decode-only wall_s와 CPU 이미지 capture를 포함한 wrapper_wall_s도 분리한다.

## 6. MOSS512와 Idol 병목

MOSS S1061/S3493의 HND-contiguous와 P2-strided를 BHSD/BSHD-view로 비교한 최종24블록 micro는4개 조합 모두 strided24/24 승리, byte-identical이었다. S1061 BHSD는0.959614→0.798027 ms, BSHD-view는1.027916→0.809329 ms였고 cold call에서도 strided가 앞섰다. 그러나 실제512² 모델은 HND1.013030 s, P2-strided1.037798 s로 방향이 반대였다. 단독 operator latency를 호출 횟수만큼 곱해 모델 가속을 확정하는 방식은 이 사례에서 틀린다.

두 모델 경로 모두 GEMM672회, ConvRot act0 504회, SiTU168회, attention176회(1061길이168회+37길이8회)이며 fallback0이다. C++에는 S37 전용 분기나 입력 tensor 값을 읽는 validation sync가 없다. scratch는 성장 후 재사용하며, strided K/V half buffer의 추가13,037,568 bytes만으로 회귀 원인을 단정할 수 없다.

원래 freeze의 실제 모델 진단에서 FP32 입력 layout은 S1061에 대해 stride[3259392,128,3072,1]336회, stride[9778176,128,9216,1]168회였고 S37도 같은2:1 구조였다. Q/K의 dense BSHD view와 V의 fused-QKV slice라는 역할 해석은 모델 소스에 근거한 추론이다. 관측한 descriptor와528/528 입력 cast coverage는 직접 기록값이다.

계측된 attention inclusive는 HND193.119824→strided141.863120 ms로51.256704 ms 줄었으나 direct INT8 GEMM category는638.881377→698.793501 ms로59.912124 ms 늘었다. 두 strided 행 모두 같은 방향이며, GEMM 네 형태의 호출 수는 각각168회로 같다. F.linear inclusive는550.650948→549.596697 ms로 거의 같았다. SiTU ffn_down(M1061,N3072,K8192)은 F.linear 바깥에서 실행되므로 주목할 위치지만, 이 profiler는 GEMM 형태별 event 시간을 저장하지 않아60 ms 전부를 해당 형태에 확정 배당할 수 없다. cache/allocator/dispatch 영향도 아직 가설이다.

한 strided 계측 행은 total1426.751 ms로 길었고 unclassified 구간도 커졌다. 이 표본도 보존했다. 계측 시간은 원인 범위를 좁히는 자료이며 깨끗한 E2E ABBA의 속도 수치를 대체하지 않는다. inclusive attention과 그 안의 copy 시간을 다시 더하지 않았다. unclassified 전체를 output-copy 비용이라고 해석하지 않았다. [진단 집계](results/v4_final_moss512_diagnostic_summary.json).

두 기존 경로는 모두 contiguous BHSD output을 반환하므로 downstream transpose/reshape에서 복사를 수행한다. 기존 native P2 API의 bshd_output=True로 동일한 논리 BHSD 값을 BSHD storage에 쓰는 별도 후보를 시험했다. 실제 관측과 같은 mixed-stride 입력의 micro는 S37/210/1061/3493/3666 모두24/24블록 빠르고 byte-identical이었다. S1061 attention+consumer는0.845337→0.815404 ms,paired1.039083×였다.

그러나 모델에서는512² HND1.013541→BSHD1.061083 s로 후보가4.69% 느렸고 단거리 gap을 닫지 못했다. P2-strided1.083589→BSHD1.045911 s 비교에는 P2의1.120394 s 표본이 포함돼 있어 안정적 개선으로 확대하지 않는다. 768은3.664928→3.664959 s로 동률, anime는3.947699→3.950543 s로 소폭 느렸다. 세 workflow 모두 전체 latent/image shape·dtype·바이트와 max_abs0를 통과했지만, **BSHD를 성능 개선 모드로 승격하지 않는다.**

### 최종 short-dispatch 결과

hip_full_sage_v4_short_situ는 H24/D128, Sq=Sk∈{37,1061}에서 기존 P2 HND를 선택하고 다른 지원 형태에서는 기존 P2 strided BHSD를 사용한다. 모든 GEMM은 원래 P2 entry + separate_fma=True다. 새 native kernel 가속이나 새로운 근사 연산은 아니다.

CPU 검토는 기존140개 attention route 비교,24개 predicate 경계,15개 GEMM selector 사례,14개 전체 tensor/coverage 사례를 통과했다. 기존 BSHD guard AST도 그대로다. 실제 GPU3개 workflow의30행을 모두 보존했고, 후보마다 attention176회/GEMM672회/native SiTU168회, base_int8=0, fallback0을 확인했다. HND/strided 횟수는512에서176/0,768에서8/168,anime에서0/176이다. 전체 latent/image의 shape·dtype·바이트·max_abs0 및 512 HND 출력과의 일치도 통과했다. 여기서 GPU 검증한 새 MOSS 모드는 _situ 버전이며 non-SiTU 버전은 CPU route 검토 범위다.

| 최종 비교 | A denoise | Short denoise | 관찰 |
|---|---:|---:|---|
|512 P2, 두 블록 pooled A4/B4|1.040680 s|1.009709 s|2.976% 감소|
|512 첫 ABBA|1.045062 s|1.007508 s|3.593% 감소|
|512 둘째 BAAB|1.036298 s|1.011911 s|2.353% 감소|
|512 HND 별도 ABBA|1.164139 s|1.507095 s|29.460% 느림; 큰 지연 표본 보존|
|768 P2 ABBA|3.664124 s|3.671165 s|0.192% 느림|
|anime P2 ABBA|4.282289 s|3.999534 s|같은 native 경로의 변동; 가속 성과로 세지 않음|

512의 P2 대비 denoise는 두 balanced block 모두 줄었고 scratch는18.665→6.232 MiB다. **이 범위의 약31 ms 감소는 확인했지만 단거리 전체 지연의 완전 해결로 판정하지 않는다.** 별도 HND 대조에는 A1.302909/A1.025369, B2.009999/B1.004192 s가 들어 있으며 원인을 확정할 수 없다. 빠른 표본만 선택하거나 해당 블록을 다시 돌려 대체하지 않았다.

512 후보의 VAE 한 행도0.308014 s로 길었다. 이를 포함한 P2/short pooled denoise+VAE는1.103631→1.123254 s(+1.778%), warmed request는1.210278→1.308696 s(+8.132%)다. 따라서 전체 pipeline/request가 빨라졌다는 주장도 하지 않는다. 구현상 VAE는 양쪽이 동일하며, 그 긴 표본의 원인을 short dispatch라고 단정하지도 않는다.

anime는 HND 선택0회, strided176회로 양쪽 같은 P2 계산 경로다. 실제 A denoise[3.956447,4.608130], B[3.953780,4.045287] s의 차이를 코드 최적화 성과라고 세면 안 된다. 이 표본들은 해당 실행의 변동을 보여준다.

Short 모드는 **정확성 검증을 통과한 명시적 실험 옵션**으로 남기고, 전체 요청 성능의 기본 승격은 보류한다. 이 고정3-job 검증 뒤 추가 GPU 튜닝은 하지 않았다.

근거: [최종 short 집계](results/v4_moss_short_analysis.json), [BSHD 집계](results/v4_moss_bshd_analysis.json), [short 실행 큐](results/v4_moss_short_queue/jobs.json), 분석 전 고정 계획 (`experiments/v4_moss_short/trial_plan.json`).

Idol 24-block 프로파일은 984.086 ms/pass 중 attention 606.704 ms, Linear 266.508 ms (27.08%)였다. 주 MLP up/down은 이미 FP16이다.

| Idol 연산 | Calls | 합계 event ms |
|---|---:|---:|
| MLP down, 12294×4096→1024, FP16 | 24 | 80.109 |
| MLP up, 12294×1024→4096, FP16 | 24 | 73.332 |
| QKV, 12294×1024→3072, FP16 | 24 | 55.356 |
| Attention out, 12294×1024→1024, FP16 | 24 | 20.290 |
| RePo gate/content, 1024→128, FP32 | 48 | 13.671 |

RePo 두 biasless Linear를 N=256 한 번으로 합치는 후보는 28/28 실제 모듈 입력의 byte comparison을 실패했다. 최대 gate 차이는 2.14577e-5, content 차이는 1.38283e-5다. 원래 두 출력을 반환하는 fail-closed fallback으로 전체 출력 hash는 보존됐지만 이것은 fusion 정확성 통과가 아니다. 후보 timing은 실행하지 않았고 속도 이득을 주장하지 않는다. 28 MiB packed weights는 해제됐다.

## 7. 최종 E2E·화질·시각 시트

실행 계획: [results/v4_final_e2e_plan.json](results/v4_final_e2e_plan.json).
사전 분석 규칙: [results/v4_final_e2e_analysis_protocol.json](results/v4_final_e2e_analysis_protocol.json).
모든 원시 행과 계산 규칙을 보존한 집계: `results/v4_final_e2e_analysis.json`.

시간 표의 단위는 초다. denoise는 sampler 구간, VAE는 decode 구간, 두 단계 합은 이 둘의 합이다. warmed request는 이미 올라온 프로세스의 API 요청 완료 시간이며 conditioning cache, polling, capture/save 등의 영향을 포함한다. fresh-process 전체 실행 시간으로 부르지 않는다. 사전에 선언한 warmup만 제외했고 느린 측정 행을 사후 삭제하지 않았다.

### 7.1 Qwen 960×640, 8-step

seed20261106, 동일 reference image로 비교했다. reference SHA256은 eb1a980e3698c498ed97958e84ec68e45e47527c75782fa27a6528903cd53be8이다. 최초 6행은 각 모드와 VAE rank의 사전 warmup이며 최종 runs.json에 그대로 있다.

| 균형 비교 / 행 | A → B | Denoise A → B | VAE A → B | 두 단계 합 A → B | Warmed request A → B |
|---|---|---:|---:|---:|---:|
| 6–9 | P2 CPU cache → exact v4 CPU-half + VAE2d | 9.446102 → 8.816126 | 2.626213 → 0.867547 | 12.072316 → 9.683672 | 12.416395 → 10.116757 |
| 10–13 | exact v4 CPU-half → Sage2 CPU-half; 같은 VAE2d | 8.814900 → 8.566103 | 0.889397 → 0.904036 | 9.704297 → 9.470139 | 10.180866 → 9.803663 |
| 14–17 | 기존 P2 GPU cache → Sage2 GPU cache + VAE2d | 8.515671 → 8.236679 | 2.626772 → 0.876686 | 11.142443 → 9.113365 | 11.476084 → 9.364483 |

첫 비교에서 exact denoiser는 **6.669%**, 두 단계 합은 **19.786%**, warmed request는 **18.521%** 줄었다. denoise 이득은 CPU-half cache와 제한적 GEMM 선택을 합친 결과다. 두 효과를 이 표만으로 각각 분해하지 않는다. 두 번째 비교는 cache/GEMM/VAE를 고정한 Sage2 추가 효과이며 denoise가 2.822% 줄었다. 이 블록의 VAE는 오히려 약14.6 ms 느렸고 해당 표본도 보존했다. 세 번째 비교는 이미 존재하던 GPU cache를 양쪽에서 유지하며 denoise가 3.276%, warmed request가 18.400% 줄었다. P2의 기존 GPU cache 이득을 새 최적화 성과로 합산하지 않는다.

명시적 v4 모드의 GEMM1536회 중608회 ID0,896회 ID9,32회 ID10이다. P2 모드는1536회 모두 원래 GEMM 경로를 사용한다. attention direct288회, 기존과 같은 fallback64회, split224회다. CPU-half cache의 저장량은 절반이지만 GPU peak allocation은 P2 CPU/exact CPU-half 모두1012.314 MiB로 동일했다. Sage2 CPU는1036.429 MiB, 기존 GPU cache는2296.588 MiB, Sage2 GPU cache는2318.861 MiB다. 이는 PyTorch allocated peak이며 장치 전체 VRAM과 다르다.

| 품질 비교 | Latent | Floating RGB PSNR | 판단 |
|---|---|---:|---|
| P2 → exact CPU-half, VAE2d 적용 | byte-identical | 75.078287 dB | denoiser 정확, VAE 출력은 미세하게 다름 |
| P2 → Sage2 CPU/GPU, VAE2d 적용 | RMSE0.193732 | 32.502681 dB | 근사 경로; 세부 구조 변화 있음 |
| Sage2 CPU cache ↔ GPU cache | byte-identical | image byte-identical | cache 저장 위치가 새 근사 오차를 만들지 않음 |

P2와 exact CPU-half의 latent SHA256은 모두76cb833a054db8417e76a75a8f303e4a6ebf0b567baedb9c3373f494f6be0783이다. 같은 모드의 모든 반복은 latent/image hash가 같았다. P2 대비 Sage2 RGB32.50 dB는 VAE2d까지 적용된 최종 pipeline 비교다. exact-v4/Sage2-v4 시각 쌍은 같은 VAE2d를 사용하므로 attention 변경의 시각적 영향을 따로 확인할 수 있다.

첫 P2 VAE warmup은28.734 s, 첫 Conv2d VAE warmup은13.759 s였다. 이는 compile/tune, 실제 계산과 초기화를 포함한 첫 cold decode 시간이다. 분리 측정한 compiler overhead로 부르지 않으며 steady-state 표에 섞지 않는다.

원시 결과: [results/v4_final_qwen/runs.json](results/v4_final_qwen/runs.json).

### 7.2 고정 latent VAE, 24블록

두 rank를 모두 warmup하고 같은 P2 latent로24개의 ABBA/BAAB 블록, 총96슬롯(A48/B48)을 측정했다.

| 항목 | 원래 Conv3d | 조건부 Conv2d |
|---|---:|---:|
| 블록 평균의 중앙값, decode-only | 2.646290 s | 0.913471 s |
| 전체48슬롯 평균, decode-only | 2.651281 s | 0.919399 s |
| PyTorch peak allocation | 616.599 MiB | 419.724 MiB |

paired ratio 중앙값은 **2.896000×**, 24/24블록 승리다. 두 방식은 매 호출716개 lowering 대상이며 후보 fallback은0이다. A48개와 B48개는 각각 한 가지 image hash로 고정됐다. floating RGB PSNR75.078287 dB, 저장 PNG RGB64.389970 dB, PNG 평균 절대차0.023588/255, 최대차5/255다. RGBA PSNR76.274749 dB를 RGB 수치로 대신 쓰지 않았다.

얼굴, 머리카락, 책/손, 소매의 사전 crop 및 전체 화면에서 구조 변화는 관찰되지 않았다. 이 한 입력의 시각 검토이며 pixel equality나 모든 입력에서의 품질 보장은 아니다. 수치적으로 가까운 VAE 경로와 최종 이미지 구조가 바뀌는 Sage2 경로의 품질 계약을 구분한다.

결과: `results/v4_final_vae/vae_remainder_profile.json`.
시트: `results/v4_visual_final/vae/index.html`.
검토: `results/v4_visual_final/VAE_VISUAL_REVIEW.md`.

### 7.3 MOSS, 4-step

모든 최종 MOSS 비교는 seed42다. anime workflow 파일에 저장된 seed174 대신 기존 P2 harness와 같은42를 명시했다. 각 모델은 P2/v4 두 반복씩의 ABBA다. 아래 B는 근사 Sage2 경로이며 separate_fma=True 때문에 GEMM은 양쪽 모두 P2다.

| Workflow | P2 denoise | Sage2 denoise | 감소 | P2 두 단계 합 → Sage2 | Floating RGB PSNR |
|---|---:|---:|---:|---:|---:|
| sft_fast4_int8_512 | 1.038118 | 0.970452 | 6.518% | 1.087335 → 1.018508 | 18.324505 dB |
| sft_fast4_int8_768x1152 | 3.673619 | 3.571435 | 2.782% | 3.836504 → 3.741778 | 18.424141 dB |
| sft_anime_style_stack_fast4_768x1152 | 3.957051 | 3.834039 | 3.109% | 4.124361 → 3.994170 | 17.786641 dB |

Warmed request는 각각1.329794→1.210981,4.213426→4.024369,4.515629→4.225056 s다. 512 P2 블록에1.447 s의 긴 요청이 포함돼 있어 request 비율을 denoiser 가속의 근거로 대신 쓰지 않는다. 모든 원시 표본을 유지했다.

MOSS512의 HND/P2-strided 별도 ABBA에서는1.013030→1.037798 s로 **strided가24.768 ms,2.445% 느렸다.** 같은 입력의 latent/image는 byte-identical이다. 단독 attention microbenchmark의 승리만으로 단거리 문제가 해결됐다고 판단할 수 없다. 후속 원인 계측과 exact output-layout 후보의 결과는 §6에 기록한다.

512/768/anime의 floating RGB 평균 절대차는 각각16.279,17.378,16.660/255다. 동일 프로세스 안의 반복에서는 각 모드의 hash가 고정되어 있어 이 paired 차이는 실행마다 변한 난수 때문이 아니다. 물체 배치·글자·장식의 세부 변화가 보이므로 **화질 동등 통과로 승격하지 않는다.** 사용자 선택용 실험 모드로 남기며 기본 P2는 유지한다.

원시 결과: [512](results/v4_final_moss512/runs.json), [768](results/v4_final_moss768/runs.json), [anime](results/v4_final_moss_anime/runs.json).

**교차 프로세스 재현 범위:** 같은 workflow/seed42/native build라도 별도 프로세스의 MOSS P2 latent/image hash는 달랐다. 원래62-file freeze의 final512와 진단512 사이에서도 이미 발생했으므로 BSHD/short 코드 변경으로 생겼다고 할 수 없다. original final512와 BSHD trial512의 request JSON은 파일 SHA까지 같았고, diagnostic은 SaveImage prefix만 달랐다. 세 실행의6개 native/C++ library SHA와 Python/Torch/HIP ABI도 같다.

이전 v3의13개 경계 fingerprint를 다시 확인하면 positive/negative conditioning은 denoise 진입 전에 프로세스별로 달랐지만 attention masks, empty latent, seed42, 실제 noise, 초기 x와 sigmas는 같았다. 이는 과거 실행에서 확인한 최초 차이 경계이며, 현재 실행은 해당 conditioning fingerprint를 저장하지 않았으므로 현재 TE 내부 원인을 확정하지 않는다. 임의 seed나 미초기화 메모리가 원인이라고 단정할 근거도 없다. 정확성 계약과 시각 AB는 **같은 프로세스·동일 conditioning의 P2와 후보**에 한정한다. [원자료와 해시 감사](results/v4_moss_process_repro_audit.json).

### 7.4 Idol

24-block denoiser의 A/B/B/A 비교에서 P2는0.979374 s/pass, Sage2는1.065538 s/pass로 **8.798% 느렸다.** 각 arm의3개 timed pass 중앙값을 구한 뒤 같은 모드의 두 arm을 평균한 값이다. 각 arm의1회 warmup과3개 timed passes, 전체12개 raw times를 보존했다. peak allocation은1182.1→1219.7 MiB, scratch는48.047→85.637 MiB다. 3pass당 direct attention84회, fallback0이며 latent RMSE0.030699, camera MAE0.017546이다. D64 경로는 속도·메모리 양쪽에서 가속용으로 추천하지 않는다.

50-step은 prepared RGB input replay, seed42, CFG3,262144 Gaussians다. historical_448(448²,pitch15,8views) 렌더를 썼다. 네 arm의 입력 pixel SHA256은 모두b5a1138002fd812cfc8e27783625847b91182fa8c8fb7e77704de02abd9ace10으로 같았다. mean_rgb_diff_255≤0.45 판정은 지정 Triton reference 대비8개 원본 view 평균이며 P2-v4 delta와 다르다.

| Arm, 원래 순서 | 50-step denoise | 역사 기준 mean RGB 차이 /255 | 화질 gate |
|---|---:|---:|---|
| A1, P2 | 99.049125 s | 0.411744 | PASS |
| B1, Sage2 | 107.331105 s | 0.924311 | FAIL |
| B2, Sage2 | 107.060041 s | 0.924311 | FAIL |
| A2, P2 | 99.045293 s | 0.411744 | PASS |

평균 denoise는99.047209→107.195573 s, **8.227% 회귀**다. prepared-input sample wall은120.409147→127.409942 s,5.814% 회귀이며 별도 CPU8-view 렌더 시간과 구분한다. full-sample peak allocation은 네 arm 모두6918.008 MiB, scratch는48.047→85.637 MiB다. attention2864 direct calls 중 주 S12294가2400회이며 fallback0이다.

네 PLY 모두262144 Gaussians, 전체 field finite 검사를 통과했다. A1/A2 PLY SHA256은231f7232f667e7d2160d6b236772ba5bd40cb736b2252b2f7b1748d817120bae, B1/B2는ff0a0af4af450f3111c9ccd53c5e71979accd1b58084fdb71577c25e49c2e6f2로 각각 완전히 같다. renderer 설정·소스·binary도 같다.

B1/B2는 실제 화질 gate 실패로 exit1이다. 첫 queue가 B1에서 중단된 뒤 **그대로 B2, A2 순서**를 이어서 원래 ABBA를 완성했다. 임계값이나 seed를 바꾸지 않았고 실패 행의 시간·이미지를 모두 남겼다. 네 arm의 source/native hash 불변, 입력 동일, VRAM 정리는 각각 통과했지만 이것을 전체 candidate PASS로 부르지 않는다.

8방향 시각 검토에서는 큰 가방/손잡이/잠금쇠 형태는 비슷하나000°/270°/315°에서 P2의 뒷면 중앙 리벳 일부가 Sage2에서 사라진다. 표면 음영과 테두리도 달라진다. **속도와 화질 모두 P2 대체 후보에서 탈락**이다.

원시 결과: [A1](results/v4_final_idol50_a1), [B1](results/v4_final_idol50_b1), [B2](results/v4_final_idol50_b2), [A2](results/v4_final_idol50_a2).
시각 모음: Idol40쌍 (`results/v4_visual_final/idol/index.html`).

### 7.5 시각 검토 원칙과 관찰

사전 선언 파일: `results/v4_visual_final/predeclared_policy.json`. 원본 PNG로 지표를 계산하고 A/B/고정10배 절대차, 사전 crop을 함께 제공했다. 차이를 보기 좋게 만들기 위한 adaptive normalization을 사용하지 않는다. JPEG preview는 보기용 축소본이며 원본 pixel 지표와 구분한다. 동일 seed/model/reference와 모든 반복의 비교를 보존했다.

| 비교 | 직접 관찰 |
|---|---|
| Qwen exact CPU-half + VAE2d | 얼굴·선·색·책/손의 뚜렷한 구조 변화가 보이지 않음; pixel 동일은 아님 |
| Qwen Sage2 | 얼굴/구도/조명은 유지. 책의 벌어진 모양·표지 윤곽, 손가락, 소매 주름이 바뀜 |
| MOSS512 Sage2 | OPEN7DAYS는 읽히지만 글자 높이·위치·비례, 반사와 배경 디테일이 바뀜 |
| MOSS768 Sage2 | OPEN 위 흰 가로 장식이 새로 생기고 글자·반사 디테일이 바뀜 |
| MOSS anime Sage2 | 얼굴/표정/팔레트는 유지. 머리 별 장식이 금색→청록색, 리본·금테·주름 및 손/병의 위치·형태가 바뀜 |

위 결과를 미학적으로 모두 악화됐다고 단정하지 않는다. 그러나 원본의 세부 정보를 유지해야 하는 용도에서 동등한 결과라고 부를 수 없다. 특히 synthetic attention NRMSE 약0.008을 전체 diffusion 이미지 품질 보장으로 해석하면 안 된다.

시각 모음: Qwen (`results/v4_visual_final/qwen/index.html`), MOSS512 (`results/v4_visual_final/moss512/index.html`), MOSS768 (`results/v4_visual_final/moss768/index.html`), MOSS anime (`results/v4_visual_final/moss_anime/index.html`).
해설: `results/v4_visual_final/QWEN_VISUAL_REVIEW.md`, `results/v4_visual_final/MOSS_VISUAL_REVIEW.md`.

## 8. 가드·실패 이력·재현

- 기존 test_guards.py: 최종 빌드 통과.
- C++ GEMM 최종 가드: 451 valid bitwise cases, 418 rejection parity, invalid IDs3, AUTO assertions77, scratch releases952.
- 첫 C++ run은 계산 exit0이었지만 종료 VRAM248.43 MiB로 wrapper가 실패했다. 원인 소유자는 확정하지 않는다. 원래 실패를 보존했다.
- 별도 조작 없이 16.4 MiB로 회복한 것을 확인한 후 같은 frozen build로 재실행했고 시작/종료16.4 MiB, hash 불변, 가드 통과.
- Sage2 v4: 71개 가드와4개 실제 형태의24블록 ABBA 통과. unsigned shift identity는65,280개 signed/unsigned 값 조합을 완전 열거한다.
- 기존 test_p2_guards_and_abba.py: 최종 빌드 통과.
- GEMM raw: 같은 .so의 네 epilogue 실행마다70개 가드 통과;28+4+4+4개 timed rows 전부0-ULP. 보관 P2 .so와의 별도 네 실행도 동일 가드를 통과했다.
- MOSS HND/strided: S1061/S3493 × BHSD/BSHD-view 네 조합 모두 byte-identical,24/24블록 strided 승리.
- 위 최종 accepted run은 모두 freeze 시작/종료 해시 불변 및 종료 VRAM<50 MiB를 통과했다. E2E 품질/성능은 §7의 결과로 별도 판정한다.

첫 큐 및 복구 기록:
[results/v4_final_guard_queue/jobs.json](results/v4_final_guard_queue/jobs.json),
[results/v4_final_guard_queue/recovery_observation.json](results/v4_final_guard_queue/recovery_observation.json),
[results/v4_final_guard_resume_queue/jobs.json](results/v4_final_guard_resume_queue/jobs.json).

소스 수정이 없는 재실행은 기존 실패를 덮어쓰지 않고 새 run name을 사용한다. 최종 성능 판정에서 탐색 바이너리 결과를 섞지 않는다.

## 9. 코드 패치와 사용법

코드 패치: `DIFFUSION_V4_CODE.patch`.

- SHA256: 1e201638aff7eb7f33534686aea5afae4e7ae8ae4e8cc446196d13433c39d192
- 280,757 bytes, 27 files (tracked modifications10 + new source17), +4767 / -50.
- 코드·테스트·harness·.gitignore를 포함한다. 결과물, 보고서/설계 문서, 바이너리, 캐시, 보존한 중간 HIP 소스는 패치에서 제외하고 이 작업장에 별도로 남겼다.
- [results/v4_patch_manifest.json](results/v4_patch_manifest.json)에 모든 포함/제외 경로와 파일 SHA가 있다.
- git diff --check HEAD, 새 파일17개의 whitespace 검사, 현재 트리에서 git apply --reverse --check를 통과했다. stage/commit을 하지 않았고 패치 생성 전후 Git index, HEAD, 현재63-file freeze는 불변이다. 원래 a234e989… 62-file 최종 측정 snapshot 대비 src/build/native가 모두 같은 것도 확인했다. 베이스 커밋 c767a6b와 새 v4 소스가 같다는 뜻은 아니다.
- 이전 v1 패치와 manifest는 results/v4_patch_v1/에 원래 bytes로 보존했다. 현재 패치 manifest SHA256은4955630a8602b2c73a51aaa5baf8f7d0c02d3157060cd12cf7c3c00a8a176142다.

현재 기본 P2 경로는 그대로이며 아래 이름은 bench harness에서 명시적으로 선택하는 모드다. exact Qwen/MOSS 검증 모드는 같은 프로세스에서 해당 matching P2 reference를 먼저 실행해야 한다. 최종 계획의 모드 순서가 이 조건을 충족한다.

| 목적 | 명시적 선택 | 정확성 계약 |
|---|---|---|
| 기존 P2 | hip_full_sage_v3 | 기존 동작 |
| Qwen exact denoiser + CPU-half cache/GEMM | hip_full_sage_v4_cpuhalf | P2 latent byte-identical |
| Qwen Sage2 INT8 PV + CPU-half | hip_full_sage2_v4_cpuhalf | 근사 attention, PSNR/시각 검토 |
| Qwen Sage2 + 기존 GPU cache | hip_full_sage2_v4_gpucache | 동일 Sage2 출력, GPU 메모리 추가 |
| Qwen VAE lowering | --vae-conv2d-v4 | v4 decode에만 적용; image는 근사 |
| MOSS Sage2 | hip_full_sage2_v4_situ | 근사 attention; 이미지 세부 변화, 기본 승격 보류 |
| MOSS short dispatch | hip_full_sage_v4_short_situ | full tensor byte-identical; denoise 한정 이득, 전체 요청 승격 보류 |
| MOSS BSHD 실험 | hip_full_sage_v4_bshd_situ | full tensor byte-identical; 모델 성능 이득 없음 |
| 직접 GEMM | hip_int8_gemm_v4, candidate_id=None | 제한된 AUTO; candidate_id=0은 P2 |
| Idol Sage2 실험 | hip_sage2_v4 | 성능 회귀·8-view gate 실패, 채택 제외 |

Qwen에서 --vae-conv2d-v4를 생략하면 원래 VAE를 사용한다. exact CPU-half 모드는 항상 P2 latent equality를 검사하며 이 옵션을 끄면 image equality도 요구한다.

현재 실행물의 불변성 확인:

    cd ~/rdna2-diffusion-sage-hip
    python3 -B bench/freeze_v4.py --check results/v4_moss_short_freeze/frozen_manifest.json

정확한 과거 실행 argv는 results/v4_final_guard_plan.json, results/v4_final_guard_resume_plan.json, results/v4_final_samebuild_gemm_plan.json, results/v4_final_e2e_plan.json에 보존했다. 추가 MOSS는 results/v4_final_a2_diagnostic_plan.json, results/v4_moss_bshd_plan.json, results/v4_moss_short_plan.json에 있다. 원래 두 manifest는 당시 harness의 기록이므로, 현재 트리에서 검사하면 의도한 harness 변경이 검출된다. 현재 파일 검사는 위 최종 manifest를 사용한다.

현재 코드로 재실행하려면 plan을 새 이름으로 복사하고 run name/output path를 새 경로로 바꾸며 --frozen-manifest를 현재 최종 manifest 경로로 지정한다. 이것은 현재 snapshot의 재실행이고 과거 원시 결과를 덮어쓰는 작업이 아니다. runner는 기존 run directory를 덮어쓰지 않는다. 한 GPU queue만 실행해야 하며 별도의 GPU process를 동시에 띄우지 않는다. native build를 다시 했다면 새 manifest를 만들고 그 빌드에 대해 가드와 성능을 다시 검증해야 한다.

## 10. 완료 판정과 남긴 결과

요청한 전용 작업장에서 구현·실제 모델 실행·가드·대칭 측정·시각 비교·코드 패치와 보고서 작성을 마쳤다. **모든 성능 목표를 달성한 결과는 아니다.** 미달과 탈락을 포함한 최종 판정은 다음과 같다.

| 목표 | 최종 판정 |
|---|---|
| Sage2-style two-stage INT8 PV, V channel smoothing, unsigned shift | 구현 및71개 연산자 가드/0-spill 검증 완료. D128 속도 이득은 있으나 최종 이미지 세부가 달라진다. P2 품질 동등 승격 보류 |
| 정확한 INT8 GEMM 처리량 | 선택된 Qwen2형태의0-ULP 이득 확인. 주 up형태67.7–67.9 TOPS 수준으로76–84 TOPS 도전 목표 미달 |
| MOSS512 단거리 회귀 | 실제 회귀와 attention 밖 비용을 확인. 명시적 short dispatch는 두 denoise 블록에서 약31 ms 감소 및 full tensor exact. 전체 요청·HND 대조 변동이 남아 완전 해결/기본 승격 미입증 |
| Qwen non-GEMM/cache | CPU-half cache + 선택 GEMM에서 denoise6.669% 감소, P2 latent byte-identical |
| Qwen VAE |24블록 paired2.896×,24/24 승리. RGB75.078 dB 및 시각상 구조 유지. pixel equality와 별도인 근사 decode |
| Idol MLP/Linear 및 D64 attention | 병목 계측 완료. RePo fusion28/28 exact 실패, Sage2는 속도 회귀 및50-step 역사 화질 gate2회 실패. 채택할 추가 가속 없음 |
| 빌드·격리·정리 | 원래 최종 native build 하나,330 HIP kernels 전부 VGPR/SGPR spill0·scratch0·소유 빌드 warning0. 별도 harness snapshot별 대칭 비교. 원본 경로 read-only, 최종 GPU VRAM약16.4 MiB |
| 산출물 | 최종 report·27경로 코드 patch·원시 JSON/로그·95쌍 시각 비교·해시/링크 감사 완료 |

실용적인 적용 후보는 Qwen의 exact CPU-half/GEMM denoiser와 선택적 VAE lowering이다. 이는 원본 랩에 자동 적용한 결과가 아니며, 이 작업장 안의 명시적 opt-in 코드와 재현 근거로 남겼다. Sage2, MOSS BSHD/short, Idol 후보의 각각 다른 결과를 하나의 “v4 전체 성공”으로 합치지 않았다.

### 시각 산출물

전체 시각 탐색 페이지 (`results/v4_visual_final/index.html`)에 모든 그룹과 검토 문서가 연결되어 있다. 원래65쌍, BSHD 보충13쌍, short 보충17쌍, 합계95쌍을 사전 선언한 순서와 crop으로 만들었다. 원본 이미지·decoded RGB·native PNG sheet·JPEG preview의 해시를 확인했고,17개 index의343개 로컬 링크도 검사했다. 이 감사는 artifact integrity의 통과이며 모든 후보의 image-quality 통과를 뜻하지 않는다.

- 최종95쌍 무결성 감사 (`results/v4_visual_final/artifact_integrity_all95.json`)
- MOSS BSHD 시각 검토 (`results/v4_visual_final/MOSS_BSHD_VISUAL_REVIEW.md`)
- MOSS short 시각 검토 (`results/v4_visual_final/MOSS_SHORT_VISUAL_REVIEW.md`)
- Idol8방향 시각 검토 (`results/v4_visual_final/IDOL_VISUAL_REVIEW.md`)

### 최종 확인

[완료 감사 기록](results/v4_completion_audit.json)은 report/patch/현재 freeze/시각 감사의 SHA, 각 최종 GPU 실행의 원래 성공·실패 상태, 현재 Git identity와 VRAM을 기록한다. 최초 C++ cleanup 실패와 Idol B1/B2 quality 실패를 삭제하지 않았다. 계산·격리·파일 생성 성공과 품질·성능 채택은 서로 다른 판정이다.

추가 GPU 튜닝은 종료했다. 남은 한계는 MOSS의 프로세스 간 conditioning 재현 범위와 전체 요청 지연 변동, D64 Sage2의 성능/품질, 목표 TOPS 미달이다. 이 보고서는 해당 한계를 포함한 현재 작업의 종료 기록이다.
