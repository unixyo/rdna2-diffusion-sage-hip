# gfx1030 Direct HIP v3 작업 보고서

- 날짜: 2026-11-27 (Asia/Seoul)
- 출발점: main / tag v2.0 / commit 89c6a55
- 작업 브랜치: perf/v3-sage-d128-20261127
- 장치: 로컬 AMD Radeon RX 6900 XT, gfx1030
- 상태: 구현, 최종 native E2E, 수치·이미지 검토 및 업스트림 무변경 확인 완료. 미채택 실험과 검증 범위의 제한을 함께 기록한다.

## 1. 이번 변경의 범위

D128 Direct HIP Flash/Sage attention을 새로 구현하고 Qwen 및 MOSS의 실제 요청에 연결했다. Wave32에서 FP16 fdot2 또는 INT8 sdot4로 QK를 계산하며, online softmax와 FP16 PV / FP32 누산으로 전역 score 행렬을 만들지 않는다. 실제 모델의 비정방 Sq/Sk와 tail을 지원한다.

기존 exact GEMM 트랙은 별도로 유지했다. INT32 누산의 정확성과 FP32 epilogue 계약을 보존하면서 실측이 뒷받침하는 7개 shape에만 unroll 또는 LDS XOR 배치를 적용했다. 기본 호출 경로는 Python ctypes에서 사전 빌드한 PyTorch C++ extension으로 바꿨다.

MOSS에는 프로파일에서 발견한 SITU → regular Hadamard rotation → rowwise INT8 quantization을 하나의 prologue로 합쳤다. 이는 명시적인 *_situ approximate 모드에만 적용한다. Idol은 전용 D64 Flash BN128 / Sage unroll2와 immutable conditioning subgraph cache를 적용했다.

업스트림 세 랩은 read-only bind로 보호한 채 process-local patch로 실행했다. GPU 작업은 root가 기록된 직렬 큐에서 하나씩 실행했고, 하위 작업자는 CPU 조사·코드 작성·검토만 담당했다. 외부 모델 호출이나 유료 실행은 없었다.

## 2. 최종 모델 실측

이 표는 최종 89-kernel 빌드의 native C++ 실행이다. 같은 세션의 hip_full 대조군은 현재 공통 GEMM/shim에 기존 attention/prologue를 쓴다. v2 태그 바이너리 자체를 다시 빌드한 대조군과 혼동하지 않는다. Qwen은 8-step, MOSS는 4-step이다.

| 케이스 | hip_full 대조군 | Flash v3 평균 (각 실행) | Sage v3 평균 (각 실행) | 대조군 대비 단축 Flash / Sage |
|---|---:|---:|---:|---:|
| Qwen 960×640 | 12.172243 s | 10.643515 s (10.564467, 10.722563) | 10.885893 s (11.334374, 10.437412) | 12.56% / 10.57% |
| MOSS 512² + SITU | 1.271478 s | 1.065523 s (1.071042, 1.060004) | 1.071508 s (1.071469, 1.071547) | 16.20% / 15.73% |
| MOSS 768×1152 + SITU | 5.658926 s | 4.036061 s (4.047231, 4.024891) | 3.833707 s (3.835815, 3.831599) | 28.68% / 32.25% |

이번 최종 Qwen 반복에서는 Flash 평균이 Sage보다 낮았다. 앞선 선택 빌드의 두 반복 평균은 Flash 10.468078 s, Sage 10.142432 s였지만, 이를 최신 측정으로 대체하지 않는다. 최신 Sage 두 값의 변동 원인은 계측만으로 특정하지 못했다. Flash가 항상 빠르거나 Sage가 항상 빠르다는 결론을 내리지 않는다.

MOSS 768×1152의 마지막 base는 처음 9.998580 s에서 13.820666 s로 늘었지만 latent/image SHA는 같았다. 이 drift를 숨기거나 더 느린 마지막 base를 speedup 분모로 선택하지 않았다. 위 표의 분모는 별도 hip_full control이며, 반복 후보와 앞선 isolated SITU E2E에서도 이득을 확인했다.

### 전체 요청과 VAE 포함 시간

| 케이스 | hip_full request wall | Flash request wall 평균 | Sage request wall 평균 | Flash / Sage denoise+VAE 평균 |
|---|---:|---:|---:|---:|
| Qwen 960×640 | 15.177979 s | 13.613802 s | 13.989659 s | 13.260645 / 13.612736 s |
| MOSS 512² | 1.412735 s | 1.212117 s | 1.211966 s | 1.114237 / 1.121275 s |
| MOSS 768×1152 | 6.036407 s | 4.540816 s | 4.316624 s | 4.210655 / 3.998639 s |

Request wall은 요청 graph 준비 직전부터 완료 polling 뒤 집계까지이며 graph 저장·HTTP·polling 지연을 포함한다. Denoise+VAE는 두 동기화 구간의 합이고, 서로 다른 측정 범위를 같은 수치로 표시하지 않았다.

### Exact GEMM 계약

| 케이스 | base 시작 / 종료 | hip_gemm_nocache | hip_gemm | latent/image max_abs 및 SHA |
|---|---:|---:|---:|---|
| Qwen 960×640 | 20.573030 / 20.088908 s | 16.194992 s | 15.747449 s | 두 모드와 종료 base 모두 0.0 / True |
| MOSS 512² | 2.104405 / 2.130220 s | 1.485906 s | 1.496374 s | 두 모드와 종료 base 모두 0.0 / True |
| MOSS 768×1152 | 9.998580 / 13.820666 s | 7.686740 s | 7.718360 s | 두 모드와 종료 base 모두 0.0 / True |

### Approximate 출력 오차

image RMSE는 float image의 0–1 척도이며 latent RMSE와 다른 단위다. 아래 값은 각 실행 프로세스의 첫 base를 기준으로 한다.

| 케이스 | 모드 | latent RMSE | image RMSE |
|---|---|---:|---:|
| Qwen 960×640 | hip_full_flash_v3 | 0.142897278 | 0.015572679 |
| Qwen 960×640 | hip_full_sage_v3 | 0.272379547 | 0.028244110 |
| MOSS 512² | hip_full_flash_v3_situ | 0.622473240 | 0.154236257 |
| MOSS 512² | hip_full_sage_v3_situ | 0.522672057 | 0.109361954 |
| MOSS 768×1152 | hip_full_flash_v3_situ | 0.525349796 | 0.086587593 |
| MOSS 768×1152 | hip_full_sage_v3_situ | 0.566847444 | 0.103315808 |

[Qwen 최종 JSON/PNG](v3_qwen_native_final_960x640/), [MOSS 512 최종 JSON/PNG](v3_moss_native_final_512/), [MOSS 768×1152 최종 JSON/PNG](v3_moss_native_final_768x1152/). 새 MOSS SITU는 각 요청에서 native CPP 168회 hit, extension loaded=True를 기록했다.

### 실제 호출 shape

| 모델 | 실제 D128 호출 | 유지한 fallback |
|---|---|---|
| Qwen 960×640 | H32, Sq2400/Sk2408 32회; Sq2400/Sk4964 256회 | masked 64회 |
| MOSS 512² | H24, S1061 168회; S37 8회 | 이 실행의 D128 경로 176회 성공 |
| MOSS 768×1152 | H24, S3493 168회; S37 8회 | 이 실행의 D128 경로 176회 성공 |

따라서 handoff의 square S2656 또는 S7168 micro 결과를 실제 모델의 모든 호출에 그대로 곱하지 않는다. 실제 workload는 해상도·reference·텍스트 경로에 따라 비정방이 된다.


### 측정 범위와 해석

Diffusion의 denoise는 전체 KSampler 호출의 동기화된 벽시계 시간이다. 개별 attention 이벤트 시간을 호출 횟수에 곱한 추정치가 아니다. VAE decode 및 HTTP request wall은 원본 JSON에 별도 보존한다. 첫 warm 요청은 cold model loading, upstream Triton compilation, VAE 초기화를 포함하므로 정상 실행의 속도 표에서 제외한다.

반복한 후보는 두 번의 값과 평균을 모두 제시한다. 평균에서 불리한 첫 실행을 임의로 빼지 않는다. 각 케이스는 같은 프로세스 안에서 base와 후보를 비교하고 마지막 base로 출력 안정성을 확인한다. 여기서 얻은 두 표본은 통계적 신뢰구간을 뜻하지 않는다.

Idol denoise는 50-step sample_flow이고, prepared-input pipeline은 모델 준비·인코딩·디노이징·디코딩·PLY 기록을 포함한다. 동일한 RGB prepared input을 재사용하므로 BiRefNet 전처리와 후속 CPU PLY 검사·렌더링은 이 pipeline 시간에 포함되지 않는다. 이 범위를 원본 사진부터의 전체 사용자 지연으로 확대하지 않는다.

### 큰 Qwen 2-reference 케이스

처음 기본 설정으로 실행한 [1152×768, 두 reference 실험](v3_qwen_final_1152x768_2ref_text/runs.json)은 첫 base와 마지막 base가 다른 이미지를 만들었다. warm과 마지막 base의 decoded pixels는 같았다. 당시 old hip_full 33.885861 s, Flash 24.723272 s, Sage 21.715037 s를 관측했지만, 안정된 reference의 정확도 검증으로 취급하지 않는다.

원래 attention_split은 호출 시점의 free VRAM에 따라 query 분할 수를 고른다. 별도 controlled run에서는 해당 함수가 받는 memory budget만 2560 MiB로 제한했다. 기본값은 OFF이고, 원래 free/effective free, 예상 및 실제 split, OOM retry를 모두 기록한다. 1024 MiB는 Sq3420에서 steps16을 요구한 뒤 upstream의 divisibility 조건 때문에 full slice로 되돌아갈 수 있어 쓰지 않았다.

| Shape | 실제 고정 split | Query slice |
|---|---:|---:|
| Sq3456 / Sk3464 | 2 | 1728 |
| Sq3420 / Sk6890 | 4 | 855 |
| Sq3456 / Sk10539 | 8 | 432 |

확인한 trace에서 원래 free VRAM은 약 5.66–8.86 GiB로 변했고, effective free는 2684354560 bytes였다. 원래 free를 그대로 쓸 때의 계산상 분할 수는 바뀔 수 있었지만, 이 검사에서는 위 split이 유지되고 OOM에 의한 단계 증가가 없었다. 이전 uncapped 실행에는 실제 split trace가 없으므로 그때의 출력 차이를 이 원인 하나로 확정하지 않는다.

8개 요청을 완료한 controlled run의 exact 두 모드와 마지막 base는 모두 latent/image max_abs=0.0, SHA=True였다. approximate 모드의 base 대비 오차는 다음과 같다.

| 모드 | latent RMSE | image RMSE |
|---|---:|---:|
| hip_full | 0.529652238 | 0.069730096 |
| hip_full_flash_v3 | 0.496803850 | 0.042045649 |
| hip_full_sage_v3 | 0.747676492 | 0.092178442 |

실제 직접 호출은 H32의 세 shape를 합쳐 320회, masked fallback은 96회였다. 이 실행은 diagnostic_split_control=True 및 timing_not_for_speedup=True다. 정확도 비교에 쓰며 speedup 표에 섞지 않는다. 기본 설정의 큰 two-reference 경로까지 unconditional bitwise 재현성이 확보됐다고 주장하지 않는다. [Controlled 원본 JSON/PNG/trace](v3_qwen_2ref_controlled_accuracy/).


### MOSS 프로세스 간 재현성

MOSS는 같은 seed와 API graph라도 별도 프로세스 사이의 base PNG가 달라지는 현상이 있었다. 같은 프로세스 안의 first/end base와 exact GEMM 비교는 안정적이었다. 따라서 다른 프로세스의 image RMSE 변화량을 커널의 정확도 개선으로 해석하지 않았다.

추가로 두 별도 프로세스에서 warm/base/base를 실행하고 conditioning, noise, 초기 latent, 실제 solver 입력, sigmas, solver 출력 및 VAE 경계를 fingerprint했다. 각 프로세스 안에서는 13개 경계와 반복 PNG가 모두 동일했다.

프로세스 간 최초 차이는 sampling 전 ksampler.positive의 FP32 [1,37,4096]과 negative의 [1,10,4096] conditioning tensor였다. Attention mask, seed, 생성 noise, 초기 latent, 실제 solver initial x 및 sigmas는 같았다. 최종 base PNG의 cross-process RMSE는 0.108303415 (0–1), mean absolute RGB difference는 14.156787 (0–255)이었다.

이 결과는 차이가 sampling 전 conditioning 경계에서 이미 존재함을 보여 준다. 새로운 HIP attention/SITU나 VAE 이후 처리로 원인을 돌릴 수 없다. Text encoder 내부의 어느 연산이 원인인지는 이 조사로 입증하지 않았으며, 이번 작업에서는 그 경계까지 확인하고 진단을 종료했다. 진단 시간은 speedup 표에 쓰지 않는다. [Fingerprint 비교 원본](v3_moss_fingerprint_comparison.json), [프로세스 A](v3_moss_fingerprint_process_a/), [프로세스 B](v3_moss_fingerprint_process_b/).

원본과 조사 범위: [MOSS 재현성 보고서](V3_MOSS_REPRODUCIBILITY.md).

## 3. D128 attention의 수학과 커널 배치

### K-mean smoothing에서 보존되는 것

한 head에서 μ = mean_j(k_j)를 구하면, q_i·(k_j−μ)는 q_i·k_j에서 행마다 같은 상수 q_i·μ를 뺀 값이다. softmax는 이 행 상수에 불변이므로, 정확한 산술에서는 K centering 자체가 attention을 바꾸지 않는다. causal mask가 고정된 행에서도 같은 성질이 성립한다.

근사는 그 다음 INT8 양자화에서 생긴다. Q에는 scale·log2(e)를 먼저 반영하고, Q와 centered K를 각각 64-token block의 absmax로 [-127,127]에 RNE 양자화한다. D128의 정수 내적 상한은 128×127² = 2,064,512로 INT32 안에 들어간다. 두 block scale을 곱해 base-2 logits로 복원한다.

K mean은 FP32로 계산하고 quantization 중에 빼므로 centered FP16 tensor를 따로 기록하지 않는다. 큰 compute tile을 쓰더라도 양자화 block은 64-token으로 유지한다. 전용 Idol Sage는 기존 결과를 보존하기 위해 기존 uncentered 양자화를 유지하며, 일반 D128 Sage와 같은 smoothing을 쓴다고 주장하지 않는다.

### Online softmax

각 query 행에서 running maximum m, denominator l, output accumulator a를 유지한다. 다음 tile의 base-2 score u에 대해 다음을 계산한다.

$$
m' = \max(m, \max_j u_j),\quad r = 2^{m-m'},\quad p_j=2^{u_j-m'}
$$

$$
l'=r l+\sum_jp_j,\qquad a'=r a+\sum_jp_jv_j.
$$

마지막에 a/l을 반환한다. masked key의 확률은 0이다. m, l, a는 FP32이고, PV에 쓰는 확률은 FP16으로 반올림한 뒤 fdot2에 넣는다. 그러므로 “Exact Flash”는 INT8 QK 근사 없는 전체 attention 알고리즘을 뜻하며, FP32 bitwise exact라는 뜻은 아니다. 같은 FP16 입력으로 계산한 FP32 reference 대비 NRMSE≤0.001 게이트를 둔다.

### Wave32, LDS, register pressure

256-thread workgroup에서 16-lane half-wave가 query 행들을 함께 처리한다. 일반 attention의 BM128/BN64 배치에서 각 lane은 8개 query와 4개 key score를 가진다. D128의 PV 출력 열은 4개씩 두 묶음으로 배치해 LDS vector read의 bank 사용을 분산했다.

Q는 key loop 동안 LDS에 유지한다. K의 마지막 사용 뒤에는 같은 LDS를 V에 재사용하며, barrier로 수명을 분리한다. 확률 P는 LDS로 왕복시키지 않고 packed half-pair register와 half-wave shuffle로 전달한다.

| 경로 | Q 저장 | K/V 저장 | P 저장 | LDS 합계 |
|---|---:|---:|---|---:|
| D128 Flash BM128/BN64 | 32 KiB | 16 KiB alias | register | 48 KiB |
| D128 Sage BM128/BN64 | 16 KiB | 16 KiB alias | register | 32 KiB |
| Idol D64 Flash BM128/BN128 | 별도 padded tile | alias | LDS reuse | 50 KiB |
| Idol D64 Sage BM128/BN64 | INT8 tile | 별도 K/V | LDS reuse | 29.5 KiB |

LDS 용량이나 compiler occupancy만으로 승자를 정하지 않았다. D64에서는 P를 LDS에 두는 전용 배치가 더 빨랐고, BM192/256 및 padding 축소 실험은 spill 0이어도 실측에서 졌다.

D128 BM64→BM128의 interleaved operator 비교에서는 Qwen 실제 Sq2400/Sk4964 Flash가 11.637→9.907 ms, Sage가 9.734→8.365 ms였다. MOSS S3493은 8.796→7.475 ms / 7.359→6.279 ms였다. 이 수치는 입력 FP16 HND operator 단위이며 전체 모델 시간과 구분한다. 해당 tile 변경의 측정 출력은 bitwise 동일했다.

자세한 유도, lane mapping, range proof와 원본: [attention 설계](../docs/V3_ATTENTION_DESIGN.md), [D128 interleaved JSON](v3_attention_interleaved_d128.json).

## 4. Exact INT8 GEMM과 C++ shim

### 보존한 exact 계약

hip_gemm 및 hip_gemm_nocache는 activation quantization·epilogue를 임의로 바꾸지 않는다. 기존 Split-K와 apply_epi 계산을 유지했다. Qwen의 separate_fma=False와 MOSS의 separate_fma=True는 각 upstream의 연산 순서를 맞추기 위한 서로 다른 계약이다.

새 dispatch는 FP32 output, residual 없음 등 기존 조건을 충족하는 다음 shape에만 들어간다.

| (M,N,K) | 선택한 변경 |
|---|---|
| (2400,24576,4096) | plain unroll2 |
| (4964,24576,4096) | XOR LDS, unroll4 |
| (4964,4096,12288) | XOR LDS, unroll4 |
| (1061,16384,3072) | XOR LDS, unroll4 |
| (2400,4096,12288) | XOR LDS, unroll4 |
| (3493,16384,3072) | XOR LDS, unroll4 |
| (3493,3072,8192) | XOR LDS, unroll4 |

다른 shape, dtype, residual, BK32, Split-K는 기존 경로다. 실제 shape probe에서 MOSS (3493,16384,3072)는 5.338→5.015 ms, 관측 throughput 70.113 TOPS였다. 참고 코퍼스의 91.68 TOPS 천장을 달성했다고 주장하지 않는다.

처음 후보였던 Qwen (2400,4096,4096) projection unroll2는 24개 balanced ABBA block의 paired median speedup이 0.99842×, 승리 11/24로 이득이 입증되지 않아 제거했다. 두 불확실한 down 경로는 각각 1.02230×(22/24 승리), 1.02012×(20/24 승리)여서 유지했다. 모든 timing sample과 방향이 달라졌던 초기 측정도 보존했다.

[실제 shape probe](v3_gemm_actual_shapes.json), [최종 후보 측정](v3_gemm_final_production.json), [ABBA 재검토](v3_gemm_focused_recheck.json), [선택 해석](v3_gemm_production_recheck_analysis.json).

### C++ 호출과 scratch 소유권

기본 GEMM, ConvRot, 일반/Idol attention은 사전 빌드된 ABI-specific C++ extension을 쓴다. 로딩 시 Python/PyTorch ABI와 source·library SHA를 검사하며 요청 중 JIT를 하지 않는다. DeviceGuard와 현재 HIP stream을 사용한다.

Scratch는 (device, stream)별로 소유한다. shared_ptr lease와 mutex가 allocation 및 multi-kernel launch 전체를 감싸고, 같은 stream의 비동기 순서가 scratch 재사용을 보호한다. 출력 tensor는 scratch와 독립적이다. 지원하지 않는 입력은 None으로 caller fallback을 허용하며, 실제 HIP launch 오류는 예외로 전달한다.

호스트 호출 overhead는 대표 Qwen case에서 약 13.79→4.40 μs로 줄었지만, 동기화된 operator wall은 1.50784→1.50706 ms로 거의 같았다. 이를 수 초의 E2E 이득으로 부풀리지 않는다. [dispatch 원본](v3_cpp_dispatch.json).

Legacy ctypes는 진단·호환용이다. 그 경로의 Split-K는 같은 stream을 여러 host thread가 동시에 호출하는 사용을 지원하지 않는다. 검증·기본 실행은 mutex로 보호된 C++ 경로다. [API와 제한](../docs/V3_API.md).

## 5. 프로파일로 선택한 MOSS SITU fusion

Qwen baseline 프로파일에서 attention은 39.03%였다. 선택한 Sage 경로의 계측에서는 attention 28.72%, GEMM 51.01%로 이동했다. [Qwen base profile](v3_qwen_profile/profile_1_base.json), [Qwen Sage profile](v3_qwen_profile/profile_2_hip_full_sage_v3.json).

계측된 MOSS 768×1152 Sage 실행은 GEMM 42.59%, attention 27.13%, activation/rotation/quantization 묶음 23.78%였다. 마지막 묶음에는 SITU 외의 호출도 포함하므로 전부 SITU 시간이라고 부르지 않는다. 실제 M3493의 FFN down prologue 168회가 기존 fused path에서 빠져 있었다. [MOSS profile](v3_moss_profile/profile_2_hip_full_sage_v3.json).

입력은 [hidden | gate]이고 output 폭은 절반이다.

$$
y = \{4\tanh(gate/4)\,\sigma(gate)\}\,\{25\tanh(hidden/25)\}.
$$

이 y에 regular H4의 Kronecker 4회 조합으로 만든 H256/16을 적용한 뒤 rowwise absmax와 RNE INT8를 계산한다. |y|≤100, normalized transform의 각 성분은 보수적으로 1600 이하라 FP32 중간 범위를 관리하기 쉽다. 중간 tensor 왕복과 여러 launch를 없앤 것이 주된 변경이다.

실제 operator는 M1061에서 1.067947→0.119592 ms, M3493에서 6.033577→0.558745 ms였다. 전체 모델 채택 판단에는 앞의 native E2E 표를 사용한다. 이 payload/time으로 계산한 대역폭은 effective payload rate이며 하드웨어 DRAM counter 측정이 아니다.

이 prologue는 기존 eager와 완전 동일한 transcendental rounding을 보장하지 않는다. 최소 INT8 일치율 0.9999856353, 최대 dequant NRMSE 0.0001200669를 기록했다. 작은 prologue 차이가 diffusion 반복에서 최종 PNG 차이로 커질 수 있으므로 각 출력 PNG와 base-relative latent/image RMSE를 함께 남겼다.

[operator 원본](v3_situ_prologue_micro.json), [최종 production guard](v3_situ_prologue_guards.json), [독립 기준행렬 CPU proof](v3_situ_reference_cpu_proof.json), [SITU E2E 상세](V3_SITU_E2E_EVIDENCE.md).

## 6. Idol 50-step 결과와 한계

고정된 historical prepared RGB input, seed42, 50-step, CFG3, 262144 Gaussians를 사용했다. 평가 렌더는 기존 448px / pitch15 / 8 yaw 기준을 재현했다. 다른 512px / pitch14 renderer와 섞지 않았다. 새 Triton 재실행의 PLY와 8개 view는 historical reference와 동일했다.

| 경로 | 디노이저 | Prepared pipeline | Triton 대비 8-view mean RGB diff (0–255 단위) |
|---|---:|---:|---:|
| Flash v2, 같은 입력 | 118.008756 s | 138.141695 s | 0.385430 |
| Flash v3 + condition cache | 114.546987 s | 142.576155 s | 0.385864 |
| Sage v2, 같은 입력 | 101.904621 s | 121.854678 s | 0.411744 |
| Sage v3 + condition cache | 98.826237 s | 119.244456 s | 0.411744 |

Flash 디노이저는 2.93% 줄었지만 pipeline은 4.43초 더 걸렸다. 샘플링 밖의 합계 시간이 7.90초 늘었고 세부 stage timer가 없어 원인을 특정하지 않았다. 이 Flash 결과를 전체 pipeline 개선이라고 부르지 않는다. Sage는 디노이저 3.02%, prepared pipeline 2.14% 개선했다.

두 v3 결과는 threshold 0.40 / 0.45를 통과했고 유효한 finite 262144-point PLY를 만들었다. Flash v3의 PLY와 모든 8-view는 선택한 BN128 실험과 동일하다. Sage v3는 기존 Sage v2 및 historical Sage PLY/8-view와 동일하다.

Condition cache는 불변 projection·context RoPE·context refiner를 memoize한다. 2회 miss / 98회 hit, peak 160.195 MiB이고 수명 종료 시 비운다. 입력·parameter version, dtype/device와 backend token을 기준으로 무효화한다. 7개 exact full-model case가 통과했다. kernel schedule과 cache를 함께 바꾼 E2E 수치를 순수 kernel 개선으로 분리해 주장하지 않는다.

기존 전체 50-step 계측은 attention 62.28%, Linear 26.96%, Norm 4.27%, RoPE 3.82%, activation 0.73%였다. 주 길이는 H16, S12294이며 초기 S4096 micro case와 다르다. Cache 이후 실제 attention 호출은 2668회, fallback은 0회였다.

[최종 Flash sample](v3_idol_flash_v3_final/sample_metrics.json), [Flash visual](v3_idol_flash_v3_final/visual_metrics.json), [최종 Sage sample](v3_idol_sage_v3_final/sample_metrics.json), [Sage visual](v3_idol_sage_v3_final/visual_metrics.json), [Idol profile](v3_idol_sage_v2_profile/denoiser_profile.json), [cache exact test](v3_condition_cache_exact.json).

### 별도 approximate RoPE mode6: 기각

Strict bitwise 실패와 구분하기 위해, 가장 작은 operator 차이를 보인 arithmetic mode6을 별도 Sage-only approximate 실험으로 한 번 검사했다. 원래 strict 실패 판정과 파일을 수정하지 않았다.

Operator 11개 사례, NaN/Inf 분류, boundary/layout 거부, 16회 반복은 통과했다. 최대 NRMSE는 5.9531045e-6, 최대 차이는 1 FP16 ULP였다. S12294 operator wall은 median 0.402702→0.112316 ms, 3.58543×였다.

그러나 고정된 t=500 전체 denoiser forward에서 latent NRMSE가 **0.023442493**, camera가 **0.013836241**로, 사전에 정한 0.001 다음 단계 진입 기준을 넘었다. 출력 반복은 동일하고 108회 실제 fusion hit가 있었지만 수치 게이트를 통과하지 못했다. 이에 따라 **전체 모델 timing 및 새 50-step 실행은 하지 않았고 production에 채택하지 않았다**. 이는 사용자 기준인 8-view visual gate를 실패했다는 뜻이 아니라, 그 검증 단계에 진입하지 않았다는 뜻이다.

[Approximate RoPE 원본](v3_idol_rope6_approx_gate/result.json), [기각 상세](V3_IDOL_ROPE_APPROX.md), [직렬 실행 및 exit2 기록](v3_queue16/jobs.json).

## 7. 빌드·가드·정확도

최종 integrated build는 src의 모든 HIP 파일에서 총 89개 kernel을 생성했다.

| 파일 | Kernel 수 | VGPR spill / SGPR spill / scratch / warning |
|---|---:|---|
| rdna2_attention_v3.hip | 14 | 0 / 0 / 0 / 0 |
| rdna2_diffusion.hip | 69 | 0 / 0 / 0 / 0 |
| rdna2_idol_attention_v3.hip | 3 | 0 / 0 / 0 / 0 |
| 기존 rdna2_sage_flash_d64_v2.hip | 3 | 0 / 0 / 0 / 0 |

C++ compile/link stderr는 각각 0 byte다. HIP compiler는 /usr/bin/hipcc의 Ubuntu clang22.1.8, C++는 g++15.3.0, 런타임은 Python3.12.14 / PyTorch2.12.0+rocm10.2.0a20261011 / ABI1이다. 세 lab venv의 ABI가 일치한다. Upstream Triton의 runtime JIT warning이 남은 stderr와 이 저장소의 zero-warning build gate는 별개로 보존한다.

기존 test_guards를 유지했고, 일반 attention, 전용 Idol, scale boundary, SITU 독립 검사를 연결했다. 비정방 Sq≠Sk, tile boundary, 여러 B/H, causal, NaN, 정렬/stride/dtype/device 거부, zero/negative scale, 반복 16회, 독립 stream을 검사했다.

Finite scale이라도 내부 scale·log2(e)가 overflow할 수 있는 경계를 발견해 |scale|≤2^85로 제한했고, Idol의 -1e30 sentinel은 -infinity로 교정했다. 범위 밖은 명시적으로 fallback한다. 정상 actual-shape 입력 16개에서 수정 전후 bitwise 동일, max_abs=0.0이었다.

[최종 build와 각 source/binary SHA](v3_build/final_build.json), [전체 guard 성공 stdout](v3_queue14/00_corrected_full_guards.stdout.txt), [general guards](v3_attention_guards.json), [Idol guards](v3_idol_attention_guards.json), [scale guards](v3_attention_scale_guards.json), [정상 입력 parity](v3_scale_patch_normal_parity.json).

모든 가능한 FP16 tensor와 모든 prompt의 오차를 보증한 것은 아니다. 수치 게이트와 이미지 게이트의 범위는 보존된 입력·shape·prompt·seed에 대응한다. 학습/backward, 임의 additive mask, 임의 layout은 이번 forward-only API의 지원 범위가 아니다.

## 8. 비주얼 검토

Qwen 960×640의 최종 Flash/Sage PNG를 직접 확인했다. 선·의복·책·얼굴 구조가 유지됐고, Sage는 왼쪽 얼굴의 볼 하이라이트와 표정이 더 달라졌다. 이 입력에서는 새로 생긴 큰 깨짐이나 광범위 blur를 보지 못했다. Flash의 base-relative image RMSE가 더 작았다.

Qwen의 큰 two-reference controlled run은 base/Flash/Sage 모두 **NIGHT LIBRARY / OPEN 21:00**을 정확하게 읽을 수 있었다. 그러나 **base와 Flash의 왼쪽 인물에는 두 얼굴 또는 인물 중첩, 유령 윤곽이 뚜렷하게 존재**한다. Sage는 얼굴·자세·인물 중첩 양상이 더 바뀐다. 이 케이스는 텍스트 가독성을 확인하는 근거이며, 아티팩트 없는 전반 화질을 입증하는 근거로 취급하지 않는다. 좋은 그림이 나오는 다른 prompt로 원본을 대체하지 않았다.

MOSS native 최종 결과는 두 해상도의 base, old Flash/Sage, full+SITU, Flash/Sage+SITU 등 12개 PNG를 비교했다. **OPEN / 7 DAYS**가 모두 명확했고 글자 깨짐이나 새로 생긴 광범위 손상은 보지 못했다. 512 Flash 계열에는 base와 다른 흰 구분선이 있으며 old/new Flash에 공통으로 존재한다. 768에서는 차량·천장 조명·전시사진·나뭇잎과 반사 배치가 바뀌고, 특히 Sage의 좌측 차량 변화가 눈에 보인다.

이런 내용 차이를 무손실 결과라고 부르지 않는다. primary 960 Qwen 및 두 MOSS 사례에서는 관찰한 가독성과 세부 묘사가 유지됐다는 판정이며, 모든 prompt에 대한 보편적인 화질 보장은 아니다. 원본과 관찰 기록: [최종 native evidence](V3_FINAL_NATIVE_E2E.md).


PNG 파일 SHA에는 ComfyUI metadata가 포함되므로 반복성은 필요한 경우 decoded pixel SHA 또는 실제 float image/latent SHA로 판단했다. 원본 PNG는 변경하지 않았다.

## 9. 기각 및 교정 기록

실험 전체와 정확한 원본 경로는 [실험 인덱스](V3_EXPERIMENT_INDEX.md)에 정리한다.

- D128 P-LDS는 BM64보다 빨랐지만 최종 BM128보다 느렸다.
- D64 LDS padding 축소, BM192/256, Sage BN128, AMD23 compiler는 선택 경로보다 느려 채택하지 않았다.
- Attention IO fusion scalar/vec4/vec8은 수치 검사를 통과했지만 Qwen 실제 operator 시간이 늘어 기각했다.
- Qwen projection unroll2는 balanced 재측정에서 이득이 없어 dispatch에서 제거했다.
- RoPE 9가지 arithmetic 조합은 기존 strict bitwise 게이트에 실패했다. strict 경로로 채택하지 않았다.
- 초기 Idol visual 실패는 서로 다른 prepared input 및 renderer protocol을 비교한 문제를 분리해 수정했다. 고정 입력으로 v2 historical 결과가 재현됐으며 compiler를 원인으로 단정하지 않았다.
- 새 SITU guard에서 처음 쓴 Sylvester H256은 실제 regular-H4 transform과 달랐다. 실패 source/JSON/stderr를 보존한 뒤, upstream 식과 CPU bitwise 대조해 reference만 수정했다. kernel 또는 허용오차를 바꾸지 않았다.
- Qwen 초기 CLI 오류, IO 정렬 reference의 contiguous no-op 문제, CPU torch import 환경 오류도 삭제하지 않았다.

VAE/Norm/Modulation은 이번 범위에서 새 변경의 E2E 이득을 입증한 항목이 없어 추가하지 않았다. 이들 모두에 새 커널을 구현·벤치한 것은 아니다. RoPE 후보는 위 수치 게이트에서 기각했고, MOSS SITU는 실제 전체 모델 이득까지 확인한 경우다.

## 10. 재현 방법과 파일 위치

빌드와 전체 가드:

```bash
./build.sh
~/DevSpace/qwen-image-21-rdna2-lab01/.venv/bin/python -B bench/test_guards.py
```

최종 native diffusion / controlled accuracy / fingerprint 실행의 정확한 argv는 [queue15 plan](v3_queue15_plan.json)에 있다. [직렬 큐 기록](v3_queue15/jobs.json)은 각 subprocess의 시작·종료·exit status와 stdout/stderr를 보존한다. 같은 out 디렉터리를 재사용해 원본 결과를 덮어쓰지 말고 새 out 경로로 재현한다. 한 GPU에서 여러 항목을 동시에 실행하지 않는다.

API 사용, 모드 구분 및 upstream fallback 범위는 [V3_API](../docs/V3_API.md), 전체 모델 세부 기록은 [E2E evidence](V3_E2E_EVIDENCE.md)를 참고한다. 원본 JSON/PNG/PLY와 실패 실험 source는 저장소에 남기고, 재생성 가능한 runtime cache와 바이너리는 gitignore로 분리했다. 최종 source/library SHA는 build manifest 및 각 요청 metadata에 기록했다.

Idol의 최종 50-step은 SITU 추가 이전의 C++ build로 실행했지만, 이후에도 dedicated attention HIP binary와 Idol C++ include는 byte-identical이다. Diffusion SITU mode3 추가는 해당 Idol 호출 경로를 바꾸지 않았다. 각 측정의 실제 extension SHA를 그대로 남겼고, 서로 다른 build를 같은 파일이라고 부르지 않는다. [attention library stability](v3_attention_final_library_stability.json).

## 11. 업스트림 보존과 최종 판정

모든 실행 후 처음 기록과 비교한 결과, 세 upstream lab의 **추가 0 / 삭제 0 / 변경 0**이었다.

| 랩 | 전체 lstat 항목 | 내용 SHA를 비교한 source/config 파일 |
|---|---:|---:|
| Qwen | 57998 | 1646 |
| MOSS | 123456 | 1389 |
| Idol | 9929 | 150 |

주 보호 수단은 실제 read-only bind mount다. 독립 비교는 이름·종류·크기·mtime/ctime·symlink 및 일정 범위의 source/config 내용 SHA를 사용했다. 대형 model weights와 모든 venv binary의 전체 byte hash를 계산했다는 의미는 아니다. [최종 비교 요약](v3_upstream_after.summary.json), [초기 inventory](v3_upstream_before.json.gz), [최종 inventory](v3_upstream_after.json.gz).

Git ignore 대상이던 실험 text log 42개는 원본을 유지한 채 byte-identical .txt 사본으로 보존하고 링크를 연결했다. 총 1,205,941 bytes의 모든 사본 SHA가 원본과 일치한다. [공유 가능한 로그 목록](v3_shared_text_logs.json). Runtime cache, model weights, 재빌드할 .so/.o는 결과물 커밋에 포함하지 않는다.

채택한 D128 attention·exact GEMM dispatch·C++ shim·MOSS SITU·전용 Idol v3/cache는 위의 실제 모델 실행과 각 경계 게이트를 통과했다. 가장 큰 확실한 이득은 MOSS 768×1152의 Sage+SITU였다. Idol에서는 기존 벽을 큰 폭으로 낮추지 못했고, 검증된 denoiser 개선은 약 3%다. 큰 Qwen 기본 baseline의 재현성과 two-reference 이미지 품질, MOSS conditioning의 프로세스 간 차이도 해결된 것으로 포장하지 않았다.

작업은 perf/v3-sage-d128-20261127 브랜치에서 마무리한다. 원본과 실패 기록을 포함한 최종 커밋 ID는 해당 브랜치의 git log 및 작업 완료 메시지에서 확인할 수 있다.

