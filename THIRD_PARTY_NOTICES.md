# THIRD_PARTY_NOTICES

이 저장소가 선택 의존(optional extra)으로 사용하거나 코드를 차용한 제3자 소프트웨어의 라이선스 고지(검토 v0.3 L-3, HANDOFF-08-L H8L-3).
코드를 파일·블록 단위로 옮긴 경우 해당 파일 머리에 "Portions from auto_LiRPA (BSD-3-Clause, © The α,β-CROWN Team)"를 적고 여기에 항목을 더한다.
2026-10-02 기준 차용한 코드는 없다(`src/nn_verifier/abstraction/lirpa.py`는 auto_LiRPA를 import해 호출하는 어댑터이며 코드 복사가 아니다).

## auto_LiRPA

- 저장소: https://github.com/Verified-Intelligence/auto_LiRPA (커밋 `5a098e8f9fb5786a428a024981d833d303921f2d`, "June 2026 release", v0.7.2)
- 사용 형태: `pip install .[lirpa]` 선택 의존 — `abstraction="lirpa"` 오라클 엔진(`src/nn_verifier/abstraction/lirpa.py`)에서 import.
- 라이선스: BSD-3-Clause. 원문(저장소 `LICENSE` 전재):

```
Copyright (C) 2021-2026 The α,β-CROWN Team
See CONTRIBUTORS for the list of all contributors and their affiliations.
    Team leaders: 
         Faculty: Huan Zhang <huan@huan-zhang.com> (UIUC)
         Student: Xiangru Zhong <xiangru4@illinois.edu> (UIUC)
    Current developers:
                  Duo Zhou <duozhou2@illinois.edu> (UIUC)
                  Keyi Shen <keyis2@illinois.edu> (UIUC/Georgia Tech)
                  Hesun Chen <hesunc2@illinois.edu> (UIUC)
                  Haoyu Li <haoyuli5@illinois.edu> (UIUC)
                  Ruize Gao <ruizeg2@illinois.edu> (UIUC)
                  Hao Cheng <haoc539@illinois.edu> (UIUC)
                  Zhouxing Shi <zhouxingshichn@gmail.com> (UCLA/UC Riverside)
                  Lei Huang <leih5@illinois.edu> (UIUC)
                  Taobo Liao <taobol2@illinois.edu> (UIUC)
                  Jorge Chavez <jorgejc2@illinois.edu> (UIUC)

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

- 학술 인용(관례): Xu·Shi·Zhang 외, NeurIPS 2020 (https://arxiv.org/abs/2002.12920); α-CROWN ICLR 2021 (https://arxiv.org/abs/2011.13824); β-CROWN NeurIPS 2021 (https://arxiv.org/abs/2103.06624).
- 금지: auto_LiRPA·α,β-CROWN 팀의 이름을 이 도구의 보증·홍보에 쓰지 않는다(BSD-3 3항).
