"""colab/ 벤치마크 실행 노트북 생성기 — scripts/benchmarks.json 한 곳에서 노트북 세 개를 만든다.

  benchmarks_cpu19.ipynb       CPU 런타임, 원 측정이 CPU인 19개
  benchmarks_gpu5.ipynb        T4 GPU 런타임, 원 측정이 Colab T4인 5개
  benchmarks_cpu_extra5.ipynb  (실험) CPU 런타임에서 그 5개 — 측정한 적 없음

노트북은 실행기다: 알고리즘 코드가 없고 scripts/run_benchmarks.py만 부른다. 벤치마크 표를 고치면 이 파일을 다시 돌린다:
  python colab/make_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = json.loads((HERE.parent / "scripts" / "benchmarks.json").read_text(encoding="utf-8"))
REPO = "kihyuk-nam/nn-verifier"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(keepends=True)}


SETUP = '''
# 셀 1 — 저장소 받기 + 가상 환경 + 패키지 (2~5분). 다시 실행해도 된다(이미 된 것은 건너뜀).
import os, subprocess, sys

def sh(cmd, **kw):
    # 명령을 실행한다. 실패하면 출력의 끝부분을 보여 주고 멈춘다.
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        print(out[-4000:])
        raise RuntimeError(f"명령 실패(종료 코드 {r.returncode}): {' '.join(map(str, cmd))}")
    return out

REPO_URL = "https://github.com/__REPO__"
REPO_DIR = "/content/nn-verifier"
VENV = "/content/venv"
PY = f"{VENV}/bin/python"
if not os.path.isdir(REPO_DIR):
    sh(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR])
os.chdir(REPO_DIR)

def _ready():
    return os.path.exists(PY) and subprocess.run([PY, "-c", "import torch, onnx, onnxruntime, scipy"], capture_output=True).returncode == 0
if not _ready():
    # Colab 이미지에는 ensurepip가 없어 보통의 venv 생성이 실패한다 → 시스템 pip를 빌려 쓰는 venv로 다시 만든다.
    r = subprocess.run(["python3", "-m", "venv", "--clear", VENV], capture_output=True, text=True)
    if r.returncode != 0:
        sh(["python3", "-m", "venv", "--clear", "--system-site-packages", "--without-pip", VENV])
    if DEVICE == "cuda":
        sh([PY, "-m", "pip", "install", "-q", "torch==2.14.0", "numpy==2.5.3", "scipy==1.18.1", "onnx==1.23.0",
            "onnxruntime==1.30.0", "z3-solver==5.1.0.0", "ortools==9.15.6755", "pytest==9.1.1"])
    else:
        sh([PY, "-m", "pip", "install", "-q", "-r", "envs/requirements.txt"])
os.environ["PYTHONPATH"] = f"{REPO_DIR}/src"
print(sh([PY, "-c", "import os, sys, nn_verifier, torch, onnxruntime; print('python', sys.version.split()[0], '| torch', torch.__version__, '| onnxruntime', onnxruntime.__version__, '| cuda', torch.cuda.is_available(), '| cpu', os.cpu_count())"]))
if DEVICE == "cuda":
    ok = sh([PY, "-c", "import torch; print(torch.cuda.is_available())"]).strip()
    assert ok == "True", "GPU가 없다 — 런타임 → 런타임 유형 변경 → T4 GPU로 바꾼 뒤 셀 0부터 다시 실행"
'''.replace("__REPO__", REPO)

RECORD = '''
# 셀 2 — 기록 위치 준비 + 실행 도우미. 세션이 끊기면 셀 0~2를 다시 실행한 뒤, 돌리던 벤치마크 셀을 다시 누른다(이어 달리기).
import base64, csv, glob, time
from collections import Counter

if RECORD == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = DRIVE_DIR
elif RECORD == "github":
    from google.colab import userdata
    _tok = userdata.get("GH_TOKEN")          # Colab 왼쪽 열쇠 아이콘(보안 비밀)에 GH_TOKEN으로 넣는다. 셀에 적지 않는다.
    assert _tok and GITHUB_REPO, "RECORD = 'github'이면 GITHUB_REPO와 보안 비밀 GH_TOKEN이 필요하다"
    _auth = base64.b64encode(f"x-access-token:{_tok}".encode()).decode()
    GIT_ENV = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
                   GIT_CONFIG_VALUE_0=f"AUTHORIZATION: basic {_auth}")   # 토큰은 환경 변수로만 넘긴다(주소·명령줄에 넣지 않음)
    RES_REPO = "/content/results-repo"
    if not os.path.isdir(RES_REPO):
        sh(["git", "clone", "--branch", GITHUB_BRANCH, f"https://github.com/{GITHUB_REPO}", RES_REPO], env=GIT_ENV)
    else:
        sh(["git", "-C", RES_REPO, "pull", "--ff-only"], env=GIT_ENV)
    BASE = f"{RES_REPO}/nn-verifier-results"
else:
    BASE = "/content/results"   # 세션이 끝나면 사라진다
os.makedirs(BASE, exist_ok=True)
if not RUN_NAME:
    _old = sorted(d for d in os.listdir(BASE) if d.startswith(RUN_PREFIX + "-") and os.path.isdir(f"{BASE}/{d}"))
    if _old and not NEW_RUN:
        RUN_NAME = _old[-1]                      # 가장 최근 실행을 이어 달린다
        print("이어 달리기:", RUN_NAME, "(새로 시작하려면 셀 0에서 NEW_RUN = True)")
    else:
        RUN_NAME = f"{RUN_PREFIX}-{time.strftime('%Y%m%d')}"   # Colab 시계(UTC) 기준 날짜
        _n = 2
        while os.path.exists(f"{BASE}/{RUN_NAME}"):            # 같은 날 두 번째 실행부터 -02, -03 …
            RUN_NAME = f"{RUN_PREFIX}-{time.strftime('%Y%m%d')}-{_n:02d}"
            _n += 1
        print("새 실행:", RUN_NAME)
OUT_DIR = f"{BASE}/{RUN_NAME}"
os.makedirs(OUT_DIR, exist_ok=True)
print("결과 폴더:", OUT_DIR)

def save(msg):
    # GitHub 기록일 때만: 결과 CSV를 커밋하고 올린다(인스턴스별 result.json 폴더는 올리지 않는다).
    if RECORD != "github":
        return
    sh(["git", "-C", RES_REPO, "add", "--", *glob.glob(f"{OUT_DIR}/*.csv")])
    if subprocess.run(["git", "-C", RES_REPO, "diff", "--cached", "--quiet"]).returncode != 0:
        sh(["git", "-C", RES_REPO, "-c", "user.name=colab", "-c", "user.email=colab@users.noreply.github.com", "commit", "-q", "-m", msg])
        sh(["git", "-C", RES_REPO, "push", "-q"], env=GIT_ENV)
        print("GitHub에 올림:", msg)

def run(names):
    # 벤치마크를 차례로 돌린다. 출력은 그대로 흘려 보여 준다. 끝난 인스턴스는 CSV에 남아 다음 실행에서 건너뛴다.
    for name in names:
        cmd = [PY, "scripts/run_benchmarks.py", "--bench", name, "--device", DEVICE, "--out-dir", OUT_DIR]
        if LIMIT:
            cmd += ["--limit", str(LIMIT)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            if "UserWarning" in line or line.startswith("  return torch.as_tensor"):
                continue
            print(line[:400], end="")
        p.wait()
        save(f"{RUN_NAME}: {name}")

def summary():
    print(f"{'benchmark':42s} {'rows':>10s}  verdicts")
    for b in BENCHES:
        c = Counter()
        f = f"{OUT_DIR}/{b}.csv"
        if os.path.exists(f):
            for r in csv.DictReader(open(f, newline="", encoding="utf-8")):
                c[r["RESULT_STR"]] += 1
        print(f"{b:42s} {sum(c.values()):4d}/{TOTAL[b]:<5d}  " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))
'''


def notebook(fname: str, title: str, device: str, group: str, run_name: str, intro: str) -> None:
    rows = [b for b in TAB["benchmarks"] if b["group"] == group]
    names = [b["name"] for b in rows]
    cells = [
        md(f"""
# {title}

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/colab/{fname})

{intro}

**쓰는 법**

1. 셀 0(설정) → 셀 1(설치) → 셀 2(기록 위치)를 차례로 실행한다.
2. 돌리고 싶은 벤치마크의 셀을 실행한다. 하나씩 돌려도 되고, 맨 아래 "여러 개 실행" 셀에 이름을 적어 묶어 돌려도 된다.
3. 세션이 끊기면 셀 0~2를 다시 실행하고 같은 벤치마크 셀을 다시 누른다. 끝난 인스턴스는 건너뛴다(이어 달리기). 잃는 것은 끊긴 순간 돌던 인스턴스 하나다.
4. 결과는 실행마다 `<기록 위치>/<노트북 이름>-<날짜>/` 폴더에 쌓인다. 셀 2는 가장 최근 폴더를 자동으로 이어 달린다. 처음부터 다시 재려면 셀 0에서 `NEW_RUN = True`로 한 번 실행한다.

**시간 표시** — 각 벤치마크 제목의 "최악"은 인스턴스 제한 시간의 합이다(이보다 오래 걸리지 않는다). "원 측정"은 Windows 8코어에서 잰 실행 시간 합이다. Colab에서는 이보다 길다.

이 노트북은 실행기다. 검증 알고리즘 코드는 없고 `scripts/run_benchmarks.py`를 부른다. 채점은 하지 않는다. 프로파일 설명은 `docs/REPRODUCE.md`.
"""),
        code(f"""
# 셀 0 — 설정
RECORD = "drive"          # 결과를 둘 곳: "drive"(Google Drive, 권장) | "github"(내 저장소) | "local"(세션이 끝나면 사라짐)
DRIVE_DIR = "/content/drive/MyDrive/nn-verifier-results"
GITHUB_REPO = ""          # RECORD = "github"일 때: "내계정/저장소". 토큰은 Colab 보안 비밀 GH_TOKEN에 넣는다.
GITHUB_BRANCH = "main"
RUN_PREFIX = "{run_name}"
RUN_NAME = ""             # 비워 두면 자동: 가장 최근 실행 폴더(RUN_PREFIX-날짜)를 이어 달리고, 없으면 오늘 날짜로 새로 만든다. 이름을 적으면 그 폴더를 쓴다.
NEW_RUN = False           # True: 이어 달리지 않고 오늘 날짜로 새 실행을 시작한다. 시작한 뒤에는 False로 되돌린다(안 그러면 끊길 때마다 새 폴더가 생긴다).
LIMIT = None              # 숫자를 넣으면 벤치마크마다 앞의 N건만(동작 확인용). 전체는 None.

DEVICE = "{device}"       # 이 노트북의 장치(바꾸지 않는다)
BENCHES = {json.dumps(names)}
TOTAL = {json.dumps({b["name"]: b["instances"] for b in rows})}
"""),
        code(SETUP),
        code(RECORD),
    ]
    for b in rows:
        m = "집계 없음" if b["measured_h"] is None else f"{b['measured_h']:.1f} h"
        note = f" · {b['note']}" if b["note"] else ""
        cells.append(md(f"### {b['name']}\n\n{b['category']} · 인스턴스 {b['instances']}개 · 최악 {b['timeout_sum_h']:.1f} h · 원 측정 {m}({b['measured_on']}){note}"))
        cells.append(code(f'run(["{b["name"]}"])'))
    listing = ",\n".join(f'    "{n}"' for n in names)
    cells += [
        md("## 여러 개 실행\n\n돌릴 이름만 남기고 실행한다. 위에서부터 차례로 돈다. 이미 끝난 벤치마크는 바로 지나간다."),
        code(f"run([\n{listing},\n])"),
        md("## 요약\n\n결과 폴더의 CSV를 읽어 벤치마크별 판정 수를 보여 준다. 언제든 실행해도 된다."),
        code("summary()"),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
                                       "colab": {"provenance": []}, **({"accelerator": "GPU"} if device == "cuda" else {})},
          "nbformat": 4, "nbformat_minor": 5}
    (HERE / fname).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", fname, len(cells), "cells")


if __name__ == "__main__":
    notebook("benchmarks_cpu19.ipynb", "nn-verifier 벤치마크 실행 — CPU 19개 (Colab CPU)", "cpu", "cpu", "colab-cpu19",
             "원 측정이 CPU였던 벤치마크 19개를 **Colab CPU 런타임**에서 돌린다. Colab CPU는 2코어라서 원 측정(Windows 8코어)보다 느리다. "
             "제한 시간 근처의 인스턴스는 `timeout`으로 바뀔 수 있어, 점수는 `docs/RESULTS.md`보다 낮게 나올 수 있다. PC가 있으면 `scripts/run_benchmarks.py --group cpu`가 원 측정에 더 가깝다.")
    notebook("benchmarks_gpu5.ipynb", "nn-verifier 벤치마크 실행 — GPU 5개 (Colab T4)", "cuda", "gpu", "colab-gpu5",
             "원 측정이 Colab T4였던 벤치마크 5개를 **T4 GPU 런타임**에서 돌린다(런타임 → 런타임 유형 변경 → T4 GPU). "
             "무료 GPU는 사용량 한도가 있어 하루에 다 못 돌릴 수 있다. 벤치마크 하나씩 돌리고, 끊기면 이어 달린다.")
    notebook("benchmarks_cpu_extra5.ipynb", "nn-verifier 벤치마크 실행 — (실험) GPU 벤치마크 5개를 CPU로", "cpu", "gpu", "colab-cpu-extra5",
             "**실험용이다. 이 조합은 측정한 적이 없다.** 원 측정이 GPU였던 5개를 Colab CPU 런타임에서 돌린다(24개 전부를 CPU로 돌릴 때 쓴다). "
             "큰 망이 Colab 메모리(약 12 GB)에 올라가지 않을 수 있고, 대부분의 인스턴스가 제한 시간까지 갈 수 있다. "
             "`challenging_certified_training_2026`은 CPU 프리셋이 없어 `default`로 돈다.")
