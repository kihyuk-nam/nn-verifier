"""certificate.dump(tree) — BaB 트리·잎 계수 덤프(체커용 형식 초안 `nn_verifier-cert-0`). 체커는 6단계.

보장하는 것: 덤프는 verify()가 남긴 트리 그대로(잎마다 분할 조건·L·상태)이며 JSON 직렬화 가능하다.
보장하지 않는 것: 인증서의 독립 검사(체커 없음) — 지금은 기록 형식일 뿐이다.
"""

from __future__ import annotations

FORMAT = "nn_verifier-cert-0"


def dump(tree: list[dict]) -> dict:
    leaves = [
        {
            "id": n["id"],
            "splits": list(n["splits"]),
            "L": n["L"],
            "status": n["status"],
            **({"leaf_L": n["leaf_L"]} if "leaf_L" in n else {}),
        }  # 9d: 잎 판정 L(추상화 L과 별도)
        for n in tree
        if not n["children"]
    ]
    out = {"format": FORMAT, "nodes": len(tree), "leaves": leaves, "proved": sum(1 for lf in leaves if lf["status"] == "proved")}
    n_leaf = sum(1 for lf in leaves if lf["status"] == "leaf_proved")  # 순서 9d: 잎 정확 판정이 증명한 조각(없으면 키 없음)
    if n_leaf:
        out["leaf_proved"] = n_leaf
    return out
