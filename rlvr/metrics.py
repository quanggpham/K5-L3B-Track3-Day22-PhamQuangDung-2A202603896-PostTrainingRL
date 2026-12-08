"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must share the same non-empty key set")

    by_family: dict[str, list[str]] = {}
    for row_id in sorted(keys):
        if not _is_nonempty_str(row_id):
            raise ValueError("All IDs must be non-empty strs")
        if not (_is_finite_real(a[row_id]) and _is_finite_real(b[row_id])):
            raise ValueError("All values in a and b must be finite numbers")
        fam = families[row_id]
        if not _is_nonempty_str(fam):
            raise ValueError("All family names must be non-empty strs")
        by_family.setdefault(fam, []).append(row_id)

    sorted_fams = sorted(by_family.keys())
    fam_deltas: list[list[float]] = [
        [float(a[row_id]) - float(b[row_id]) for row_id in by_family[fam]]
        for fam in sorted_fams
    ]

    total_n = len(keys)
    point_est = sum(sum(deltas) for deltas in fam_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (tuple, list)):
        raise ValueError("k_list must be a sequence of positive ints")
    ks: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        ks.append(k)

    if not rows:
        return {}

    by_ckpt: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(row_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strs")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        by_ckpt.setdefault(ckpt, {}).setdefault(row_id, []).append(row)

    def _compute_metrics(id_groups: dict[str, list[dict]]) -> dict:
        all_rows = [r for group in id_groups.values() for r in group]
        greedy_rows = [r for r in all_rows if r["greedy"]]
        metrics: dict[str, float] = {}
        for k in ks:
            p_vals = []
            for group in id_groups.values():
                sampled = [r for r in group if not r["greedy"]]
                c = sum(r["correct"] for r in sampled)
                p_vals.append(pass_at_k(len(sampled), c, k))
            metrics[f"pass_at_{k}"] = float(sum(p_vals) / len(p_vals))
        metrics["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        metrics["format_rate"] = float(sum(1 for r in all_rows if r["formatted"]) / len(all_rows))
        metrics["truncation_rate"] = float(sum(1 for r in all_rows if r["truncated"]) / len(all_rows))
        metrics["mean_length"] = float(sum(r["length"] for r in all_rows) / len(all_rows))
        return metrics

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        id_map = by_ckpt[ckpt]
        by_family: dict[str, dict[str, list[dict]]] = {}

        for row_id, group in id_map.items():
            fams = {r["family"] for r in group}
            if len(fams) != 1:
                raise ValueError(f"Multiple families for ({ckpt!r}, {row_id!r})")
            fam = next(iter(fams))

            sample_indices = [r["sample_idx"] for r in group]
            if len(set(sample_indices)) != len(sample_indices):
                raise ValueError(f"Duplicate sample_idx for ({ckpt!r}, {row_id!r})")

            greedy_count = sum(1 for r in group if r["greedy"])
            sampled_count = len(group) - greedy_count
            if greedy_count != 1 or sampled_count < 1:
                raise ValueError(f"Need exactly 1 greedy and >=1 sampled for ({ckpt!r}, {row_id!r})")
            if any(k > sampled_count for k in ks):
                raise ValueError(f"k in k_list exceeds sampled count for ({ckpt!r}, {row_id!r})")

            by_family.setdefault(fam, {})[row_id] = group

        entry = _compute_metrics(id_map)
        entry["by_family"] = {
            fam: _compute_metrics(by_family[fam]) for fam in sorted(by_family.keys())
        }
        result[ckpt] = entry

    return result
