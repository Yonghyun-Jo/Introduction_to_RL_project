#!/usr/bin/env python3
"""Contact Force Comparison 실험 — figure + table 생성.

config.yaml의 conditions를 읽어서:
  1. figures/  → PDF 플롯
  2. tables/   → LaTeX table snippet (\\input으로 포함)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ═══════════════════════════════════════════════════════════════════
# Config loading
# ═══════════════════════════════════════════════════════════════════

def load_config(exp_dir: Path) -> dict:
    with open(exp_dir / "config.yaml", "r") as f:
        return yaml.safe_load(f)


# ═══════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════

def load_contact_force(exp_dir: Path, condition_id: str) -> dict:
    """contact_force.csv → dict with time, fz_total, push, fz_left, fz_right."""
    cf_path = exp_dir / condition_id / "contact_force.csv"
    with open(cf_path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(x) for x in row] for row in reader if row]
    arr = np.array(rows)
    t = arr[:, header.index("time")]
    t = t - t[0]
    lz = np.abs(arr[:, header.index("foot_force_lz")])
    rz = np.abs(arr[:, header.index("foot_force_rz")])
    push = arr[:, header.index("push_active")]
    return {
        "time": t,
        "fz_left": lz,
        "fz_right": rz,
        "fz_total": lz + rz,
        "push": push,
    }


def detect_step_peaks(fz: np.ndarray, push: np.ndarray,
                      min_force: float = 200.0,
                      min_distance: int = 20) -> dict:
    """Step별 peak Fz 검출 (minimum distance 적용).

    Returns dict with 'all', 'push', 'no_push' peak arrays.
    """
    peaks_all = []
    peaks_push = []
    peaks_no_push = []

    i = 1
    while i < len(fz) - 1:
        if fz[i] > fz[i - 1] and fz[i] > fz[i + 1] and fz[i] > min_force:
            # local max found — scan ahead for higher peak within min_distance
            best_i = i
            j = i + 1
            while j < min(i + min_distance, len(fz) - 1):
                if fz[j] > fz[best_i]:
                    best_i = j
                j += 1

            peaks_all.append(fz[best_i])
            if push[best_i] > 0.5:
                peaks_push.append(fz[best_i])
            else:
                peaks_no_push.append(fz[best_i])
            i = best_i + min_distance  # skip ahead
        else:
            i += 1

    return {
        "all": np.array(peaks_all),
        "push": np.array(peaks_push),
        "no_push": np.array(peaks_no_push),
    }


# ═══════════════════════════════════════════════════════════════════
# Figure generation
# ═══════════════════════════════════════════════════════════════════

def _setup_style():
    """논문용 matplotlib 스타일."""
    # 2단 논문에서 컬럼 폭으로 축소돼도 읽히도록 폰트/선을 적당히 크게 (중간값).
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "lines.linewidth": 2.1,
        "axes.linewidth": 1.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,      # TrueType (editable in Illustrator)
        "ps.fonttype": 42,
    })


def fig_histogram(conditions: list[dict], data: dict[str, dict],
                  body_weight: float, fig_dir: Path):
    """Total Fz density histogram — 조건별 겹쳐 그리기."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for cond in conditions:
        fz = data[cond["id"]]["fz_total"]
        ax.hist(fz, bins=150, alpha=0.45, color=cond["color"],
                label=cond["label"], density=True, edgecolor="none")

    ax.axvline(body_weight, color="black", ls="--", lw=1.0, alpha=0.5,
               label=f"Body weight ({body_weight:.0f} N)")
    ax.set_xlabel("Total Vertical Contact Force $F_z$ [N]")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 2500)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    path = fig_dir / "contact_force_histogram.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


def fig_cdf_tail(conditions: list[dict], data: dict[str, dict],
                 body_weight: float, fig_dir: Path):
    """Survival function (1 - CDF) — tail 영역에서의 차이가 확연히 보임."""
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for cond in conditions:
        fz = np.sort(data[cond["id"]]["fz_total"])
        survival = 1.0 - np.arange(1, len(fz) + 1) / len(fz)
        ax.plot(fz, survival, color=cond["color"], lw=1.5,
                ls=cond.get("linestyle", "-"), label=cond["label"])

    ax.set_yscale("log")
    ax.axvline(body_weight, color="black", ls="--", lw=0.8, alpha=0.4,
               label=f"Body weight ({body_weight:.0f} N)")
    ax.set_xlabel("Total Vertical Contact Force $F_z$ [N]")
    ax.set_ylabel("P($F_z$ > x)")
    ax.set_xlim(0, 4000)
    ax.set_ylim(1e-5, 1)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2, which="both")
    fig.tight_layout()
    path = fig_dir / "contact_force_cdf_tail.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


def fig_peak_boxplot(conditions: list[dict], peaks: dict[str, dict],
                     body_weight: float, fig_dir: Path):
    """Step별 peak Fz — box + strip plot."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))

    peak_data = [peaks[c["id"]]["all"] for c in conditions]
    labels = [c["label"] for c in conditions]
    colors = [c["color"] for c in conditions]
    positions = list(range(1, len(conditions) + 1))

    bp = ax.boxplot(peak_data, positions=positions, widths=0.5,
                    patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    rng = np.random.default_rng(42)
    for i, (pks, color) in enumerate(zip(peak_data, colors)):
        n_show = min(len(pks), 300)
        idx = rng.choice(len(pks), n_show, replace=False)
        jitter = rng.uniform(-0.15, 0.15, n_show)
        ax.scatter(positions[i] + jitter, pks[idx],
                   s=3, alpha=0.25, color=color, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak $F_z$ per Step [N]")
    ax.axhline(body_weight, color="black", ls="--", lw=0.8, alpha=0.4)
    ax.grid(axis="y", alpha=0.2)

    for i, (pks, color) in enumerate(zip(peak_data, colors)):
        mean_v = np.mean(pks)
        p95_v = np.percentile(pks, 95)
        y_top = ax.get_ylim()[1]
        ax.text(positions[i], y_top * 0.97,
                f"$\\mu$={mean_v:.0f}\nP95={p95_v:.0f}",
                ha="center", va="top", fontsize=7, color=color,
                fontweight="bold")

    fig.tight_layout()
    path = fig_dir / "contact_force_peak_boxplot.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


def fig_combined(conditions: list[dict], data: dict[str, dict],
                 peaks: dict[str, dict], body_weight: float, fig_dir: Path):
    """논문 메인 figure: (a) CDF tail + (b) peak boxplot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5),
                                    gridspec_kw={"width_ratios": [1.2, 1]})

    # (a) Survival function
    for cond in conditions:
        fz = np.sort(data[cond["id"]]["fz_total"])
        survival = 1.0 - np.arange(1, len(fz) + 1) / len(fz)
        ax1.plot(fz, survival, color=cond["color"], lw=1.5,
                 ls=cond.get("linestyle", "-"), label=cond["label"])

    ax1.set_yscale("log")
    ax1.axvline(body_weight, color="black", ls="--", lw=0.8, alpha=0.4,
                label=f"Body weight ({body_weight:.0f} N)")
    ax1.set_xlabel("Total Vertical Contact Force $F_z$ [N]")
    ax1.set_ylabel("P($F_z$ > x)")
    ax1.set_xlim(0, 4000)
    ax1.set_ylim(1e-5, 1)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.2, which="both")
    ax1.set_title("(a) Contact Force Survival Function")

    # (b) Peak boxplot
    peak_data = [peaks[c["id"]]["all"] for c in conditions]
    labels = [c["label"] for c in conditions]
    colors = [c["color"] for c in conditions]
    positions = list(range(1, len(conditions) + 1))

    bp = ax2.boxplot(peak_data, positions=positions, widths=0.5,
                     patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.5))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    rng = np.random.default_rng(42)
    for i, (pks, color) in enumerate(zip(peak_data, colors)):
        n_show = min(len(pks), 300)
        idx = rng.choice(len(pks), n_show, replace=False)
        jitter = rng.uniform(-0.15, 0.15, n_show)
        ax2.scatter(positions[i] + jitter, pks[idx],
                    s=3, alpha=0.25, color=color, zorder=3)

    ax2.set_xticks(positions)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Peak $F_z$ per Step [N]")
    ax2.axhline(body_weight, color="black", ls="--", lw=0.8, alpha=0.4)
    ax2.grid(axis="y", alpha=0.2)
    ax2.set_title("(b) Peak Contact Force per Step")

    for i, (pks, color) in enumerate(zip(peak_data, colors)):
        mean_v = np.mean(pks)
        p95_v = np.percentile(pks, 95)
        y_top = ax2.get_ylim()[1]
        ax2.text(positions[i], y_top * 0.97,
                 f"$\\mu$={mean_v:.0f}\nP95={p95_v:.0f}",
                 ha="center", va="top", fontsize=7, color=color,
                 fontweight="bold")

    fig.tight_layout()
    path = fig_dir / "contact_force_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


def _compute_metrics(d: dict) -> dict:
    """한 조건의 8개 지표 계산 (표/막대 figure 공용)."""
    fz = d["fz_total"]
    rate = _loading_rate(fz, d["time"])
    mean = float(np.mean(fz))
    return {
        "Mean": mean,
        "Std": float(np.std(fz)),
        "P95": float(np.percentile(fz, 95)),
        "P99": float(np.percentile(fz, 99)),
        "Max": float(np.max(fz)),
        "Crest": float(np.max(fz) / mean),
        "Rate P95": float(np.percentile(rate, 95)) / 1000.0,   # kN/s
        "Rate Max": float(np.max(rate)) / 1000.0,              # kN/s
    }


def fig_normalized_bar(conditions: list[dict], data: dict[str, dict], fig_dir: Path):
    """표 전체를 한 장으로: 모든 지표를 첫 조건(No-Est) 기준 정규화한 grouped bar.

    Mean(invariant)은 1.0으로 평탄 → 공정성. Impact severity 블록에서 Ours가 뚝 떨어짐.
    """
    metric_groups = [
        ("Invariant", ["Mean"]),
        ("Bulk distribution", ["Std", "P95", "P99"]),
        ("Impact severity", ["Max", "Crest", "Rate P95", "Rate Max"]),
    ]
    metrics = [m for _, ms in metric_groups for m in ms]
    mvals = {c["id"]: _compute_metrics(data[c["id"]]) for c in conditions}
    vals = np.array([[mvals[c["id"]][m] for m in metrics] for c in conditions])  # (n_cond, n_metric)
    norm = vals / vals[0:1, :]  # 첫 조건(No-Est) 기준

    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(metrics))
    n = len(conditions)
    w = 0.8 / n
    for i, c in enumerate(conditions):
        ax.bar(x + (i - (n - 1) / 2) * w, norm[i], w,
               color=c["color"], label=c["label"], alpha=0.9)
    ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.5)

    idx = 0
    for gname, ms in metric_groups:
        ax.text(idx + (len(ms) - 1) / 2, 1.21, gname,
                ha="center", fontsize=9, style="italic", color="gray")
        idx += len(ms)
        if idx < len(metrics):
            ax.axvline(idx - 0.5, color="gray", lw=0.6, alpha=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylabel(f"Relative to {conditions[0]['label']} (lower is better)")
    ax.set_ylim(0, 1.28)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = fig_dir / "contact_force_metrics_bar.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


def fig_loading_rate(conditions: list[dict], data: dict[str, dict], fig_dir: Path):
    """Loading rate dFz/dt 분위수 곡선 — 전 분위수에서 가장 낮은 정책이 가장 부드러운 로딩."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    pct = np.arange(50, 100.01, 0.5)
    for cond in conditions:
        d = data[cond["id"]]
        rate = _loading_rate(d["fz_total"], d["time"])
        ax.plot(pct, np.percentile(rate, pct) / 1000.0, color=cond["color"],
                ls=cond.get("linestyle", "-"), lw=1.8, label=cond["label"])
    ax.set_yscale("log")
    ax.set_xlabel("Percentile of loading-rate samples [%]")
    ax.set_ylabel(r"Loading rate $\dot F_z$ [kN/s]")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.2, which="both")
    fig.tight_layout()
    path = fig_dir / "contact_force_loading_rate.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  [fig] {path.name}")


# ═══════════════════════════════════════════════════════════════════
# LaTeX table generation
# ═══════════════════════════════════════════════════════════════════

def _bold_best(values: list[float], fmt: str = ".0f", lower_is_better: bool = True) -> list[str]:
    """최적값을 bold 처리한 문자열 리스트 반환."""
    best = min(values) if lower_is_better else max(values)
    result = []
    for v in values:
        s = f"{v:{fmt}}"
        if v == best:
            s = f"\\textbf{{{s}}}"
        result.append(s)
    return result


def _loading_rate(fz: np.ndarray, t: np.ndarray) -> np.ndarray:
    """양(+) 방향 loading rate dFz/dt [N/s] — 하중이 실리는 순간의 충격 전이율.

    충격량 보존으로 평균 Fz는 체중에 고정되므로, 정책 차이는 '같은 면적을
    얼마나 부드럽게(낮은 dF/dt) 전달하느냐'에 나타난다. 1kHz 샘플 기준 전진차분.
    """
    dt = np.diff(t)
    dfz = np.diff(fz)
    valid = dt > 0
    rate = np.zeros_like(dfz)
    rate[valid] = dfz[valid] / dt[valid]
    return rate[rate > 0]


def table_contact_force_stats(conditions: list[dict], data: dict[str, dict],
                              table_dir: Path):
    """접촉력 분포 통계 테이블.

    Mean Fz는 충격량 보존(impulse balance)으로 체중에 고정되어 정책 비교 의미가
    없으므로 'invariant(공정성 확인용)'로 강등한다. 실제 비교는 분포의
    평평함/꼬리(Std, P95, P99, Max, Crest factor)와 충격 전이율(loading rate)로 한다.
    """
    rows = []
    for cond in conditions:
        cid = cond["id"]
        if cond.get("pending") or cid not in data:
            rows.append({"label": cond["label"], "pending": True})
            continue
        d = data[cid]
        fz = d["fz_total"]
        rate_pos = _loading_rate(fz, d["time"])
        rows.append({
            "label": cond["label"],
            "pending": False,
            "mean": float(np.mean(fz)),
            "std": float(np.std(fz)),
            "p95": float(np.percentile(fz, 95)),
            "p99": float(np.percentile(fz, 99)),
            "max": float(np.max(fz)),
            "rate_p95": float(np.percentile(rate_pos, 95)) / 1000.0,  # kN/s
            "rate_max": float(np.max(rate_pos)) / 1000.0,             # kN/s
        })

    n_data = len(rows)            # 데이터 컬럼 수 (pending 포함)
    n_col = n_data + 1
    col_spec = "l" + "c" * n_data

    # pending 조건은 "---"로, 나머지 중 best만 bold (lower=better).
    def _cells(key: str, fmt: str = ".0f") -> list[str]:
        vals = [r[key] for r in rows if not r["pending"]]
        best = min(vals) if vals else None
        out = []
        for r in rows:
            if r["pending"]:
                out.append("---")
            else:
                s = f"{r[key]:{fmt}}"
                if best is not None and r[key] == best:
                    s = r"\textbf{" + s + "}"
                out.append(s)
        return out

    active_means = [r["mean"] for r in rows if not r["pending"]]
    mean_span = f"{np.mean(active_means):.0f}" if active_means else "---"
    stds, p95s, p99s, maxs = _cells("std"), _cells("p95"), _cells("p99"), _cells("max")
    rate_p95s, rate_maxs = _cells("rate_p95"), _cells("rate_max")

    # unit은 그룹 소제목으로 올리고 행 라벨은 짧게 유지 → 표 폭 축소.
    lines = [
        r"% Auto-generated by data/generate_all.py — DO NOT EDIT",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
        r"Metric & " + " & ".join(r["label"] for r in rows) + r" \\",
        r"\midrule",
        # (1) 충격량 보존으로 체중에 고정 → 공정성 확인용, 비교 아님.
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{Mean support} [N] --- invariant} \\",
        r"\quad Mean & \multicolumn{" + str(n_data) + r"}{c}{" + mean_span + r"\ \ (\textit{= body weight, all policies})} \\",
        r"\midrule",
        # (2) 접촉력 분포 — 폭(Std)·꼬리(P95/P99)·극값(Max), 단위 동일 [N].
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{Distribution} [N]} \\",
        r"\quad Std & " + " & ".join(stds) + r" \\",
        r"\quad P95 & " + " & ".join(p95s) + r" \\",
        r"\quad P99 & " + " & ".join(p99s) + r" \\",
        r"\quad Max & " + " & ".join(maxs) + r" \\",
        r"\midrule",
        # (3) 충격 전이율 — 단위가 달라 별도 그룹.
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{Loading rate} $\dot{F}_z$ [kN/s]} \\",
        r"\quad P95 & " + " & ".join(rate_p95s) + r" \\",
        r"\quad Max & " + " & ".join(rate_maxs) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    path = table_dir / "tab_contact_force_stats.tex"
    path.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {path.name}")


def table_peak_force_stats(conditions: list[dict], peaks: dict[str, dict],
                           table_dir: Path):
    """Step별 Peak Fz 통계 (전체 / push / no-push 구분)."""
    rows = []
    for cond in conditions:
        p_all = peaks[cond["id"]]["all"]
        p_push = peaks[cond["id"]]["push"]
        p_nopush = peaks[cond["id"]]["no_push"]
        rows.append({
            "label": cond["label"],
            "all_mean": np.mean(p_all),
            "all_std": np.std(p_all),
            "all_p95": np.percentile(p_all, 95),
            "all_max": np.max(p_all),
            "push_mean": np.mean(p_push) if len(p_push) > 0 else float("nan"),
            "push_p95": np.percentile(p_push, 95) if len(p_push) > 0 else float("nan"),
            "nopush_mean": np.mean(p_nopush) if len(p_nopush) > 0 else float("nan"),
            "nopush_p95": np.percentile(p_nopush, 95) if len(p_nopush) > 0 else float("nan"),
        })

    # Bold best values
    all_means = _bold_best([r["all_mean"] for r in rows])
    all_stds = _bold_best([r["all_std"] for r in rows])
    all_p95s = _bold_best([r["all_p95"] for r in rows])
    all_maxs = _bold_best([r["all_max"] for r in rows])
    push_means = _bold_best([r["push_mean"] for r in rows])
    push_p95s = _bold_best([r["push_p95"] for r in rows])
    nopush_means = _bold_best([r["nopush_mean"] for r in rows])
    nopush_p95s = _bold_best([r["nopush_p95"] for r in rows])

    n_data = len(rows)
    col_spec = "l" + "c" * n_data
    n_col = n_data + 1
    lines = [
        r"% Auto-generated by data/generate_all.py — DO NOT EDIT",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
        r"Metric & " + " & ".join(r["label"] for r in rows) + r" \\",
        r"\midrule",
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{All Steps}} \\",
        r"\quad Mean $\pm$ Std [N] & " + " & ".join(
            f"{m} $\\pm$ {s}" for m, s in zip(all_means, all_stds)) + r" \\",
        r"\quad P95 [N] & " + " & ".join(all_p95s) + r" \\",
        r"\quad Max [N] & " + " & ".join(all_maxs) + r" \\",
        r"\midrule",
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{During Push}} \\",
        r"\quad Mean [N] & " + " & ".join(push_means) + r" \\",
        r"\quad P95 [N] & " + " & ".join(push_p95s) + r" \\",
        r"\midrule",
        r"\multicolumn{" + str(n_col) + r"}{l}{\textit{Normal Walking}} \\",
        r"\quad Mean [N] & " + " & ".join(nopush_means) + r" \\",
        r"\quad P95 [N] & " + " & ".join(nopush_p95s) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    path = table_dir / "tab_peak_force_stats.tex"
    path.write_text("\n".join(lines) + "\n")
    print(f"  [tab] {path.name}")


# ═══════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════

def generate(exp_dir: Path, fig_dir: Path, table_dir: Path):
    """Contact force comparison 실험의 전체 출력 생성."""
    _setup_style()
    config = load_config(exp_dir)
    conditions = config["conditions"]
    body_weight = config["robot"]["body_weight_N"]
    # pending: true 인 조건은 아직 데이터 없음 → 표에 자리(—)만, figure/통계는 제외.
    active = [c for c in conditions if not c.get("pending")]

    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data (active only)
    data: dict[str, dict] = {}
    peaks: dict[str, dict] = {}
    for cond in active:
        cid = cond["id"]
        print(f"  Loading {cond['label']} ({cid})...")
        d = load_contact_force(exp_dir, cid)
        data[cid] = d
        peaks[cid] = detect_step_peaks(d["fz_total"], d["push"])
        n_all = len(peaks[cid]["all"])
        n_push = len(peaks[cid]["push"])
        print(f"    samples={len(d['time'])}, peaks={n_all} (push={n_push})")
    for cond in conditions:
        if cond.get("pending"):
            print(f"  [pending] {cond['label']} ({cond['id']}) — 표에 자리만 (데이터 미수집)")

    # 2. Figures (active only)
    print("\n  Generating figures...")
    fig_loading_rate(active, data, fig_dir)

    # 3. Tables (main table includes pending columns as placeholders)
    print("\n  Generating tables...")
    table_contact_force_stats(conditions, data, table_dir)

    # 4. Summary to terminal
    print(f"\n  {'─'*72}")
    print(f"  {'Condition':<22s} {'Mean':>7s} {'Std':>7s} {'P95':>7s} {'P99':>7s} {'Max':>7s} {'Crest':>6s} {'RateMax':>8s}")
    print(f"  {'(Mean=invariant)':<22s} {'[N]':>7s} {'[N]':>7s} {'[N]':>7s} {'[N]':>7s} {'[N]':>7s} {'':>6s} {'[kN/s]':>8s}")
    print(f"  {'─'*72}")
    for cond in active:
        d = data[cond["id"]]
        fz = d["fz_total"]
        mean = np.mean(fz)
        rate_max = np.max(_loading_rate(fz, d["time"])) / 1000.0
        print(f"  {cond['label']:<22s} {mean:>7.0f} {np.std(fz):>7.0f} {np.percentile(fz, 95):>7.0f} "
              f"{np.percentile(fz, 99):>7.0f} {np.max(fz):>7.0f} {np.max(fz)/mean:>6.2f} {rate_max:>8.0f}")

    print(f"\n  {'Condition':<22s} {'PeakMean':>9s} {'PeakP95':>9s} {'PeakMax':>9s}")
    print(f"  {'─'*55}")
    for cond in active:
        p = peaks[cond["id"]]["all"]
        print(f"  {cond['label']:<22s} {np.mean(p):>9.0f} {np.percentile(p, 95):>9.0f} "
              f"{np.max(p):>9.0f}")
