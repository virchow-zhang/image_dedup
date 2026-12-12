"""
命令行入口（v6）
================
三个模式：
  cross  跨文件查重（同一张图是否在多处出现）
  intra  图内复用（同一张组图里 panel 之间是否重叠/复用/复制粘贴）
  both   两者都跑（默认）

用法：
    python image_dedup.py <目录>
    python image_dedup.py <目录> --mode intra
    python image_dedup.py <目录> --mode both --report report.html
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from . import report as report_mod
from .crossfile import find_cross_duplicates, scan_directory
from .imaging import decode, discover
from .output import atomic_text
from .panels import segment_panels
from .within import analyze_regions


def _fix_console():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _panel_of(panels, bbox):
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    for p in panels:
        if p.x <= cx <= p.x + p.w and p.y <= cy <= p.y + p.h:
            return p.index
    return None


def analyze_intra(
    root: Path,
    min_inliers: int,
    ncc_threshold: float,
    verbose: bool = True,
    *,
    paths=None,
    issues=None,
):
    files = discover(root, issues) if paths is None else paths
    results = []
    for i, path in enumerate(files, 1):
        try:
            gray = cv2.cvtColor(decode(path, color=True)[0], cv2.COLOR_BGR2GRAY)
            panels = segment_panels(gray)
            raw = analyze_regions(gray, panels, min_inliers, ncc_threshold)
        except Exception as exc:
            if issues is None:
                raise
            issues.append(dict(path=str(path), stage="图内", error=str(exc)))
            continue
        findings = []
        for m in raw:
            findings.append(
                {
                    "figure": str(path),
                    "method": m.meta.get("method", "SIFT"),
                    "a_bbox": m.a_bbox,
                    "b_bbox": m.b_bbox,
                    "transform": m.transform,
                    "ncc": m.ncc,
                    "n_inliers": m.n_inliers,
                    "score": m.score,
                    "a_panel": _panel_of(panels, m.a_bbox),
                    "b_panel": _panel_of(panels, m.b_bbox),
                }
            )
        results.append({"path": str(path), "panels": panels, "findings": findings})
        if verbose and findings:
            for f in findings:
                pa = f"P{f['a_panel']}" if f["a_panel"] is not None else "?"
                pb = f"P{f['b_panel']}" if f["b_panel"] is not None else "?"
                evidence = (
                    "整块相关验证" if f["method"] == "panel_ncc" else f"内点={f['n_inliers']}"
                )
                print(
                    f"  [{i}/{len(files)}] {Path(path).name}: {pa}↔{pb} "
                    f"{f['transform']} 相似度={f['ncc']:.3f} {evidence}"
                )
    return results


def main(argv=None):
    _fix_console()
    ap = argparse.ArgumentParser(
        prog="image_dedup_v6", description="科研图片查重工具 v6 —— 跨文件查重 + 图内 panel 复用检测"
    )
    ap.add_argument("directory", nargs="?", default=".", help="要扫描的目录")
    ap.add_argument("--mode", choices=["cross", "intra", "both"], default="both")
    ap.add_argument("--report", default=None, help="HTML 报告输出路径")
    ap.add_argument("--json", default=None, help="JSON 结果输出路径")
    ap.add_argument("--workers", type=int, default=min(16, (os.cpu_count() or 4)))
    ap.add_argument(
        "--hash-threshold", type=int, default=12, help="pHash 差异阈值（256 位），越小越严格"
    )
    ap.add_argument("--min-votes", type=int, default=2, help="跨文件投票：至少几种结构检测器通过")
    ap.add_argument("--min-inliers", type=int, default=14, help="图内匹配：RANSAC 最少内点数")
    ap.add_argument(
        "--ncc-threshold", type=float, default=0.55, help="图内匹配：归一化互相关验证阈值"
    )
    ap.add_argument(
        "--no-thumbnails", action="store_true", help="报告不内嵌图片（报告很小，但看不到图）"
    )
    ap.add_argument(
        "--candidate-threshold",
        type=int,
        default=0,
        help="候选生成 pHash 距离上限（0=自动，放宽可召回任意角度旋转）",
    )
    ap.add_argument(
        "--no-subimage", action="store_true", help="关闭子图/裁剪检测（金字塔模板匹配）"
    )
    ap.add_argument("--subimage-threshold", type=float, default=0.85, help="子图/裁剪相关系数阈值")
    ap.add_argument(
        "--no-features",
        action="store_true",
        help="关闭跨图特征级判定（更快更省内存，但漏掉变换叠加类复用）",
    )
    ap.add_argument(
        "--no-bow", action="store_true", help="关闭 ORB 词袋候选（它只为特征级判定供候选）"
    )
    ap.add_argument("--no-edge", action="store_true", help="关闭边缘重叠/拼接检测")
    ap.add_argument("--edge-threshold", type=float, default=0.55, help="边缘重叠得分阈值")
    ap.add_argument("--no-report", action="store_true", help="只输出 JSON")
    ap.add_argument("--strict", action="store_true", help="出现跳过、截断或错误时返回 2")
    args = ap.parse_args(argv)
    if args.no_report and (args.report or not args.json):
        ap.error("--no-report 需同时指定 --json，且不能指定 --report")
    if args.workers < 1 or args.min_inliers < 3 or not 1 <= args.min_votes <= 3:
        ap.error("workers ≥ 1，min-inliers ≥ 3，min-votes 为 1 至 3")
    if not all(0 <= v <= 256 for v in (args.hash_threshold, args.candidate_threshold)):
        ap.error("哈希距离范围为 0 至 256")
    if not all(
        0 <= v <= 1 for v in (args.ncc_threshold, args.subimage_threshold, args.edge_threshold)
    ):
        ap.error("相关系数和边缘阈值范围为 0 至 1")

    root = Path(args.directory).resolve()
    if not root.is_dir():
        print(f"错误: 目录不存在: {root}")
        return 1

    report_path = Path(args.report) if args.report else root / "image_dedup_v6_report.html"
    for target, extensions in [(report_path, (".html", ".htm")), (args.json, (".json",))]:
        if target and (Path(target).suffix.lower() not in extensions or Path(target).is_dir()):
            ap.error(f"无效输出路径 {target}，要求扩展名 {extensions}")
    issues = []
    paths = discover(root, issues)
    if not paths:
        issues.append(dict(path=str(root), stage="目录", error="未发现支持的图片"))
    t_start = time.perf_counter()
    print("=" * 64)
    print("  🔬 科研图片查重工具 v6")
    print(f"  扫描目录: {root}")
    print(f"  模式: {args.mode}")
    print("=" * 64)

    cross_matches, recs = [], []
    if args.mode in ("cross", "both"):
        t0 = time.perf_counter()
        recs = scan_directory(
            str(root),
            workers=args.workers,
            paths=paths,
            issues=issues,
            compute_bow=not (args.no_features or args.no_bow),
        )
        print(f"[1] 载入 {len(recs)} 张图片 ({time.perf_counter() - t0:.1f}s)")
        t1 = time.perf_counter()
        cross_matches = find_cross_duplicates(
            recs,
            phash_threshold=args.hash_threshold,
            min_votes=args.min_votes,
            verbose=True,
            candidate_threshold=args.candidate_threshold,
            detect_subimage=not args.no_subimage,
            subimage_threshold=args.subimage_threshold,
            detect_edge=not args.no_edge,
            edge_threshold=args.edge_threshold,
            detect_features=not args.no_features,
            use_bow=not args.no_bow,
            workers=args.workers,
            issues=issues,
        )
        print(f"[2] 跨文件查重: {len(cross_matches)} 对 ({time.perf_counter() - t1:.1f}s)")

    intra_results = []
    if args.mode in ("intra", "both"):
        t2 = time.perf_counter()
        intra_results = analyze_intra(
            root, args.min_inliers, args.ncc_threshold, paths=paths, issues=issues
        )
        n_find = sum(len(r["findings"]) for r in intra_results)
        print(f"[3] 图内复用检测: {n_find} 处 ({time.perf_counter() - t2:.1f}s)")

    elapsed = time.perf_counter() - t_start

    analyzed = {r.path for r in recs} | {str(Path(r["path"]).resolve()) for r in intra_results}
    meta = dict(
        version="6.0",
        directory=str(root),
        elapsed=round(elapsed, 3),
        n_images=len(analyzed),
        discovered=len(paths),
        issues=issues,
        counts={"cross": len(recs), "intra": len(intra_results)},
        options=vars(args),
    )
    if not args.no_report:
        report_mod.write_review(
            report_path, meta, intra_results, cross_matches, not args.no_thumbnails
        )
        print(f"HTML 报告 {report_path}")
    if args.json:
        payload = dict(
            meta,
            cross=[asdict(m) for m in cross_matches],
            intra=[
                dict(
                    path=r["path"],
                    figure=r["path"],
                    findings=r["findings"],
                    panels=[p.bbox for p in r["panels"]],
                )
                for r in intra_results
                if r["findings"]
            ],
        )
        with atomic_text(args.json) as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"JSON 结果 {args.json}")
    for issue in issues:
        print(f"警告 [{issue['stage']}] {issue['path']} {issue['error']}", file=sys.stderr)
    print(f"发现 {len(paths)} 张，已分析 {len(analyzed)} 张，警告 {len(issues)} 条")
    print(
        f"图内线索 {sum(len(r['findings']) for r in intra_results)} 处，跨文件线索 {len(cross_matches)} 对"
    )
    return 2 if issues and args.strict else 0
