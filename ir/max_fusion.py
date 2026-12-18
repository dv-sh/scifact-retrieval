"""Train-only fusion of the saved SciFact first-stage runs.

``python -m ir.max_fusion tune`` searches RRF and normalized-score weights on the
fit portion of the train split and writes ``ir/cache/max_fusion_config.json``.
It does not read the test split.

``python -m ir.max_fusion test`` applies the frozen config to the test queries,
saves ``fused_sel`` / ``fused_sel@train``, and scores the test run once.
"""
from __future__ import annotations

import argparse
import heapq
import math
from collections import defaultdict

from ir.max_common import (
    CACHE_DIR,
    FUSION_CONFIG_PATH,
    POOL_K,
    TOP_K,
    append_log,
    fmt_metrics,
    key_present,
    load_ranking,
    load_scores,
    metrics_on,
    read_json,
    score_test,
    train_bundle,
    write_json,
)
from ir.runs import list_runs, save_run

# Broken run. Rerankers and partial HyDE runs are not first-stage systems.
# ft_* train runs are in-sample: those bi-encoders were fit on the full train
# split, so train nDCG is not comparable to zero-shot runs and cannot set weights.
SKIP_NAMES = {"dense_gte_base"}
SKIP_PREFIXES = ("rerank_", "hyde_", "fused_", "rrf_", "pg_", "ft_")

RRF_KS = (20, 40, 60, 100)
CD_WEIGHTS = (0.0, 0.5, 1.0, 2.0, 3.0)
# A searched config replaces the equal-weight baseline only with a real fit gain.
MIN_NDCG_GAIN = 0.002
MIN_RECALL_GAIN = 0.005
MAX_NDCG_DROP_FOR_RECALL = 0.005


def discover_systems() -> list[str]:
    """Systems that already have both a test run and a train run, with scores."""
    names = set(list_runs())
    found = []
    for name in sorted(names):
        if "@" in name or name in SKIP_NAMES or name.startswith(SKIP_PREFIXES):
            continue
        train_name = f"{name}@train"
        if train_name not in names:
            continue
        if load_scores(train_name) is None or load_scores(name) is None:
            continue
        found.append(name)
    if "dense_bge_base" not in found or "bm25" not in found:
        raise RuntimeError(f"expected core runs to be present, found {found}")
    return found


def _pack_queries(
    systems: list[str],
    rankings: dict[str, dict[str, list[str]]],
    score_maps: dict[str, dict[str, list[float]]],
    qrels: dict[str, dict[str, int]],
    query_ids: list[str],
) -> list[dict]:
    packs = []
    for qid in query_ids:
        relevant = qrels[qid]
        grade = {doc_id: grade for doc_id, grade in relevant.items() if grade > 0}
        ideal = sorted(grade.values(), reverse=True)[:10]
        idcg = sum(value / math.log2(index + 2) for index, value in enumerate(ideal))
        per_system = []
        for name in systems:
            docs = rankings[name].get(qid, [])[:TOP_K]
            raw = score_maps[name].get(qid, [])[: len(docs)]
            if len(raw) != len(docs):
                raise RuntimeError(f"{name} scores and docs diverged for {qid}")
            per_system.append({"docs": docs, "scores": raw})
        packs.append(
            {
                "qid": qid,
                "grade": grade,
                "n_rel": len(relevant),
                "idcg": idcg,
                "systems": per_system,
            }
        )
    return packs


def _rrf_contrib(docs: list[str], k: int) -> list[tuple[str, float]]:
    return [(doc_id, 1.0 / (k + rank + 1)) for rank, doc_id in enumerate(docs)]


def _normalized_contrib(docs: list[str], scores: list[float], mode: str) -> list[tuple[str, float]]:
    if not docs:
        return []
    if mode == "minmax":
        lo = min(scores)
        hi = max(scores)
        span = hi - lo
        if span <= 1e-12:
            return [(doc_id, 1.0) for doc_id in docs]
        return [(doc_id, (score - lo) / span) for doc_id, score in zip(docs, scores)]
    mean = sum(scores) / len(scores)
    var = sum((score - mean) ** 2 for score in scores) / len(scores)
    std = var ** 0.5
    if std <= 1e-12:
        return [(doc_id, 0.0) for doc_id in docs]
    return [(doc_id, (score - mean) / std) for doc_id, score in zip(docs, scores)]


def _build_contribs(packs: list[dict], method: str, k: int) -> list[list[list[tuple[str, float]]]]:
    """contribs[query][system] = [(doc, unweighted score), ...]."""
    built = []
    for pack in packs:
        rows = []
        for system in pack["systems"]:
            if method == "rrf":
                rows.append(_rrf_contrib(system["docs"], k))
            else:
                rows.append(_normalized_contrib(system["docs"], system["scores"], method))
        built.append(rows)
    return built


def _score_weights(
    packs: list[dict],
    contribs: list[list[list[tuple[str, float]]]],
    weights: list[float],
    depth: int = POOL_K,
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, list[float]]]:
    ndcg = 0.0
    recall10 = 0.0
    recall100 = 0.0
    recall_pool = 0.0
    run: dict[str, list[str]] = {}
    score_map: dict[str, list[float]] = {}
    n = len(packs)
    for pack, rows in zip(packs, contribs):
        acc: dict[str, float] = {}
        for weight, pairs in zip(weights, rows):
            if weight == 0.0:
                continue
            for doc_id, value in pairs:
                acc[doc_id] = acc.get(doc_id, 0.0) + weight * value
        if not acc:
            ranked: list[tuple[str, float]] = []
        elif len(acc) > depth:
            ranked = heapq.nlargest(depth, acc.items(), key=lambda item: (item[1], item[0]))
            ranked.sort(key=lambda item: (-item[1], item[0]))
        else:
            ranked = sorted(acc.items(), key=lambda item: (-item[1], item[0]))
        grade = pack["grade"]
        idcg = pack["idcg"]
        dcg = 0.0
        hits10 = 0
        hits100 = 0
        hits_pool = 0
        for index, (doc_id, _value) in enumerate(ranked):
            if doc_id not in grade:
                continue
            hits_pool += 1
            if index < 100:
                hits100 += 1
            if index < 10:
                hits10 += 1
                dcg += grade[doc_id] / math.log2(index + 2)
        ndcg += (dcg / idcg) if idcg else 0.0
        n_rel = pack["n_rel"]
        if n_rel:
            recall10 += hits10 / n_rel
            recall100 += hits100 / n_rel
            recall_pool += hits_pool / n_rel
        run[pack["qid"]] = [doc_id for doc_id, _value in ranked]
        score_map[pack["qid"]] = [float(value) for _doc_id, value in ranked]
    metrics = {
        "nDCG@10": ndcg / n,
        "Recall@10": recall10 / n,
        "Recall@100": recall100 / n,
        "Recall@pool": recall_pool / n,
    }
    return metrics, run, score_map


def _union_recall(packs: list[dict]) -> float:
    total = 0.0
    n = len(packs)
    for pack in packs:
        pool = set()
        for system in pack["systems"]:
            pool.update(system["docs"])
        n_rel = pack["n_rel"]
        if not n_rel:
            continue
        hits = sum(1 for doc_id in pack["grade"] if doc_id in pool)
        # grade map drops non-positive labels; count qrel keys via n_rel and grade keys.
        # Positives are exactly the grade keys when every qrel grade is > 0.
        total += hits / n_rel
    return total / n


def _weight_dict(systems: list[str], weights: list[float]) -> dict[str, float]:
    return {name: float(weight) for name, weight in zip(systems, weights) if weight != 0.0}


def _evaluate_official(run: dict[str, list[str]], qrels: dict, query_ids: list[str]) -> dict[str, float]:
    trimmed = {qid: docs[:TOP_K] for qid, docs in run.items()}
    return metrics_on(trimmed, qrels, query_ids)


def tune() -> None:
    bundle = train_bundle()
    qrels = bundle["qrels"]
    fit_ids = bundle["fit_ids"]
    dev_ids = bundle["dev_ids"]
    systems = discover_systems()
    print(f"systems ({len(systems)}): {', '.join(systems)}", flush=True)
    print(f"fit {len(fit_ids)}  dev {len(dev_ids)}  train {len(qrels)}", flush=True)
    print(
        f"API keys present: OPENAI={key_present('OPENAI_API_KEY')} "
        f"ANTHROPIC={key_present('ANTHROPIC_API_KEY')}",
        flush=True,
    )

    rankings = {}
    score_maps = {}
    for name in systems:
        rankings[name] = load_ranking(f"{name}@train")
        score_maps[name] = load_scores(f"{name}@train")
        missing = [qid for qid in qrels if qid not in rankings[name]]
        if missing:
            raise RuntimeError(f"{name}@train is missing {len(missing)} train queries")
        scores_desc = score_maps[name][fit_ids[0]]
        if len(scores_desc) >= 2 and scores_desc[0] < scores_desc[-1]:
            raise RuntimeError(f"{name}@train scores are not best-first")

    fit_packs = _pack_queries(systems, rankings, score_maps, qrels, fit_ids)
    dev_packs = _pack_queries(systems, rankings, score_maps, qrels, dev_ids)
    union = _union_recall(fit_packs)
    print(f"fit union-of-top-100 recall {union:.4f}", flush=True)

    print("\nindividual fit / dev", flush=True)
    individuals = {}
    for name in systems:
        fit_m = metrics_on(rankings[name], qrels, fit_ids)
        dev_m = metrics_on(rankings[name], qrels, dev_ids)
        all_m = metrics_on(rankings[name], qrels, list(qrels))
        individuals[name] = {"fit": fit_m, "dev": dev_m, "train": all_m}
        print(
            f"  {name:<22} fit {fmt_metrics(fit_m)}   dev {fmt_metrics(dev_m)}",
            flush=True,
        )

    # Positive grades only? Recorded so the CE trainer knows the label set.
    grades = defaultdict(int)
    for rel in qrels.values():
        for grade in rel.values():
            grades[int(grade)] += 1
    print(f"qrel grade counts: {dict(grades)}", flush=True)

    candidates: list[dict] = []
    contrib_cache: dict[tuple, list] = {}
    scored_weights: dict[tuple, dict] = {}

    def contribs_for(method: str, k: int, packs: list[dict]) -> list:
        key = (method, k, len(packs), packs[0]["qid"] if packs else "")
        cached = contrib_cache.get(key)
        if cached is None:
            cached = _build_contribs(packs, method, k)
            contrib_cache[key] = cached
        return cached

    def consider(method: str, weights: list[float], k: int, tag: str, packs: list[dict]) -> dict[str, float]:
        key = (method, int(k), tuple(round(weight, 4) for weight in weights))
        cached = scored_weights.get(key)
        if cached is not None:
            return cached
        metrics, _run, _scores = _score_weights(packs, contribs_for(method, k, packs), weights)
        candidates.append(
            {
                "tag": tag,
                "method": method,
                "k": k,
                "weights": _weight_dict(systems, weights),
            "fit": metrics,
        }
        )
        scored_weights[key] = metrics
        return metrics

    # Equal-weight RRF over every non-empty subset, four k values.
    n_sys = len(systems)
    subset_count = 0
    for mask in range(1, 1 << n_sys):
        base = [1.0 if mask & (1 << index) else 0.0 for index in range(n_sys)]
        active = [systems[index] for index, weight in enumerate(base) if weight]
        for k in RRF_KS:
            consider("rrf", base, k, "subset:" + "+".join(active), fit_packs)
            subset_count += 1
        if subset_count % 200 == 0:
            print(f"  subset configs {subset_count}", flush=True)
    print(f"subset configs {subset_count}", flush=True)

    def coordinate_descent(method: str, k: int, start: list[float], tag: str) -> list[float]:
        weights = list(start)
        order = sorted(range(n_sys), key=lambda index: -individuals[systems[index]]["fit"]["nDCG@10"])
        for _pass in range(2):
            for index in order:
                current = weights[index]
                best_weight = current
                best_ndcg = -1.0
                for trial in CD_WEIGHTS:
                    weights[index] = trial
                    metrics = consider(method, weights, k, tag, fit_packs)
                    if metrics["nDCG@10"] > best_ndcg + 1e-12:
                        best_ndcg = metrics["nDCG@10"]
                        best_weight = trial
                weights[index] = best_weight
        return weights

    ones = [1.0] * n_sys
    for k in RRF_KS:
        coordinate_descent("rrf", k, ones, f"cd-rrf-k{k}")
    coordinate_descent("minmax", 0, ones, "cd-minmax")
    coordinate_descent("zscore", 0, ones, "cd-zscore")

    # Strength-proportional start, then one coordinate pass is already inside two passes.
    top_names = sorted(systems, key=lambda name: -individuals[name]["fit"]["nDCG@10"])[:4]
    proportional = [1.0 if name in top_names else 0.0 for name in systems]
    coordinate_descent("rrf", 60, proportional, "cd-rrf-top4")
    coordinate_descent("minmax", 0, proportional, "cd-minmax-top4")

    print(f"scored {len(candidates)} fit configs", flush=True)

    def fit_ndcg(row: dict) -> float:
        return row["fit"]["nDCG@10"]

    def fit_recall(row: dict) -> float:
        return row["fit"]["Recall@100"]

    best_ndcg_row = max(candidates, key=lambda row: (fit_ndcg(row), fit_recall(row)))
    # Equal-weight RRF of every discovered system at k=60 is the pre-registered baseline.
    baseline_rows = [
        row
        for row in candidates
        if row["method"] == "rrf"
        and row["k"] == 60
        and set(row["weights"]) == set(systems)
        and all(abs(weight - 1.0) < 1e-9 for weight in row["weights"].values())
    ]
    if not baseline_rows:
        raise RuntimeError("equal-weight RRF k=60 baseline was not scored")
    baseline = baseline_rows[0]
    if any(abs(row["fit"]["nDCG@10"] - baseline["fit"]["nDCG@10"]) > 1e-9 for row in baseline_rows):
        raise RuntimeError("duplicate equal-weight baselines disagreed")
    print(f"baseline equal RRF k=60 fit {fmt_metrics(baseline['fit'])}", flush=True)
    print(
        f"grid best nDCG fit {fmt_metrics(best_ndcg_row['fit'])}  {best_ndcg_row['method']} "
        f"k={best_ndcg_row['k']} {best_ndcg_row['weights']}",
        flush=True,
    )

    def beats_baseline(row: dict) -> bool:
        ndcg_gain = row["fit"]["nDCG@10"] - baseline["fit"]["nDCG@10"]
        recall_gain = row["fit"]["Recall@100"] - baseline["fit"]["Recall@100"]
        ndcg_drop = baseline["fit"]["nDCG@10"] - row["fit"]["nDCG@10"]
        if ndcg_gain >= MIN_NDCG_GAIN:
            return True
        if recall_gain >= MIN_RECALL_GAIN and ndcg_drop <= MAX_NDCG_DROP_FOR_RECALL:
            return True
        return False

    ndcg_pool = [row for row in candidates if beats_baseline(row)]
    if ndcg_pool:
        selected = max(ndcg_pool, key=lambda row: (fit_ndcg(row), fit_recall(row)))
        selection_note = "fit grid beat the equal-weight RRF baseline by the pre-registered margin"
    else:
        selected = baseline
        selection_note = "fit grid did not beat equal-weight RRF k=60 by the pre-registered margin"
    print(f"selected: {selection_note}", flush=True)
    print(
        f"  {selected['method']} k={selected['k']} {selected['weights']}  fit {fmt_metrics(selected['fit'])}",
        flush=True,
    )

    # Recall-oriented pool: highest fit Recall@200 among configs near the best fit nDCG.
    # Recall@pool is recall inside the saved depth (up to 200), not truncated at 100.
    ndcg_cutoff = best_ndcg_row["fit"]["nDCG@10"] - 0.01
    recall_pool = [row for row in candidates if row["fit"]["nDCG@10"] >= ndcg_cutoff]
    recall_selected = max(
        recall_pool,
        key=lambda row: (row["fit"]["Recall@pool"], row["fit"]["Recall@100"], row["fit"]["nDCG@10"]),
    )
    print(
        f"recall pool: {recall_selected['method']} k={recall_selected['k']} "
        f"{recall_selected['weights']}  fit {fmt_metrics(recall_selected['fit'])} "
        f"R@pool {recall_selected['fit']['Recall@pool']:.4f}",
        flush=True,
    )

    def materialize(row: dict, packs: list[dict]) -> tuple[dict, dict, dict]:
        weights = [row["weights"].get(name, 0.0) for name in systems]
        contribs = _build_contribs(packs, row["method"], row["k"])
        metrics, run, scores = _score_weights(packs, contribs, weights)
        official = _evaluate_official(run, qrels, [pack["qid"] for pack in packs])
        # Guard the fast scorer against ir.metrics on the top-100 truncation.
        if abs(official["nDCG@10"] - metrics["nDCG@10"]) > 1e-9:
            raise RuntimeError(
                f"fast nDCG {metrics['nDCG@10']:.6f} != official {official['nDCG@10']:.6f}"
            )
        if abs(official["Recall@100"] - metrics["Recall@100"]) > 1e-9:
            raise RuntimeError(
                f"fast R@100 {metrics['Recall@100']:.6f} != official {official['Recall@100']:.6f}"
            )
        return official, run, scores

    sel_fit, sel_fit_run, sel_fit_scores = materialize(selected, fit_packs)
    sel_dev, sel_dev_run, sel_dev_scores = materialize(selected, dev_packs)
    rec_fit, rec_fit_run, rec_fit_scores = materialize(recall_selected, fit_packs)
    rec_dev, rec_dev_run, rec_dev_scores = materialize(recall_selected, dev_packs)
    print(f"selected official fit {fmt_metrics(sel_fit)}", flush=True)
    print(f"selected official dev {fmt_metrics(sel_dev)}", flush=True)
    print(f"recall-pool official fit {fmt_metrics(rec_fit)}  dev {fmt_metrics(rec_dev)}", flush=True)

    # Full-train rankings for hard-negative mining and the @train run. Fit-selected
    # weights are applied to dev queries too; dev was not used to choose them.
    all_ids = list(qrels)
    all_packs = _pack_queries(systems, rankings, score_maps, qrels, all_ids)
    sel_all, sel_all_run, sel_all_scores = materialize(selected, all_packs)
    rec_all, rec_all_run, rec_all_scores = materialize(recall_selected, all_packs)
    print(f"selected official all-train {fmt_metrics(sel_all)}", flush=True)

    bge_dev = individuals["dense_bge_base"]["dev"]["nDCG@10"]
    print(
        f"dev delta vs dense_bge_base: {sel_dev['nDCG@10'] - bge_dev:+.4f}",
        flush=True,
    )

    config = {
        "systems": systems,
        "seed": 42,
        "dev_fraction": 0.15,
        "fit_ids": fit_ids,
        "dev_ids": dev_ids,
        "selection_note": selection_note,
        "union_recall_fit": union,
        "qrel_grades": {str(grade): count for grade, count in grades.items()},
        "individuals": individuals,
        "baseline_equal_rrf_k60": {"weights": baseline["weights"], "fit": baseline["fit"]},
        "selected": {
            "method": selected["method"],
            "k": selected["k"],
            "weights": selected["weights"],
            "fit": sel_fit,
            "dev": sel_dev,
            "train": sel_all,
            "fit_pool_recall": selected["fit"]["Recall@pool"],
        },
        "recall_pool": {
            "method": recall_selected["method"],
            "k": recall_selected["k"],
            "weights": recall_selected["weights"],
            "fit": rec_fit,
            "dev": rec_dev,
            "train": rec_all,
            "fit_pool_recall": recall_selected["fit"]["Recall@pool"],
        },
        "api_keys": {
            "OPENAI_API_KEY": key_present("OPENAI_API_KEY"),
            "ANTHROPIC_API_KEY": key_present("ANTHROPIC_API_KEY"),
        },
    }
    write_json(FUSION_CONFIG_PATH, config)

    # Keep the depth-200 lists for the reranker. Official runs stay top 100.
    write_json(
        CACHE_DIR / "max_fusion_train_pool.json",
        {
            "selected": {"run": sel_all_run, "scores": sel_all_scores},
            "recall_pool": {"run": rec_all_run, "scores": rec_all_scores},
        },
    )
    save_run(
        "fused_sel@train",
        {qid: docs[:TOP_K] for qid, docs in sel_all_run.items()},
        {qid: values[:TOP_K] for qid, values in sel_all_scores.items()},
    )
    print("wrote fused_sel@train and ir/cache/max_fusion_config.json", flush=True)

    top = sorted(candidates, key=lambda row: -row["fit"]["nDCG@10"])[:15]
    lines = ["\n## fusion selection (train only, no test)\n", f"\n{selection_note}.\n", "\nTop fit configs:\n\n"]
    lines.append("| tag | method | k | fit nDCG@10 | fit R@100 | fit R@pool |\n| --- | --- | ---: | ---: | ---: | ---: |\n")
    for row in top:
        lines.append(
            f"| {row['tag'][:80]} | {row['method']} | {row['k']} | "
            f"{row['fit']['nDCG@10']:.4f} | {row['fit']['Recall@100']:.4f} | "
            f"{row['fit']['Recall@pool']:.4f} |\n"
        )
    lines.append(
        f"\nSelected `{selected['method']}` k={selected['k']} weights `{selected['weights']}`.\n"
        f"Fit {fmt_metrics(sel_fit)}. Dev {fmt_metrics(sel_dev)}. All-train {fmt_metrics(sel_all)}.\n"
        f"dense_bge_base dev nDCG@10 {bge_dev:.4f}.\n"
        f"Recall pool `{recall_selected['method']}` k={recall_selected['k']} "
        f"weights `{recall_selected['weights']}` fit R@pool {recall_selected['fit']['Recall@pool']:.4f}.\n"
        f"Fit union-of-top-100 recall {union:.4f}.\n"
        f"API keys present: OpenAI {key_present('OPENAI_API_KEY')}, "
        f"Anthropic {key_present('ANTHROPIC_API_KEY')}.\n"
    )
    append_log("".join(lines))


def _apply(row: dict, systems: list[str], rankings: dict, score_maps: dict, query_ids: list[str]) -> tuple[dict, dict]:
    # qrels are not needed to rank. Packs need a dummy grade map for the scorer;
    # build contributions directly instead.
    weights = [row["weights"].get(name, 0.0) for name in systems]
    run = {}
    scores = {}
    method = row["method"]
    k = int(row["k"])
    for qid in query_ids:
        acc: dict[str, float] = {}
        for weight, name in zip(weights, systems):
            if weight == 0.0:
                continue
            docs = rankings[name].get(qid, [])[:TOP_K]
            raw = score_maps[name].get(qid, [])[: len(docs)]
            if method == "rrf":
                pairs = _rrf_contrib(docs, k)
            else:
                pairs = _normalized_contrib(docs, raw, method)
            for doc_id, value in pairs:
                acc[doc_id] = acc.get(doc_id, 0.0) + weight * value
        if len(acc) > POOL_K:
            ranked = heapq.nlargest(POOL_K, acc.items(), key=lambda item: (item[1], item[0]))
            ranked.sort(key=lambda item: (-item[1], item[0]))
        else:
            ranked = sorted(acc.items(), key=lambda item: (-item[1], item[0]))
        run[qid] = [doc_id for doc_id, _value in ranked]
        scores[qid] = [float(value) for _doc_id, value in ranked]
    return run, scores


def test() -> None:
    if not FUSION_CONFIG_PATH.exists():
        raise SystemExit("run `python -m ir.max_fusion tune` first")
    from ir.runs import RUNS_DIR

    if (RUNS_DIR / "fused_sel.json").exists():
        raise SystemExit("fused_sel already exists; refusing a second test evaluation")
    config = read_json(FUSION_CONFIG_PATH)
    systems = config["systems"]
    qids = list(load_ranking("dense_bge_base"))
    rankings = {name: load_ranking(name) for name in systems}
    score_maps = {}
    for name in systems:
        loaded = load_scores(name)
        if loaded is None:
            raise RuntimeError(f"missing test scores for {name}")
        score_maps[name] = loaded
        missing = [qid for qid in qids if qid not in rankings[name]]
        if missing:
            raise RuntimeError(f"{name} is missing {len(missing)} test queries")
    selected = config["selected"]
    run, scores = _apply(selected, systems, rankings, score_maps, qids)
    note = (
        f"Fit-selected {selected['method']} k={selected['k']} weights {selected['weights']}. "
        f"Fit nDCG@10 {selected['fit']['nDCG@10']:.4f}, dev nDCG@10 {selected['dev']['nDCG@10']:.4f}. "
        f"{config['selection_note']}."
    )
    score_test(
        "fused_sel",
        {qid: docs[:TOP_K] for qid, docs in run.items()},
        note,
        {qid: values[:TOP_K] for qid, values in scores.items()},
    )
    # Depth-200 test pool for the reranker. Not a separate scored run.
    write_json(
        CACHE_DIR / "max_fusion_test_pool.json",
        {"selected": {"run": run, "scores": scores}},
    )
    recall = config["recall_pool"]
    if recall["weights"] != selected["weights"] or recall["method"] != selected["method"] or recall["k"] != selected["k"]:
        rec_run, rec_scores = _apply(recall, systems, rankings, score_maps, qids)
    else:
        rec_run, rec_scores = run, scores
    pool = read_json(CACHE_DIR / "max_fusion_test_pool.json")
    pool["recall_pool"] = {"run": rec_run, "scores": rec_scores}
    write_json(CACHE_DIR / "max_fusion_test_pool.json", pool)
    print("wrote test pool cache (unscored depth-200 lists)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("tune", "test"))
    args = parser.parse_args()
    if args.command == "tune":
        tune()
    else:
        test()


if __name__ == "__main__":
    main()
