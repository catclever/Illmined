"""Multi-passage Fictional In-Context Learning (ICL) Blind Test gate.

Per Illmined's ICL Blind Test Iron Law, reading comprehension and KV-cache
encoding fidelity must never be evaluated with real-world encyclopedic facts
(which models can answer via pretrained parametric priors even when context
encoding is damaged). Every case below uses purely fictional proper nouns,
causal chains, and exact numerical values.

Cases are strictly partitioned into:
  - ``dev`` (first 3 cases): used during iterative hyperparameter / schedule
    tuning and ``--fast`` smoke checks.
  - ``holdout`` (last 3 cases): unseen blind test passages used to guard
    against overfitting and verify true ICL generalization.

This module intentionally has zero top-level MLX imports so it can be imported
and tested in CPU-only or sandboxed environments.
"""

from __future__ import annotations

import re
from typing import Any

# Purely fictional test passages across 6 distinct domains (3 ZH, 3 EN):
# first 3 are "dev" (used during Step 2-4 tuning), remaining 3 are "holdout".
# Case 1 preserves the canonical "泽塔星 / 晶体瘟疫 / 光流盾" blind-test story.
FICTIONAL_ICL_CASES: list[dict[str, Any]] = [
    {
        "case_id": "zeta_crystal_plague",
        "split": "dev",
        "domain": "sci_fi_incident",
        "language": "zh",
        "passage": (
            "在2142年，银河系边缘的“泽塔星”爆发了一场极其罕见的“晶体瘟疫”。"
            "这种瘟疫并不会感染碳基生物，而是专门腐蚀高度发达的量子计算机核心。"
            "据星际调查局（FIB）昨日公布的最新解密报告显示，这场瘟疫的源头并非自然产生，"
            "而是一个被称为“暗影之手”的极端黑客组织秘密投放的。\n"
            "为了应对这场史无前例的危机，泽塔星的首席科学家艾琳博士紧急研发了一种名为"
            "“光流盾”的防御协议。该协议的核心机制非常独特：它通过发射高频反向脉冲，"
            "在量子晶体表面形成一层极其致密的等离子隔离带，从而彻底阻断了瘟疫代码在物理层面的写入权限。"
            "经过长达三个月的全星系部署，“光流盾”最终大获成功，成功挽救了泽塔星上超过85%的核心主控服务器。"
        ),
        "questions": [
            {
                "question_id": "zeta_q1",
                "question": "这场“晶体瘟疫”的源头是什么？是由哪个机构公布的解密报告披露的？",
                "required_fact_groups": [
                    ["暗影之手"],
                    ["星际调查局", "FIB"],
                ],
            },
            {
                "question_id": "zeta_q2",
                "question": "艾琳博士研发的防御协议叫什么名字？它的核心物理机制是什么？",
                "required_fact_groups": [
                    ["光流盾"],
                    ["高频反向脉冲", "反向脉冲"],
                    ["等离子隔离带", "等离子"],
                ],
            },
            {
                "question_id": "zeta_q3",
                "question": "该防御协议在全星系部署了多长时间？最终挽救了多少比例的核心主控服务器？",
                "required_fact_groups": [
                    ["三个月", "3个月"],
                    ["85%"],
                ],
            },
        ],
    },
    {
        "case_id": "korsan_amber_tablet",
        "split": "dev",
        "domain": "archaeology",
        "language": "en",
        "passage": (
            "In 1894, archaeologist Dr. Maren Halvorsen unearthed a hollow volcanic-glass "
            "artifact called the Veyra Octahedron inside the sunken basalt vaults of Korsan Vale. "
            "Radiocarbon analysis of the pine-resin seal surrounding its base dated the artifact's "
            "forging to 417 BCE. Unlike bronze reliefs of the region, the octahedron bore 19 "
            "interlocking spiral glyphs known as the Tidal Ledger, which recorded coastal grain "
            "tribute quotas paid in units called Silver Rushes."
        ),
        "questions": [
            {
                "question_id": "korsan_q1",
                "question": "Who unearthed the Veyra Octahedron, in what year, and at what site?",
                "required_fact_groups": [
                    ["Maren Halvorsen", "Halvorsen"],
                    ["1894"],
                    ["Korsan Vale"],
                ],
            },
            {
                "question_id": "korsan_q2",
                "question": (
                    "What is the artifact's forging date, how many spiral glyphs are engraved on it, "
                    "what is the glyph system called, and what tribute unit did it record?"
                ),
                "required_fact_groups": [
                    ["417 BCE", "417 B.C.", "417 BC"],
                    ["19", "nineteen"],
                    ["Tidal Ledger"],
                    ["Silver Rushes", "Silver Rush"],
                ],
            },
        ],
    },
    {
        "case_id": "helion_drive_fault",
        "split": "dev",
        "domain": "spacecraft_propulsion",
        "language": "zh",
        "passage": (
            "2189年，深空货船“赫利昂七号”在穿越“卡戎尘带”时，其磁约束推进器“星炬-IV型”"
            "突然发生推力衰减故障。首席工程师陆沉舟停机拆解后发现，喷管内衬所使用的"
            "“铱锆复合箔”（其中铱占比38%、锆占比62%）在连续满载运行740小时后出现了微裂纹，"
            "导致约束磁场泄漏了14.5%。最终船员通过向夹层注入液态“硼硅凝胶”临时封堵裂纹，"
            "成功将推进效率恢复至91%。"
        ),
        "questions": [
            {
                "question_id": "helion_q1",
                "question": "发生故障的货船名称、推进器型号以及故障发生的区域分别是什么？",
                "required_fact_groups": [
                    ["赫利昂七号", "赫利昂7号"],
                    ["星炬-IV", "星炬IV", "星炬-4"],
                    ["卡戎尘带"],
                ],
            },
            {
                "question_id": "helion_q2",
                "question": "喷管内衬材料的名称与合金占比是什么？连续运行多少小时后出现了微裂纹？",
                "required_fact_groups": [
                    ["铱锆复合箔"],
                    ["38%"],
                    ["62%"],
                    ["740"],
                ],
            },
            {
                "question_id": "helion_q3",
                "question": "船员注入了什么材料临时封堵裂纹？推进效率最终恢复到了多少？",
                "required_fact_groups": [
                    ["硼硅凝胶"],
                    ["91%"],
                ],
            },
        ],
    },
    {
        "case_id": "abyssal_glimmer_squid",
        "split": "holdout",
        "domain": "deep_sea_biology",
        "language": "en",
        "passage": (
            "At a depth of 4,620 meters in the Nereid Trench, deep-sea biologists documented a "
            "translucent cephalopod designated Velumora noctis. Rather than hosting symbiotic "
            "bacteria for bioluminescence, Velumora noctis synthesizes an endogenous enzyme called "
            "lyxiferase-7 inside its dorsal mantle sacs. Whenever ambient hydrostatic pressure "
            "exceeds 420 atmospheres, lyxiferase-7 oxidizes a sulfur-rich pigment named cerulene, "
            "emitting cold violet flashes lasting 1.8 seconds that disorient abyssal crustaceans."
        ),
        "questions": [
            {
                "question_id": "abyssal_q1",
                "question": "What is the scientific name of the cephalopod, and in which trench and at what depth was it found?",
                "required_fact_groups": [
                    ["Velumora noctis"],
                    ["Nereid Trench"],
                    ["4,620", "4620"],
                ],
            },
            {
                "question_id": "abyssal_q2",
                "question": (
                    "Which endogenous enzyme and pigment produce its violet flashes, "
                    "what pressure threshold triggers the reaction, and how long does each flash last?"
                ),
                "required_fact_groups": [
                    ["lyxiferase-7"],
                    ["cerulene"],
                    ["420"],
                    ["1.8"],
                ],
            },
        ],
    },
    {
        "case_id": "vermilion_bridge_treaty",
        "split": "holdout",
        "domain": "medieval_treaty",
        "language": "en",
        "passage": (
            "On October 12, 1348, envoys from the Free Burgh of Oakhaven and the Duchy of Solvane "
            "ratified the Charter of the Vermilion Bridge inside the stone abbey of Bramhold. "
            "Under Clause Four, Solvane ceded river-toll rights along the Duskwater for 25 years "
            "in exchange for an annual payment of 3,400 Amber Florins and guaranteed winter salt "
            "shipments passing through the Cinder Gate."
        ),
        "questions": [
            {
                "question_id": "treaty_q1",
                "question": "Which two polities signed the Charter of the Vermilion Bridge, on what date, and at which abbey?",
                "required_fact_groups": [
                    ["Oakhaven"],
                    ["Solvane"],
                    ["1348"],
                    ["Bramhold"],
                ],
            },
            {
                "question_id": "treaty_q2",
                "question": (
                    "For how many years did Solvane cede river-toll rights along the Duskwater, "
                    "what was the annual monetary payment and currency, and through which gate were winter salt shipments guaranteed?"
                ),
                "required_fact_groups": [
                    ["25", "twenty-five"],
                    ["3,400", "3400"],
                    ["Amber Florins", "Amber Florin"],
                    ["Cinder Gate"],
                ],
            },
        ],
    },
    {
        "case_id": "kestrel_microgrid_battery",
        "split": "holdout",
        "domain": "microgrid_battery",
        "language": "zh",
        "passage": (
            "位于高原小镇“青砾湾”的独立微电网于2028年正式启用了由“玄微能源”研发的"
            "“钠钒固态电池组”。该电池组采用“磷硫玻璃态电解质”，在零下28摄氏度的严寒环境下"
            "仍可保持93.5%的额定放电容量；然而一旦电芯温度超过64摄氏度，内置的“霜阀控制器”"
            "会在120毫秒内自动切断主母线，以防止热失控扩散。"
        ),
        "questions": [
            {
                "question_id": "kestrel_q1",
                "question": "该电池组部署在哪个小镇？由哪家公司研发？采用了什么电解质？",
                "required_fact_groups": [
                    ["青砾湾"],
                    ["玄微能源"],
                    ["磷硫玻璃态电解质", "磷硫玻璃态"],
                ],
            },
            {
                "question_id": "kestrel_q2",
                "question": "在零下28摄氏度时电池组能保持多少比例的额定容量？热失控保护的触发温度和切断时间分别是多少？",
                "required_fact_groups": [
                    ["93.5%"],
                    ["64"],
                    ["120"],
                ],
            },
        ],
    },
]

DEV_ICL_CASE_IDS: tuple[str, ...] = tuple(
    c["case_id"] for c in FICTIONAL_ICL_CASES if c["split"] == "dev"
)
HOLDOUT_ICL_CASE_IDS: tuple[str, ...] = tuple(
    c["case_id"] for c in FICTIONAL_ICL_CASES if c["split"] == "holdout"
)

_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def strip_thinking_block(text: str) -> str:
    """Remove Qwen3-style ``<think>...</think>`` reasoning blocks from model output.

    If an unclosed ``<think>`` block remains (for example when ``max_tokens``
    truncated output mid-reasoning), the trailing unclosed reasoning segment is
    also stripped so raw scratchpad thoughts are never mistaken for a final
    answer.
    """
    if not text:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


def apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Format chat messages with ``enable_thinking=False`` when supported.

    Qwen3 tokenizers emit ``<think>...</think>`` blocks by default unless
    ``enable_thinking=False`` is explicitly passed to ``apply_chat_template``.
    This helper tries ``enable_thinking`` first, falls back to calling
    ``apply_chat_template`` without that kwarg for older/other tokenizers, and
    finally falls back to a clean plain-text transcript if no chat template is
    available.
    """
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception:
                pass
        except Exception:
            pass

    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "user").strip().capitalize()
        content = msg.get("content", "").strip()
        if content:
            lines.append(f"{role}: {content}")
    if add_generation_prompt:
        lines.append("Assistant:")
    return "\n\n".join(lines)


def format_fictional_prompt(
    passage: str,
    question: str,
    tokenizer: Any = None,
    language: str = "auto",
) -> str:
    """Build a deterministic chat prompt for a Fictional ICL Blind Test item."""
    if language == "auto":
        is_zh = bool(_CJK_RE.search(passage) or _CJK_RE.search(question))
    else:
        is_zh = language.lower().startswith("zh")

    if is_zh:
        system_msg = (
            "你是一个严谨的阅读理解助手。请仅根据用户提供的虚构材料直接、简明地回答问题，"
            "务必保留原文中的准确专有名词与精确数字，不要编造材料之外的内容。"
        )
        user_msg = f"请阅读以下完全虚构的材料并回答问题：\n\n{passage}\n\n问题：{question}"
    else:
        system_msg = (
            "You are a precise reading-comprehension assistant. Answer the question concisely "
            "and directly using ONLY the provided fictional passage, preserving exact proper "
            "nouns and numbers from the text without adding outside facts."
        )
        user_msg = (
            f"Read the following purely fictional passage and answer the question:\n\n"
            f"{passage}\n\nQuestion: {question}"
        )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return apply_chat_template_safe(
        tokenizer,
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _normalize_for_match(text: str) -> str:
    """Normalize whitespace and casing for deterministic fact substring checks."""
    return re.sub(r"\s+", " ", text).strip().lower()


def score_fictional_answer(
    answer: str,
    required_fact_groups: list[list[str]],
) -> dict[str, Any]:
    """Deterministically score an answer against required atomic fact groups.

    Each inner list in ``required_fact_groups`` represents one required atomic
    fact with one or more acceptable case-insensitive substring aliases.
    """
    cleaned = strip_thinking_block(answer or "")
    normalized = _normalize_for_match(cleaned)

    matched_groups: list[str] = []
    missing_groups: list[list[str]] = []

    for group in required_fact_groups:
        hit_alias: str | None = None
        for alias in group:
            norm_alias = _normalize_for_match(alias)
            if norm_alias and norm_alias in normalized:
                hit_alias = alias
                break
        if hit_alias is not None:
            matched_groups.append(hit_alias)
        else:
            missing_groups.append(list(group))

    total_facts = len(required_fact_groups)
    matched_facts = len(matched_groups)
    fact_recall = (matched_facts / total_facts) if total_facts > 0 else 1.0
    exact_pass = (matched_facts == total_facts) if total_facts > 0 else True

    return {
        "cleaned_answer": cleaned,
        "matched_facts": matched_facts,
        "total_facts": total_facts,
        "fact_recall": fact_recall,
        "exact_pass": exact_pass,
        "matched_groups": matched_groups,
        "missing_groups": missing_groups,
    }
