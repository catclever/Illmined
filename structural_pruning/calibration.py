"""Calibration corpus loading and uniform-length batch tokenization.

Enforces calibration hygiene (never reading benchmark test sets such as
``wikitext_test.txt`` or ``hellaswag_val.jsonl``) and mixes diverse English
technical/general/code anchor excerpts alongside Chinese calibration corpora so
bilingual PPL, ICL, and reasoning stay balanced after structural pruning.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_EVAL_FILENAMES: frozenset[str] = frozenset(
    {
        "wikitext_test.txt",
        "hellaswag_val.jsonl",
        "question.jsonl",
    }
)

# Diverse original English calibration excerpts (general science, systems,
# algorithms, code, math, economics, analytical prose). Strictly disjoint from
# WikiText-2, HellaSwag, MT-Bench, and Illmined's fictional ICL cases.
BUILTIN_ENGLISH_CALIBRATION_ANCHORS: tuple[str, ...] = (
    (
        "Modern unified memory processors place the central processing unit and "
        "graphics compute clusters on a shared physical DRAM pool. Rather than "
        "copying tensors across a peripheral bus, kernels read weight tiles "
        "directly from high-bandwidth memory through coherent caches. During "
        "prompt prefill, matrix multiplications operate on large sequence blocks "
        "and remain arithmetic-bound; during single-token autoregressive decoding, "
        "each step streams the entire active parameter set once per generated "
        "token, making memory bandwidth the primary latency bottleneck. Reducing "
        "physical matrix dimensions through aligned structured pruning shrinks "
        "both storage footprint and per-token byte traffic."
    ),
    (
        "In numerical linear algebra, ridge regression stabilizes ill-conditioned "
        "normal equations by adding a positive diagonal shift to the Gram matrix. "
        "When rows of the design matrix exhibit strong collinearity, ordinary "
        "least squares amplifies small perturbations along near-null singular "
        "directions. Choosing the damping parameter proportional to the average "
        "diagonal energy of the Gram matrix makes regularization scale-invariant "
        "across layers with wildly different activation magnitudes, ensuring that "
        "Cholesky factorization succeeds reliably in double precision without "
        "distorting dominant signal subspaces."
    ),
    (
        "def binary_search_threshold(values: list[float], target: float) -> int:\n"
        "    \"\"\"Return the smallest index i such that values[i] >= target.\"\"\"\n"
        "    lo, hi = 0, len(values)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if values[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n\n"
        "When verifying monotonic search routines, unit tests should cover empty "
        "inputs, duplicate plateau elements, boundaries below the minimum value, "
        "and targets exceeding the maximum element. Off-by-one defects frequently "
        "hide when testing only strictly increasing arrays."
    ),
    (
        "Oceanic thermohaline circulation redistributes thermal energy from "
        "equatorial latitudes toward polar basins through density-driven deep "
        "currents. As warm surface water flows poleward, evaporation increases "
        "salinity while atmospheric heat loss lowers temperature, raising fluid "
        "density until convection drives the water mass downward. The resulting "
        "deep return flow travels thousands of kilometers along abyssal trenches "
        "over centuries, coupling atmospheric climate variability to slow oceanic "
        "heat reservoirs."
    ),
    (
        "Compiler register allocators commonly model variable lifetimes as an "
        "interference graph in which two nodes share an edge whenever their live "
        "ranges overlap at any program point. Coloring the graph with K physical "
        "registers assigns non-conflicting slots to temporary values; when a node "
        "cannot be colored, the allocator spills it to stack memory and inserts "
        "load-store reload instructions. Heuristic spill costs weigh loop nesting "
        "depth against rematerialization simplicity to avoid thrashing inside "
        "innermost kernels."
    ),
    (
        "Consider a closed economy with two production sectors: intermediate "
        "equipment manufacturing and final consumer services. Productivity gains "
        "in capital goods lower the relative price of machinery, incentivizing "
        "firms in the service sector to substitute automated workflows for manual "
        "bottlenecks. Over multi-year adjustment horizons, aggregate output grows "
        "faster than labor hours, while wage dispersion depends on whether newly "
        "deployed tools complement or replace specialized human skills."
    ),
    (
        "Relational storage engines maintain write-ahead logs so committed "
        "transactions survive sudden power loss without flushing random B-tree "
        "pages on every update. Sequential log appends amortize disk latency, "
        "while periodic checkpoints bound crash-recovery replay time. Under "
        "snapshot isolation, readers inspect a consistent version chain without "
        "blocking concurrent writers, though serialization anomalies such as write "
        "skew must still be detected when invariants span multiple rows."
    ),
    (
        "Let A be a real symmetric positive definite matrix of dimension n by n. "
        "Every eigenvalue of A is strictly positive, and A admits a unique lower "
        "triangular Cholesky factor L with positive diagonal entries such that "
        "A = L L^T. Solving the linear system A x = b reduces to forward "
        "substitution on L y = b followed by backward substitution on L^T x = y, "
        "requiring roughly n^3 / 3 floating-point operations—half the arithmetic "
        "work of general LU decomposition with partial pivoting."
    ),
    (
        "In cellular respiration, the mitochondrial electron transport chain "
        "couples redox reactions across four membrane-bound protein complexes to "
        "the translocation of protons into the intermembrane space. The resulting "
        "electrochemical gradient drives rotary catalysis in ATP synthase, "
        "converting chemiosmotic potential into chemical bond energy. Uncoupling "
        "proteins dissipate this proton motive force directly as heat, enabling "
        "non-shivering thermogenesis in mammalian brown adipose tissue."
    ),
    (
        "class RingBuffer:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        if capacity <= 0:\n"
        "            raise ValueError('capacity must be positive')\n"
        "        self._buf = [None] * capacity\n"
        "        self._head = 0\n"
        "        self._size = 0\n\n"
        "    def push(self, item) -> None:\n"
        "        idx = (self._head + self._size) % len(self._buf)\n"
        "        self._buf[idx] = item\n"
        "        if self._size < len(self._buf):\n"
        "            self._size += 1\n"
        "        else:\n"
        "            self._head = (self._head + 1) % len(self._buf)\n"
    ),
    (
        "Acoustic resonance in stringed instruments arises from coupled vibration "
        "between the tensioned string, the wooden bridge, and the air cavity "
        "enclosed by the soundboard. While string length, linear mass density, "
        "and tension fix the fundamental pitch and harmonic overtone series, "
        "plate stiffness and bracing geometry determine which spectral bands "
        "radiate efficiently into the room, giving each instrument its distinct "
        "timbral envelope and sustain profile."
    ),
    (
        "Distributed consensus protocols such as Raft separate leader election "
        "from log replication to simplify safety reasoning under network "
        "partitions. Each term has at most one elected leader chosen by a strict "
        "majority quorum, and followers reject append requests from stale terms "
        "or divergent log prefixes. Once a log entry is replicated on a majority "
        "of servers in the current term, it becomes committed and is guaranteed "
        "to appear in the state machine of every future leader."
    ),
    (
        "Error-correcting codes trade transmission bandwidth for resilience "
        "against channel noise by mapping k message symbols into n codeword "
        "symbols with large minimum Hamming distance. Low-density parity-check "
        "codes approach the Shannon capacity limit using sparse bipartite factor "
        "graphs decoded through iterative belief propagation. Hardware decoders "
        "unroll message-passing iterations across pipelined check-node and "
        "variable-node arrays to meet multi-gigabit throughput budgets."
    ),
    (
        "Urban transit planners evaluate network resilience by measuring how "
        "average commute times respond when a central transfer hub experiences "
        "temporary service disruption. Radial topologies maximize peak-hour "
        "throughput toward a single commercial core but suffer sharp congestion "
        "cascades under hub outages. Adding orbital ring lines creates alternate "
        "shortest paths, lowering betweenness centrality on downtown stations and "
        "balancing passenger loads across rolling stock."
    ),
    (
        "In Bayesian inference, conjugacy simplifies posterior updates because "
        "combining a prior distribution with a matching likelihood yields a "
        "posterior belonging to the same parametric family. For example, a Beta "
        "prior paired with binomial observations updates its shape parameters by "
        "simply adding observed successes and failures. When hierarchical models "
        "break conjugacy, Hamiltonian Monte Carlo exploits log-density gradients "
        "to explore high-dimensional posterior geometry efficiently."
    ),
    (
        "Photovoltaic cells convert incident photons into electrical current "
        "whenever photon energy exceeds the semiconductor bandgap. Photons below "
        "the bandgap pass through unabsorbed, whereas excess energy above the "
        "bandgap rapidly thermalizes into lattice vibrations, imposing the "
        "single-junction Shockley-Queisser efficiency ceiling. Multi-junction "
        "tandem architectures stack complementary absorber layers to harvest "
        "different segments of the solar spectrum with lower thermalization loss."
    ),
    (
        "Question: Why does adding an index to a relational database table speed "
        "up read queries while slightly slowing down write operations?\n"
        "Answer: A B-tree index stores sorted copies of the indexed columns "
        "paired with row pointers, allowing point lookups and range scans to "
        "complete in logarithmic time instead of scanning every page on disk. "
        "However, every INSERT, UPDATE, or DELETE on an indexed column must also "
        "maintain the auxiliary tree structure, which adds extra page splits, "
        "lock contention, and write-ahead log entries."
    ),
    (
        "Question: A train departs Station A at 08:15 traveling east at 90 km/h, "
        "and a second train departs Station B (330 km east of A) at 08:45 "
        "traveling west at 110 km/h. At what time do they meet?\n"
        "Answer: By 08:45, the first train has traveled 0.5 hours * 90 km/h = 45 km, "
        "leaving 330 - 45 = 285 km between the two trains. Their combined closing "
        "speed is 90 + 110 = 200 km/h. Dividing 285 km by 200 km/h yields 1.425 "
        "hours, which equals 1 hour, 25 minutes, and 30 seconds. Adding this to "
        "08:45 gives a meeting time of 10:10:30."
    ),
    (
        "To inspect disk usage of subdirectories on a Unix workstation without "
        "crossing filesystem mount boundaries, run `du -xh --max-depth=1 /var` "
        "and pipe the output through `sort -hr | head -n 15`. The `-x` flag "
        "restricts traversal to the same mount point, `-h` formats sizes in "
        "human-readable units, and `sort -hr` orders human-readable prefixes "
        "(G, M, K) from largest to smallest so runaway log directories stand out "
        "immediately."
    ),
    (
        "User: Please summarize the practical difference between TCP and UDP for "
        "real-time telemetry streaming.\n"
        "Assistant: TCP guarantees ordered, lossless byte delivery through "
        "acknowledgments and retransmissions, but head-of-line blocking can delay "
        "fresh sensor frames whenever an earlier packet drops. UDP delivers "
        "independent datagrams with minimal overhead and no retransmission stalls, "
        "making it preferable when receiving the newest reading immediately matters "
        "more than recovering stale packets from half a second ago."
    ),
    (
        "def topological_sort(graph: dict[str, list[str]]) -> list[str]:\n"
        "    indegree = {node: 0 for node in graph}\n"
        "    for deps in graph.values():\n"
        "        for nxt in deps:\n"
        "            indegree[nxt] = indegree.get(nxt, 0) + 1\n"
        "    queue = [n for n, deg in indegree.items() if deg == 0]\n"
        "    order = []\n"
        "    while queue:\n"
        "        cur = queue.pop(0)\n"
        "        order.append(cur)\n"
        "        for nxt in graph.get(cur, []):\n"
        "            indegree[nxt] -= 1\n"
        "            if indegree[nxt] == 0:\n"
        "                queue.append(nxt)\n"
        "    if len(order) != len(indegree):\n"
        "        raise ValueError('Cycle detected in dependency graph')\n"
        "    return order\n"
    ),
    (
        "SELECT department_id,\n"
        "       COUNT(*) AS headcount,\n"
        "       ROUND(AVG(annual_salary), 2) AS avg_salary\n"
        "FROM employee_records\n"
        "WHERE employment_status = 'active'\n"
        "GROUP BY department_id\n"
        "HAVING COUNT(*) >= 5\n"
        "ORDER BY avg_salary DESC;\n\n"
        "Notice that WHERE filters individual rows before aggregation, whereas "
        "HAVING filters grouped summaries after COUNT and AVG are computed."
    ),
    (
        "Reasoning step by step about floating-point summation: when adding a "
        "sequence of very small numbers to a large running total in IEEE-754 "
        "single precision, low-order mantissa bits are rounded away on every "
        "addition. Kahan compensated summation tracks a secondary running error "
        "variable that captures lost low-order bits and feeds them back into the "
        "next iteration, reducing worst-case cumulative error from O(N * eps) to "
        "nearly O(eps) independent of sequence length."
    ),
    (
        "User: How should I structure a concise technical design document before "
        "implementing a new background worker?\n"
        "Assistant: Start with a one-paragraph problem statement and explicit "
        "non-goals so reviewers share scope boundaries. Follow with the data flow "
        "and failure modes (retries, idempotency keys, dead-letter queues), list "
        "concrete resource budgets for memory and latency, and conclude with a "
        "staged rollout and rollback plan backed by observable metrics."
    ),
    (
        "In structural geology, metamorphic rocks record pressure-temperature "
        "trajectories experienced during crustal thickening and subsequent "
        "exhumation. Index minerals such as chlorite, biotite, garnet, staurolite, "
        "and sillimanite crystallize within distinct stability fields. By mapping "
        "isograd boundaries across a mountain belt and analyzing mineral zoning "
        "inside garnet porphyroblasts, geologists reconstruct ancient tectonic "
        "burial rates and geothermal gradients."
    ),
    (
        "Question: What causes memory fragmentation in long-running C++ services, "
        "and how do arena allocators mitigate it?\n"
        "Answer: Repeatedly allocating and freeing variable-sized objects leaves "
        "scattered uncoalesced gaps on the heap, causing resident set size to "
        "climb even when live object bytes remain steady. Arena allocators reserve "
        "contiguous slabs for objects sharing a common lifetime (such as a single "
        "HTTP request) and reclaim the entire slab in O(1) time once the request "
        "finishes, eliminating per-object free-list overhead."
    ),
    (
        "When designing reproducible scientific benchmarks, always separate "
        "calibration sets from held-out evaluation splits, fix random seeds across "
        "data loaders, and log exact hardware and software versions alongside raw "
        "metrics. Reporting both central tendency and tail behavior—such as "
        "per-case pass rates, repetition anomalies, and peak resident memory—prevents "
        "aggregate averages from masking catastrophic regressions on edge cases."
    ),
    (
        "User: Explain in simple terms why spinning ice skaters rotate faster "
        "when they pull their arms close to their torso.\n"
        "Assistant: Assuming negligible friction from the ice blade, angular "
        "momentum L = I * omega remains constant. Pulling the arms inward brings "
        "mass closer to the axis of rotation, sharply decreasing the moment of "
        "inertia I. Because their product cannot change, the angular velocity "
        "omega must increase proportionally, making the skater spin noticeably "
        "faster until they extend their arms again."
    ),
)

# Built-in bilingual fallback excerpts used ONLY when the on-disk calibration
# corpus is unavailable (e.g., sandboxed unit tests or stripped environments).
BUILTIN_FALLBACK_CALIBRATION_TEXTS: tuple[str, ...] = BUILTIN_ENGLISH_CALIBRATION_ANCHORS + (
    (
        "在现代计算体系结构中，内存墙问题长期制约着大规模矩阵运算的实际吞吐。"
        "当算子从计算密集型转为访存密集型时，单纯提高浮点算力并不能成比例缩短"
        "推理延迟，必须结合数据局部性优化、通道对齐压缩以及低比特量化来降低"
        "每步解码所需读取的权重字节数。合理的分层压缩策略应当兼顾浅层特征提取"
        "与深层语义抽象之间的平衡。"
    ),
    (
        "植物光合作用的光反应阶段发生在叶绿体类囊体膜上，光系统捕获可见光能量"
        "并裂解水分子释放氧气，同时驱动电子传递链合成还原型辅酶与三磷酸腺苷。"
        "随后的暗反应在叶绿体基质中进行，卡尔文循环利用光反应提供的化学能将"
        "二氧化碳固定并逐步还原为三碳糖，为植物生长提供有机碳骨架与能量储备。"
    ),
    (
        "设计高可用微服务系统时，限流、熔断与降级是防止级联雪崩的三道核心防线。"
        "令牌桶算法允许在平均速率受控的前提下吸收短时突发流量；熔断器在下游接口"
        "错误率超过阈值时快速失败，避免线程池被慢调用耗尽；而优雅降级则在核心链路"
        "承压时暂时关闭非关键推荐或统计模块，优先保障交易主流程稳定运行。"
    ),
    (
        "中国古代水利工程注重因势利导与生态平衡。以都江堰为例，鱼嘴分水堤根据"
        "枯水期与洪水期的河道弯道环流规律自动调节内外江水量分配，飞沙堰在汛期"
        "利用离心力排沙泄洪，宝瓶口则精准控制进入成都平原的灌溉流量。整个工程"
        "无坝引水，两千余年来持续发挥防洪与灌溉效能。"
    ),
    (
        "在统计学习中，偏差与方差的权衡决定了模型的泛化能力。复杂度过低的假设空间"
        "难以拟合数据中的真实非线性结构，导致训练误差与测试误差同时偏高；而参数量"
        "过度冗余的模型在有限样本上容易记忆噪声，表现为训练损失极低但分布外性能"
        "剧烈退化。引入适度正则化与交叉验证有助于选择稳健的模型容量。"
    ),
    (
        "操作系统内核通过虚拟内存机制为每个进程提供独立且连续的地址空间抽象。"
        "硬件内存管理单元借助多级页表和快表缓存将虚拟地址翻译为物理页框号，"
        "并在发生缺页异常时按需从磁盘调入页面或触发写时复制。这一设计既隔离了"
        "进程间的非法内存访问，又显著提升了物理内存的整体利用率。"
    ),
    (
        "材料科学中，金属合金的强度往往取决于晶界密度、固溶强化以及析出相对位错"
        "运动的阻碍作用。细化晶粒能够增加晶界总面积，使位错滑移在跨越取向不同的"
        "相邻晶粒时遇到更高能垒，从而在提升屈服强度的同时保留良好的断裂韧性，"
        "这一规律在经典霍尔-佩奇关系中得到了定量刻画。"
    ),
    (
        "声学信号处理常借助短时傅里叶变换分析非平稳语音的时频演化特征。通过选择"
        "合适的窗函数长度与帧移步长，工程师可以在时间分辨率与频率分辨率之间取得"
        "折中：较窄的窗函数能敏锐捕捉爆破音等瞬态变化，而较宽的窗函数则更有利于"
        "区分元音共振峰与基频谐波结构。"
    ),
)

# Bug fix (Milestone 1 Step 2 Round 3 empirical Qwen3-1.7B verification):
# 1. Problem fixed: Calibration corpora with zero Qwen3 ChatML sequences failed
#    to activate the FFN neurons that recognize the empty `<think>\n\n</think>\n\n`
#    boundary and suppress internal thinking-monologue, causing Open-Gen to leak
#    monologue ("Okay, I need...") and degenerate into repetition loops.
# 2. Method: Added 18 original bilingual (EN + ZH) instruction Q&A pairs formatted
#    with the exact inference-time prompt prefix (`add_generation_prompt=True`,
#    `enable_thinking=False`) followed immediately by a direct assistant answer
#    and EOS/im_end token, mixed at ~25% into calibration when a tokenizer is given.
# 3. Caveat: Keep all pairs strictly disjoint from `fictional_icl.py`,
#    `question.jsonl`, `wikitext_test.txt`, and `hellaswag_val.jsonl`.
BUILTIN_CHATML_QA_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "Write a concise two-paragraph release note announcing a patch that cuts cold-start latency by 40% in a desktop Markdown editor.",
        "Version 2.4.1 focuses on startup responsiveness and lower idle memory usage. By deferring syntax-highlighter initialization until the first code block enters the viewport and caching parsed workspace indices on disk, cold-start launch time drops by roughly 40% across large vaults.\n\nNo configuration changes are required to benefit from these improvements. Users with custom theme plugins should verify that stylesheets load cleanly after upgrading; if any rendering glitch appears, clear the local cache from Preferences > Storage.",
    ),
    (
        "Read the following short report and answer the question directly.\n\nReport: The Northern Basin Observatory upgraded its primary radio receiver on March 14, 2024. The upgrade lowered receiver thermal noise from 28 K to 19 K, extending reliable detection of faint pulsar bursts by 32%.\n\nQuestion: What was the receiver thermal noise after the upgrade, and when was it completed?",
        "The upgrade was completed on March 14, 2024, reducing the receiver thermal noise to 19 K (down from 28 K).",
    ),
    (
        "Summarize in three bullet points why exponential backoff with jitter is preferred over fixed-interval retries in distributed APIs.",
        "- Prevents thundering-herd spikes: Adding random jitter desynchronizes retries across thousands of clients so a recovering backend is not hit simultaneously.\n- Gives overloaded services breathing room: Exponentially widening wait intervals reduces sustained request pressure while queues drain.\n- Preserves client efficiency: Capping retry counts and delays avoids tying up worker threads indefinitely during prolonged outages.",
    ),
    (
        "Explain what the Python expression `dict.setdefault(key, []).append(val)` does and name one cleaner alternative from the standard library.",
        "The expression looks up `key` in the dictionary; if `key` is absent, it inserts a new empty list `[]` and returns it, then appends `val` to that list. Because it allocates a temporary empty list on every call even when `key` already exists, `collections.defaultdict(list)` is usually cleaner and slightly faster in tight loops.",
    ),
    (
        "A warehouse packs 18 boxes per pallet. If an order requires 260 boxes, how many full pallets are needed and how many extra boxes remain?",
        "Dividing 260 by 18 gives 14 full pallets (14 * 18 = 252 boxes) with 8 extra boxes remaining. To ship the entire order, 15 pallets in total are required if partial pallets are allowed.",
    ),
    (
        "Draft a brief, polite email declining a vendor meeting this Thursday while offering two alternative time slots next Tuesday.",
        "Subject: Rescheduling Thursday's Demo\n\nHi Alex,\n\nThank you for reaching out. Unfortunately, I have a conflicting project review this Thursday and will not be able to join.\n\nWould either Tuesday at 10:00 AM or Tuesday at 2:30 PM work for your team? Please let me know which slot is most convenient, and I will send an updated calendar invite.\n\nBest regards,\nJordan",
    ),
    (
        "Explain the difference between `git merge --ff-only` and `git rebase` when integrating a local feature branch onto `main`.",
        "`git merge --ff-only` succeeds only when the target branch has no new commits since branching, simply advancing the branch pointer without creating a merge commit or rewriting history. `git rebase` replays each feature commit on top of the latest `main`, producing a linear history even after divergence, at the cost of generating new commit hashes that require care if the branch was already shared.",
    ),
    (
        "Read the excerpt and identify the single bottleneck preventing higher throughput.\n\nExcerpt: Profiling the image ingestion pipeline showed CPU utilization at 35%, GPU decode kernels at 42%, and network ingress at 20%. However, the metadata SQLite database locked for 140 ms per batch because every worker opened a separate unbatched write transaction.\n\nWhat is the bottleneck?",
        "The bottleneck is write-lock contention on the metadata SQLite database caused by each worker opening separate unbatched write transactions.",
    ),
    (
        "Give a clear, structured checklist for diagnosing why a local HTTPS reverse proxy returns HTTP 502 Bad Gateway.",
        "1. Verify the upstream service process is running and listening on the expected host and port.\n2. Check proxy upstream timeout settings in case slow requests exceed the read deadline.\n3. Inspect proxy error logs for connection-refused, TLS handshake, or DNS resolution failures.\n4. Confirm firewall or loopback binding rules allow traffic between the proxy and the backend socket.",
    ),
    (
        "请用简洁的两段话为团队写一份周报摘要，重点说明本周完成了日志压缩改造并将存储占用降低了 35%。",
        "本周核心进展为完成线上服务日志归档链路的压缩改造。我们将历史热日志由明文 JSON 切换为分块 Zstd 压缩格式，并优化了批处理刷新间隔，在保持检索延迟基本不变的前提下，将集群日志存储占用整体降低了 35%。\n\n下周计划推进冷数据生命周期自动清理策略的灰度验证，并补充压缩率与写入延迟的告警看板，确保高峰期写入吞吐稳定可控。",
    ),
    (
        "阅读下面这段短文并直接回答问题。\n\n短文：2023 年秋季，青岚港务局对三号泊位进行了岸电改造，共安装 4 台高压变频电源模块。改造完成后，靠港货轮辅助柴油机停机率提升至 88%，单月减少碳排放约 420 吨。\n\n问题：三号泊位安装了多少台电源模块？单月减少碳排放约多少吨？",
        "三号泊位共安装了 4 台高压变频电源模块，改造后单月可减少碳排放约 420 吨。",
    ),
    (
        "请用三条要点解释为什么在关系型数据库分页查询中，深分页（如 OFFSET 100000）通常较慢，以及如何优化。",
        "- 扫描代价高：传统 `OFFSET` 分页需要先定位并丢弃前十万条记录，导致大量无效的索引或回表扫描。\n- 改用游标分页（Keyset Pagination）：利用上一页最后一条记录的主键或时间戳作为 `WHERE id > last_id` 条件，直接命中 B+ 树索引。\n- 延迟关联优化：若必须支持跳页，可先在覆盖索引中分页获取主键列表，再回表关联完整字段以减少磁盘随机读。",
    ),
    (
        "解释一下 Python 中 `with open(path, 'r', encoding='utf-8') as f:` 相比手动调用 `open()` 和 `close()` 的优势。",
        "`with` 语句借助上下文管理器协议，无论代码块正常结束还是中途抛出异常，都会自动触发文件对象的 `__exit__` 方法关闭句柄，避免因漏写 `close()` 或异常提前退出导致的文件描述符泄漏与缓冲未刷新问题。",
    ),
    (
        "某工厂两条产线同时开工，甲线每小时生产 45 件，乙线每小时生产 55 件。若要完成 650 件订单，两条产线同时工作需要多少小时？",
        "两条产线的合并产能为每小时 45 + 55 = 100 件。完成 650 件订单需要 650 / 100 = 6.5 小时（即 6 小时 30 分钟）。",
    ),
    (
        "请把下面这段口语化反馈整理成一条清晰、可执行的缺陷单描述：\n“导出报表的时候如果选的时间范围超过三个月，页面就会一直转圈，等一分钟直接报错白屏，重新刷新才好。”",
        "【缺陷标题】报表导出选择超过 3 个月时间范围时超时并触发页面白屏\n【复现步骤】1. 进入报表导出页；2. 选择跨度大于 90 天的时间区间；3. 点击导出。\n【实际结果】页面持续加载约 60 秒后请求超时并白屏，需手动刷新恢复。\n【期望结果】支持大跨度区间异步导出或提前给出明确范围提示，超时时展示友好错误提示而不崩溃。",
    ),
    (
        "简要比较 HTTP 缓存头中 `ETag` 与 `Last-Modified` 的主要区别。",
        "`Last-Modified` 基于资源最后修改时间戳（通常精确到秒），若文件在一秒内多次更新或内容未变仅时间戳刷新，容易出现误判；`ETag` 则是服务端基于内容生成的唯一校验摘要（如哈希值），粒度更精准，能够准确识别任意字节级变更，因此现代浏览器与 CDN 通常优先校验 `ETag`。",
    ),
    (
        "阅读以下排查记录并指出根因。\n\n记录：夜间定时任务内存占用持续爬升直至 OOM。检查发现数据库连接池稳定在 10 个，单条任务数据仅 2 KB，但全局字典 `processed_cache` 只不断写入已完成任务 ID 与完整负载，从未设置上限或淘汰策略。\n\n根因是什么？",
        "根因是全局字典 `processed_cache` 无界增长且缺少容量上限或淘汰机制（如 LRU/TTL），导致历史任务负载长期驻留内存直至触发 OOM。",
    ),
    (
        "请给出四条在 Linux 终端快速定位某端口被哪个进程占用的常用排查步骤。",
        "1. 使用 `ss -ltnp` 或 `lsof -i :<端口号>` 查询监听该端口的进程名与 PID。\n2. 通过 `ps -fp <PID>` 查看该进程的完整启动命令、运行用户与父进程。\n3. 若需确认服务归属，执行 `systemctl status <PID>` 检查其对应的守护单元。\n4. 确认可安全重启或停止后，优先使用服务管理命令平滑停止，避免直接强杀造成状态损坏。",
    ),
)


def format_chatml_calibration_samples(
    tokenizer: Any,
    pairs: Sequence[tuple[str, str]] = BUILTIN_CHATML_QA_PAIRS,
) -> list[str]:
    """Format ``(user, assistant)`` pairs with exact inference-time ChatML prefix.

    Constructs the exact generation prefix via ``apply_chat_template`` with
    ``add_generation_prompt=True`` and ``enable_thinking=False`` so Qwen3's
    empty ``<think>\\n\\n</think>\\n\\n`` boundary appears before every assistant
    answer, then appends the answer and EOS/``<|im_end|>`` token.
    """
    eos_token = getattr(tokenizer, "eos_token", None)
    if not isinstance(eos_token, str) or not eos_token:
        eos_token = "<|im_end|>"

    has_apply = hasattr(tokenizer, "apply_chat_template") and callable(
        tokenizer.apply_chat_template
    )

    formatted: list[str] = []
    for user_prompt, assistant_answer in pairs:
        messages = [{"role": "user", "content": user_prompt}]
        prefix: str | None = None
        if has_apply:
            try:
                prefix = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    prefix = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    prefix = None
            except Exception:
                prefix = None

        if not isinstance(prefix, str) or not prefix:
            prefix = (
                f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )

        answer = assistant_answer.strip()
        if answer.endswith(eos_token):
            formatted.append(f"{prefix}{answer}")
        else:
            formatted.append(f"{prefix}{answer}{eos_token}")

    return formatted


def _check_not_benchmark_file(path: Path) -> None:
    if path.name.lower() in _FORBIDDEN_EVAL_FILENAMES:
        raise ValueError(
            f"Calibration hygiene violation: '{path}' is an evaluation benchmark file "
            "and MUST NOT be used for pruning calibration."
        )


def _resolve_calib_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute():
        repo_candidate = _REPO_ROOT / candidate
        if repo_candidate.exists():
            return repo_candidate
    return candidate


def _extract_record_text(raw_line: str) -> str | None:
    line = raw_line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return line
    if isinstance(obj, str):
        return obj.strip() or None
    if isinstance(obj, dict):
        for key in ("text", "content", "prompt", "document"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def load_calibration_texts(
    path: str = "data/calibration_corpus_3k_omni.jsonl",
    num_samples: int = 128,
    seed: int = 42,
    include_english_anchors: bool = True,
    tokenizer: Any | None = None,
    chat_mix_ratio: float = 0.25,
) -> list[str]:
    """Load deterministically shuffled calibration texts with bilingual + ChatML mix.

    When ``tokenizer`` is provided and ``chat_mix_ratio > 0``, mixes ~25%
    ChatML-formatted Q&A samples (preserving Qwen3's exact inference-time
    ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`` boundary), ~25%
    English prose anchors, and ~50% primary corpus texts. When ``tokenizer`` is
    omitted, preserves the ~35% English anchor + ~65% primary corpus mix.

    Gracefully falls back to built-in bilingual excerpts when ``path`` does not
    exist or cannot be read (e.g. in sandboxed unit tests).

    Args:
        path: Path to a JSONL calibration corpus (default:
            ``data/calibration_corpus_3k_omni.jsonl``).
        num_samples: Number of calibration text samples to return.
        seed: Random seed for deterministic sampling and shuffling.
        include_english_anchors: If True, mixes diverse English technical/code/
            general excerpts alongside the primary corpus.
        tokenizer: Optional tokenizer used to format ChatML calibration samples.
        chat_mix_ratio: Fraction of samples allocated to ChatML Q&A pairs when
            ``tokenizer`` is provided (default: ``0.25``; set ``0.0`` to disable).

    Returns:
        List of ``num_samples`` non-empty calibration text strings.
    """
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if not (0.0 <= chat_mix_ratio <= 1.0):
        raise ValueError(
            f"chat_mix_ratio must be in [0.0, 1.0], got {chat_mix_ratio}"
        )

    resolved = _resolve_calib_path(path)
    _check_not_benchmark_file(resolved)

    rng = random.Random(seed)
    corpus_texts: list[str] = []

    if resolved.is_file():
        try:
            with resolved.open("r", encoding="utf-8") as f:
                for line in f:
                    text = _extract_record_text(line)
                    if text:
                        corpus_texts.append(text)
        except OSError:
            corpus_texts = []

    use_chat = tokenizer is not None and chat_mix_ratio > 0.0
    n_chat = 0
    if use_chat:
        n_chat = min(num_samples, max(1, int(round(num_samples * chat_mix_ratio))))

    chat_samples: list[str] = []
    if n_chat > 0:
        formatted_chat = format_chatml_calibration_samples(tokenizer)
        rng.shuffle(formatted_chat)
        while len(chat_samples) < n_chat:
            chat_samples.extend(formatted_chat)
        chat_samples = chat_samples[:n_chat]

    remaining = num_samples - n_chat
    if remaining == 0:
        rng.shuffle(chat_samples)
        return chat_samples

    if not corpus_texts:
        # Fallback pool: already bilingual.
        pool = list(BUILTIN_FALLBACK_CALIBRATION_TEXTS)
        if not include_english_anchors:
            non_en = [
                t
                for t in BUILTIN_FALLBACK_CALIBRATION_TEXTS
                if t not in BUILTIN_ENGLISH_CALIBRATION_ANCHORS
            ]
            pool = non_en or pool
        rng.shuffle(pool)
        out: list[str] = []
        while len(out) < remaining:
            out.extend(pool)
        combined = out[:remaining] + chat_samples
        if chat_samples:
            rng.shuffle(combined)
        return combined

    rng.shuffle(corpus_texts)

    if use_chat:
        # Balanced ~25% ChatML + ~25% English prose + ~50% Chinese corpus
        if include_english_anchors and remaining >= 2:
            n_anchors = min(remaining, max(1, int(round(num_samples * 0.25))))
        else:
            n_anchors = 0
    else:
        if include_english_anchors and num_samples >= 3:
            # Bug fix (Milestone 1 Step 2 empirical Qwen3-1.7B smoke test):
            # 1. Problem fixed: 20% English anchors on Chinese-only omni corpus
            #    skewed activation statistics toward Chinese, contributing to
            #    English WikiText PPL jump and Open-Gen </think> loops.
            # 2. Method: Raised English anchor mix ratio to ~35% and expanded
            #    anchors with reasoning, code/CLI, and Q&A dialogue excerpts.
            # 3. Caveat: Never include benchmark test text in anchors.
            n_anchors = max(1, int(round(num_samples * 0.35)))
        elif include_english_anchors and num_samples >= 2:
            n_anchors = 1
        else:
            n_anchors = 0

    n_corpus = remaining - n_anchors
    selected: list[str] = []

    while len(selected) < n_corpus:
        selected.extend(corpus_texts)
    selected = selected[:n_corpus]

    if n_anchors > 0:
        anchors = list(BUILTIN_ENGLISH_CALIBRATION_ANCHORS)
        rng.shuffle(anchors)
        chosen_anchors: list[str] = []
        while len(chosen_anchors) < n_anchors:
            chosen_anchors.extend(anchors)
        selected.extend(chosen_anchors[:n_anchors])

    if chat_samples:
        selected.extend(chat_samples)

    if n_anchors > 0 or chat_samples:
        rng.shuffle(selected)

    return selected


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def tokenize_calibration_batches(
    tokenizer: Any,
    texts: Sequence[str],
    seq_len: int = 256,
    max_samples: int = 64,
) -> list[list[int]]:
    """Tokenize and pack/slice calibration texts into uniform-length sequences.

    Prioritizes document diversity (one chunk per long document first) while
    packing shorter documents with a natural newline separator so there is zero
    padding and zero repeated-EOS collapse.

    Args:
        tokenizer: Tokenizer exposing ``encode(text, ...) -> list[int]``.
        texts: Sequence of calibration text strings.
        seq_len: Exact token length for every returned sequence.
        max_samples: Maximum number of sequences to return.

    Returns:
        List of token-ID lists, each of exact length ``seq_len``.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")
    if not texts:
        return []

    sep_ids = _encode_no_special(tokenizer, "\n\n")
    if not sep_ids:
        sep_ids = _encode_no_special(tokenizer, " ")

    tokenized_docs: list[list[int]] = []
    for text in texts:
        if not text or not text.strip():
            continue
        ids = _encode_no_special(tokenizer, text)
        if ids:
            tokenized_docs.append(ids)

    if not tokenized_docs:
        return []

    sequences: list[list[int]] = []
    leftover_tails: list[list[int]] = []
    pack_buf: list[int] = []

    # Pass 1: maximize document diversity (one head chunk per long document,
    # pack short documents together).
    for ids in tokenized_docs:
        if len(sequences) >= max_samples:
            break
        if len(ids) >= seq_len:
            sequences.append(ids[:seq_len])
            if len(ids) > seq_len:
                leftover_tails.append(ids[seq_len:])
        else:
            if pack_buf and sep_ids:
                pack_buf.extend(sep_ids)
            pack_buf.extend(ids)
            while len(pack_buf) >= seq_len and len(sequences) < max_samples:
                sequences.append(pack_buf[:seq_len])
                pack_buf = pack_buf[seq_len:]

    # Pass 2: if still under max_samples, pack leftover tails from long docs.
    if len(sequences) < max_samples and leftover_tails:
        for tail in leftover_tails:
            if len(sequences) >= max_samples:
                break
            if pack_buf and sep_ids:
                pack_buf.extend(sep_ids)
            pack_buf.extend(tail)
            while len(pack_buf) >= seq_len and len(sequences) < max_samples:
                sequences.append(pack_buf[:seq_len])
                pack_buf = pack_buf[seq_len:]

    # Pass 3: if total corpus was shorter than seq_len (e.g. tiny unit test),
    # tile the accumulated stream cleanly to produce at least one valid window.
    if not sequences and pack_buf:
        tiled: list[int] = []
        while len(tiled) < seq_len:
            if tiled and sep_ids:
                tiled.extend(sep_ids)
            tiled.extend(pack_buf)
        sequences.append(tiled[:seq_len])

    return sequences[:max_samples]
