"""じっくり自動探索: 状態を評価し、候補の手を実際に試して、有意に良くなった手だけを採る精密化。

標準手順(決まった順に段階を進める)とは別のモード。設計は docs/ROADMAP.md の Phase 8。

    from kaisetsu.refine.search import auto_search
    res = auto_search(project, progress=print)
    print(res.summary())

候補を別々のプロセスで同時に試すなら `auto_search(project, jobs=default_jobs())`(スクリプトでは
`if __name__ == "__main__":` の中から呼ぶ)。
"""

from kaisetsu.refine.search.assess import Assessment, Issue, assess
from kaisetsu.refine.search.criteria import Verdict, judge
from kaisetsu.refine.search.engine import (
    SearchCancelled,
    SearchConditions,
    SearchResult,
    SearchStep,
    auto_search,
)
from kaisetsu.refine.search.moves import Move, apply_move, propose
from kaisetsu.refine.search.parallel import default_jobs
from kaisetsu.refine.search.reliability import CheckCancelled, StabilityResult, stability_check

__all__ = [
    "Assessment",
    "CheckCancelled",
    "Issue",
    "Move",
    "SearchCancelled",
    "SearchConditions",
    "SearchResult",
    "SearchStep",
    "StabilityResult",
    "Verdict",
    "apply_move",
    "assess",
    "auto_search",
    "default_jobs",
    "judge",
    "propose",
    "stability_check",
]
