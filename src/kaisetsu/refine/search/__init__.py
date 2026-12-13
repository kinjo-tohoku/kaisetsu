"""じっくり自動探索: 状態を評価し、候補の手を実際に試して、有意に良くなった手だけを採る精密化。

標準手順(決まった順に段階を進める)とは別のモード。設計は docs/ROADMAP.md の Phase 8。

    from kaisetsu.refine.search import auto_search
    res = auto_search(project, progress=print)
    print(res.summary())
"""

from kaisetsu.refine.search.assess import Assessment, Issue, assess
from kaisetsu.refine.search.criteria import Verdict, judge
from kaisetsu.refine.search.engine import SearchResult, SearchStep, auto_search
from kaisetsu.refine.search.moves import Move, apply_move, propose

__all__ = [
    "Assessment",
    "Issue",
    "Move",
    "SearchResult",
    "SearchStep",
    "Verdict",
    "apply_move",
    "assess",
    "auto_search",
    "judge",
    "propose",
]
