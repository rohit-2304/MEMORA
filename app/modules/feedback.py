"""Module 5: Retrieval Usefulness Feedback and Bounded Utility Updates."""

from datetime import datetime, timezone
import logging
from typing import Optional

import numpy as np

from app.modules.storage import MemoryStorage
from app.schemas import FeedbackResponse

logger = logging.getLogger(__name__)


class UtilityUpdater:
    """Isolated, configurable utility update rule keeping weights bounded in [0.0, 1.0]."""

    def __init__(
        self,
        learning_rate: float = 0.1,
        unhelpful_decay_rate: float = 0.05,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
    ) -> None:
        self.learning_rate = learning_rate
        self.unhelpful_decay_rate = unhelpful_decay_rate
        self.min_weight = min_weight
        self.max_weight = max_weight

    def compute_next_weight(self, old_weight: float, useful: bool) -> float:
        """Apply bounded reinforcement/decay step."""
        if useful:
            updated = old_weight + self.learning_rate
        else:
            updated = old_weight - self.unhelpful_decay_rate
        return round(float(np.clip(updated, self.min_weight, self.max_weight)), 6)


class FeedbackProcessor:
    """Processes retrieval feedback and propagates bounded updates to Subtopic and Topic."""

    def __init__(
        self,
        storage: MemoryStorage,
        updater: Optional[UtilityUpdater] = None,
    ) -> None:
        self.storage = storage
        self.updater = updater or UtilityUpdater()

    def submit_feedback(
        self,
        memory_id: str,
        useful: bool,
        query: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Optional[FeedbackResponse]:
        """Update memory utility weight and propagate aggregate utility to subtopic & topic."""
        record = self.storage.get_memory(memory_id, include_embedding=False)
        if record is None:
            return None

        old_weight = float(record.utility_weight)
        new_weight = self.updater.compute_next_weight(old_weight, useful=useful)
        now = datetime.now(timezone.utc)

        updated_record = self.storage.update_memory_utility(
            memory_id=memory_id,
            new_utility_weight=new_weight,
            updated_at=now,
        )
        if updated_record is None:
            return None

        # Recompute subtopic utility from its memories (bounded [0, 1])
        subtopic_memories = self.storage.list_memories(
            topic=record.topic_name,
            subtopic=record.subtopic_name,
            include_embedding=False,
        )
        if subtopic_memories:
            subtopic_mean = float(np.mean([m.utility_weight for m in subtopic_memories]))
        else:
            subtopic_mean = new_weight
        subtopic_rec = self.storage.update_subtopic_utility(record.subtopic_id, subtopic_mean)

        # Recompute parent topic utility from its child subtopics (bounded [0, 1])
        child_subtopics = self.storage.list_subtopics(parent_topic_id=record.topic_id)
        if child_subtopics:
            topic_mean = float(np.mean([s.utility_weight for s in child_subtopics]))
        else:
            topic_mean = subtopic_mean
        topic_rec = self.storage.update_topic_utility(record.topic_id, topic_mean)

        logger.info(
            "Feedback applied to '%s' (useful=%s, query=%r, note=%r): %.4f -> %.4f "
            "(subtopic=%.4f, topic=%.4f)",
            memory_id,
            useful,
            query,
            note,
            old_weight,
            new_weight,
            subtopic_rec.utility_weight if subtopic_rec else subtopic_mean,
            topic_rec.utility_weight if topic_rec else topic_mean,
        )

        return FeedbackResponse(
            memory_id=memory_id,
            useful=useful,
            old_utility_weight=round(old_weight, 4),
            new_utility_weight=round(new_weight, 4),
            topic_id=record.topic_id,
            topic_name=record.topic_name,
            topic_utility_weight=round(
                topic_rec.utility_weight if topic_rec else topic_mean, 4
            ),
            subtopic_id=record.subtopic_id,
            subtopic_name=record.subtopic_name,
            subtopic_utility_weight=round(
                subtopic_rec.utility_weight if subtopic_rec else subtopic_mean, 4
            ),
            updated_at=now,
        )
