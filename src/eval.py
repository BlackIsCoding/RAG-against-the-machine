"""Recall evaluation of retrieved sources against ground truth."""

from typing import Any, Dict, List
from tqdm import tqdm


class Eval:
    """Evaluate retrieval results against ground-truth source locations."""

    @staticmethod
    def compute_iou(
        reference: Dict[str, Any],
        chunk: Dict[str, Any]
    ) -> float:
        """Calculate the intersection over union of two character ranges.

        Args:
            reference: Ground-truth source containing character indices.
            chunk: Retrieved source containing character indices.

        Returns:
            The intersection over union score, between 0.0 and 1.0.
        """
        intersection: int = max(
            0,
            min(
                reference['last_character_index'],
                chunk['last_character_index']
            ) - max(
                reference['first_character_index'],
                chunk['first_character_index']
            )
        )
        union: int = max(
            reference['last_character_index'],
            chunk['last_character_index']
        ) - min(
            reference['first_character_index'],
            chunk['first_character_index']
        )
        return intersection / union if union > 0 else 0.0

    def check_chunks(
        self,
        reference: Dict[str, Any],
        chunks: List[Dict[str, Any]]
    ) -> bool:
        """Check whether any retrieved chunk
        overlaps sufficiently with a reference.

        Args:
            reference: Ground-truth source to compare against.
            chunks: List of retrieved source chunks.

        Returns:
            True if a matching chunk has an IoU of at least 0.05,
            otherwise False.
        """
        for chunk in chunks:
            if reference['file_path'] != chunk['file_path']:
                continue
            iou: float = self.compute_iou(reference, chunk)
            if iou >= 0.05:
                return True
        return False

    def evaluate(
        self,
        retrieved_sources: Dict[str, Any],
        ground_truth_dataset: Dict[str, Any]
    ) -> float:
        """Calculate retrieval recall as a percentage.

        Args:
            retrieved_sources: Student search results
            containing retrieved sources.
            ground_truth_dataset: Dataset containing
            ground-truth questions and sources.

        Returns:
            The percentage of questions with at least
            one matching retrieved chunk.
        """
        count: int = 0
        for i, question in enumerate(
            tqdm(ground_truth_dataset['rag_questions'],
                 desc="evaluating questions resources")
        ):
            gt_chunk: Dict[str, Any] = question['sources'][0]
            retv_chunks: List[Dict[str, Any]] = (
                retrieved_sources['search_results'][i]['retrieved_sources']
            )
            if self.check_chunks(gt_chunk, retv_chunks):
                count += 1

        return (
            count / len(ground_truth_dataset['rag_questions'])
        ) * 100
