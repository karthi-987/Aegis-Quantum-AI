"""
Workflow Utilities Module for Aegis Quantum AI Automation (Task 7.5).

Defines WorkflowUtils static methods for retries, topological sorting of stage DAGs, and timers.
"""

import time
from typing import Dict, Any, List, Callable, Optional, Tuple, Set


class WorkflowUtils:
    """
    Utility Helper Methods for Workflow Execution & Graph Topological Resolution.
    """

    @staticmethod
    def retry_with_backoff(
        func: Callable[[], Any],
        max_retries: int = 3,
        initial_delay: float = 0.1,
        backoff_factor: float = 2.0,
        exceptions: Tuple[type, ...] = (Exception,),
    ) -> Tuple[bool, Any, Optional[Exception]]:
        """
        Executes function with exponential backoff retries.

        Returns
        -------
        Tuple[bool, Any, Optional[Exception]]
            (success, result, last_exception)
        """
        delay = initial_delay
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                res = func()
                return True, res, None
            except exceptions as exc:
                last_exc = exc
                if attempt == max_retries:
                    break
                time.sleep(delay)
                delay *= backoff_factor

        return False, None, last_exc

    @staticmethod
    def topological_sort_dag(stages: Dict[str, List[str]]) -> Tuple[List[str], bool]:
        """
        Performs topological sort on stage dependency graph.

        Parameters
        ----------
        stages : Dict[str, List[str]]
            Mapping of stage_name -> list of dependency stage_names.

        Returns
        -------
        Tuple[List[str], bool]
            (sorted_stage_names, has_cycle)
        """
        in_degree: Dict[str, int] = {node: 0 for node in stages}
        graph: Dict[str, List[str]] = {node: [] for node in stages}

        for node, deps in stages.items():
            for dep in deps:
                if dep in graph:
                    graph[dep].append(node)
                    in_degree[node] += 1

        queue = [node for node in stages if in_degree[node] == 0]
        sorted_nodes = []

        while queue:
            curr = queue.pop(0)
            sorted_nodes.append(curr)

            for neighbor in graph[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        has_cycle = len(sorted_nodes) != len(stages)
        return sorted_nodes, has_cycle

    @staticmethod
    def calculate_eta(completed: int, total: int, elapsed_seconds: float) -> float:
        """Calculates estimated remaining time in seconds."""
        if completed <= 0 or completed >= total:
            return 0.0
        avg_per_item = elapsed_seconds / float(completed)
        remaining_items = total - completed
        return float(avg_per_item * remaining_items)
