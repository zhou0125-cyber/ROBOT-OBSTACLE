# YOLO-World Cases

This folder contains selected YOLO-World visual examples.

## Experiments

The YOLO-World comparison includes:

1. Zero-shot prompt experiment;
2. Object-level prompt detection;
3. Object-to-action mapping;
4. YOLO-World fine-tune comparison.

## Prompt Settings

| Prompt Type | Prompt Examples | Observation |
|---|---|---|
| Action prompts | rigid obstacle, flexible obstacle, traversable obstacle | Poor detection because these are not natural object names |
| Basic object prompts | cable, plastic bag, box, floor mat | Better recall than action prompts |
| Expanded prompts | wire, shopping bag, chair leg, scale | Wider coverage but more false positives |

## Object-to-Action Mapping

YOLO-World first detects concrete object words and then maps them to the proposed action-driven obstacle classes.

| YOLO-World Object Word | Mapped Class | Robot Action |
|---|---|---|
| cable / wire / sock / plastic bag | flexible_obstacle | High-Risk Alert |
| box / chair leg / table leg / shoe | rigid_obstacle | Absolute Evasion |
| floor mat / scale / cardboard | traversable_obstacle | Gait Adjustment |

## Conclusion

YOLO-World is useful for open-vocabulary analysis, but it is not stable enough to replace the task-specific YOLO11n-512 detector in this project.