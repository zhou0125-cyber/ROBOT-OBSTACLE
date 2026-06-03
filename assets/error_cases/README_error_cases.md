# Error Cases

This folder contains typical error cases observed during model evaluation and post-processing design.

## Case Types

| Case | Description | Possible Reason | Handling Strategy |
|---|---|---|---|
| `wall_peeling_false_flexible` | Wall peeling or wall cracks are detected as `flexible_obstacle` | Texture edges are visually similar to flexible objects | Geometry filtering for large wall-like regions |
| `transparent_bag_with_shoes` | Transparent plastic bag is partially detected or inaccurately boxed | Transparent material, reflection, and internal object texture interfere with detection | Add more hard-case samples |
| `rigid_large_box_false_positive` | Large low-confidence rigid box includes wall or background | Linear structures such as wall seams and floor edges confuse the detector | Area-ratio and confidence filtering |
| `chair_leg_missed_detection` | Thin rigid structures are missed | Thin object shape, occlusion, and background similarity | Fullbox annotation and lower rigid threshold |
| `mixed_rigid_flexible_scene` | Rigid and flexible obstacles appear together | Overlap, occlusion, and category conflict | Safety-priority fusion |

## Purpose

These cases are used to explain why post-processing rules are needed and what limitations still remain in the final system.